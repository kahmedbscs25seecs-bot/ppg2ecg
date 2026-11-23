"""CycleGAN trainer: one optimisation step (fit/save/load are added later)."""
import itertools

import torch

from ppg2ecg.losses import LossWeights, l1, lsgan_d_loss, lsgan_g_loss
from ppg2ecg.models.discriminators import FreqDiscriminator, TimeDiscriminator
from ppg2ecg.models.generator import AttentionUNet1d


class CycleGANTrainer:
    def __init__(
        self,
        width_mult: float,
        weights: LossWeights,
        use_freq_disc: bool = True,
        lr: float = 1e-4,
        device: str = "cpu",
        amp: bool = False,
    ):
        self.weights = weights
        self.device = torch.device(device)
        self.use_amp = bool(amp) and self.device.type == "cuda"
        self.G_E = AttentionUNet1d(width_mult).to(self.device)  # PPG -> ECG
        self.G_P = AttentionUNet1d(width_mult).to(self.device)  # ECG -> PPG
        self.D_tE = TimeDiscriminator(width_mult).to(self.device)
        self.D_tP = TimeDiscriminator(width_mult).to(self.device)
        self.D_fE = FreqDiscriminator(width_mult).to(self.device) if use_freq_disc else None
        self.D_fP = FreqDiscriminator(width_mult).to(self.device) if use_freq_disc else None
        self.discriminators = [d for d in (self.D_tE, self.D_tP, self.D_fE, self.D_fP) if d is not None]
        betas = (0.5, 0.999)
        self.opt_G = torch.optim.Adam(
            itertools.chain(self.G_E.parameters(), self.G_P.parameters()), lr=lr, betas=betas
        )
        self.opt_D = torch.optim.Adam(
            itertools.chain(*(d.parameters() for d in self.discriminators)), lr=lr, betas=betas
        )
        self.scaler_G = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.scaler_D = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, enabled=self.use_amp)

    def _set_d_grad(self, flag: bool) -> None:
        for d in self.discriminators:
            for p in d.parameters():
                p.requires_grad_(flag)

    def train_step(self, ppg: torch.Tensor, ecg: torch.Tensor, paired: bool) -> dict[str, float]:
        w = self.weights
        ppg, ecg = ppg.to(self.device), ecg.to(self.device)
        use_f = self.D_fE is not None
        zero = torch.zeros((), device=self.device)

        # ---- generator update (discriminators frozen) ----
        self._set_d_grad(False)
        self.opt_G.zero_grad(set_to_none=True)
        with self._autocast():
            fake_ecg = self.G_E(ppg)
            fake_ppg = self.G_P(ecg)
            adv_t = lsgan_g_loss(self.D_tE(fake_ecg)) + lsgan_g_loss(self.D_tP(fake_ppg))
            adv_f = (
                lsgan_g_loss(self.D_fE(fake_ecg)) + lsgan_g_loss(self.D_fP(fake_ppg)) if use_f else zero
            )
            cyc = l1(self.G_P(fake_ecg), ppg) + l1(self.G_E(fake_ppg), ecg)
            paired_l1 = l1(fake_ecg, ecg) if (paired and w.paired > 0) else zero
            g_total = w.alpha * adv_t + w.beta * adv_f + w.lam * cyc + w.paired * paired_l1
        self.scaler_G.scale(g_total).backward()
        self.scaler_G.step(self.opt_G)
        self.scaler_G.update()
        self._set_d_grad(True)

        # ---- discriminator update (on detached fakes) ----
        fake_ecg, fake_ppg = fake_ecg.detach(), fake_ppg.detach()
        self.opt_D.zero_grad(set_to_none=True)
        with self._autocast():
            d_total = (
                lsgan_d_loss(self.D_tE(ecg), self.D_tE(fake_ecg))
                + lsgan_d_loss(self.D_tP(ppg), self.D_tP(fake_ppg))
            )
            if use_f:
                d_total = d_total + (
                    lsgan_d_loss(self.D_fE(ecg), self.D_fE(fake_ecg))
                    + lsgan_d_loss(self.D_fP(ppg), self.D_fP(fake_ppg))
                )
        self.scaler_D.scale(d_total).backward()
        self.scaler_D.step(self.opt_D)
        self.scaler_D.update()

        return {
            "g_total": g_total.item(),
            "d_total": d_total.item(),
            "adv_t": adv_t.item(),
            "adv_f": adv_f.item(),
            "cyc": cyc.item(),
            "paired_l1": paired_l1.item(),
        }
