"""Allow only one training process per checkpoint folder.

Two trainings writing to the same folder (for example a --resume started while the
first run was still going) interleave their log.csv rows and overwrite each other's
last.pt / best.pt. The lock file holds the running process's PID; a lock whose
process is gone (a crashed run) is treated as stale and replaced.
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

LOCK_NAME = "train.lock"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by someone else
        return True
    return True


@contextmanager
def run_lock(ckpt_dir: Path) -> Iterator[Path]:
    """Hold <ckpt_dir>/train.lock for the duration; RuntimeError if a live process holds it."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    lock = ckpt_dir / LOCK_NAME
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int(lock.read_text().strip() or 0)
            except (ValueError, FileNotFoundError):
                pid = 0
            if pid and pid != os.getpid() and _alive(pid):
                raise RuntimeError(
                    f"another training (process {pid}) is already running in {ckpt_dir}. "
                    f"Wait for it to finish (or stop it) before starting or resuming this run"
                ) from None
            lock.unlink(missing_ok=True)  # stale: its process is gone
            continue
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        break
    try:
        yield lock
    finally:
        lock.unlink(missing_ok=True)
