"""Download the five public datasets into the raw-folder layout prepare_data.py expects.

Usage:
    python scripts/download_data.py --raw /content/raw [--only bidmc,capnobase]
                                    [--pulsedb-files VitalDB_AAMI_Test_Subset.mat]

Result:
    <raw>/bidmc/            bidmcNN.hea + bidmcNN.dat + bidmcNN_Fix.txt (age)   ~35 MB
    <raw>/capnobase/        the 42 *_8min.mat files                             ~40 MB
    <raw>/PPG_FieldStudy/   S1..S15/S#.pkl          (PPG-DaLiA)  2.9 GB download
    <raw>/WESAD/            S2..S17/S#.pkl + S#_readme.txt       2.3 GB download
    <raw>/pulsedb/          PulseDB VitalDB Subset .mat file(s) from Kaggle

Every step is skipped when its files are already there, so re-running after a dropped
connection only fetches what is missing. PulseDB needs Kaggle API credentials
(KAGGLE_USERNAME and KAGGLE_KEY environment variables, or ~/.kaggle/kaggle.json).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

PHYSIONET = "https://physionet.org/files/bidmc/1.0.0"
CAPNO_DOI = "doi:10.5683/SP2/NLB8IT"  # CapnoBase IEEE TBME Respiratory Rate Benchmark
BOREALIS = "https://borealisdata.ca/api"
SCIEBO = {  # the authors' official downloads (University of Siegen)
    "dalia": "https://uni-siegen.sciebo.de/s/pfHzlTepXkiJ4jP/download",  # PPG_FieldStudy.zip
    "wesad": "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download",  # WESAD.zip
}
PULSEDB_KAGGLE = "weinanwangrutgers/pulsedb-balanced-training-and-testing"
PULSEDB_DEFAULT = ["VitalDB_AAMI_Test_Subset.mat"]  # 20 MB: enough to verify the format

ALL = ["bidmc", "capnobase", "dalia", "wesad", "pulsedb"]
FOLDER = {"bidmc": "bidmc", "capnobase": "capnobase", "dalia": "PPG_FieldStudy",
          "wesad": "WESAD", "pulsedb": "pulsedb"}
UA = {"User-Agent": "ppg2ecg-course-project/0.1"}


# ---------------------------------------------------------------- helpers

def fetch(url: str, dest: Path, tries: int = 3) -> Path:
    """Download url to dest (atomic: written to .part first). Skips if dest exists."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r, \
                    open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, last = 0, time.time()
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if total > 50e6 and time.time() - last > 15:
                        print(f"    {dest.name}: {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
                        last = time.time()
            tmp.replace(dest)
            return dest
        except OSError as exc:
            print(f"    attempt {attempt}/{tries} failed for {url}: {exc}")
            if attempt == tries:
                raise
            time.sleep(5 * attempt)
    return dest


def bidmc_fix_name(csv_name: str) -> str | None:
    """'bidmc_07_Fix.txt' -> 'bidmc07_Fix.txt' (the name the BIDMC loader looks for)."""
    m = re.fullmatch(r"bidmc_(\d+)_Fix\.txt", csv_name)
    return f"bidmc{m.group(1)}_Fix.txt" if m else None


SUBJECT_FILE = re.compile(r"(?:^|/)(S\d+)/(\1(?:\.pkl|_readme\.txt))$")  # S7/S7.pkl, not S7/S17.pkl


def extract_subjects(zip_path: Path, target: Path) -> int:
    """Extract only S#/S#.pkl and S#/S#_readme.txt members into target/S#/.

    Works whatever folder the zip nests them under, and skips the many other files
    (raw E4 CSVs, RespiBAN text) that we never read, which saves gigabytes of disk.
    Returns the number of .pkl files now present in target.
    """
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            m = SUBJECT_FILE.search(name)
            if not m or "__MACOSX" in name:
                continue
            out = target / m.group(1) / m.group(2)
            if out.exists() and out.stat().st_size == z.getinfo(name).file_size:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    return len(list(target.glob("S*/S*.pkl")))


# ---------------------------------------------------------------- datasets

def get_bidmc(raw: Path) -> str:
    out = raw / FOLDER["bidmc"]
    with urllib.request.urlopen(urllib.request.Request(f"{PHYSIONET}/RECORDS", headers=UA)) as r:
        records = [x.strip() for x in r.read().decode().split() if x.strip()]
    for rec in records:  # e.g. "bidmc01"
        num = rec[len("bidmc"):]
        fetch(f"{PHYSIONET}/{rec}.hea", out / f"{rec}.hea")
        fetch(f"{PHYSIONET}/{rec}.dat", out / f"{rec}.dat")
        fetch(f"{PHYSIONET}/bidmc_csv/bidmc_{num}_Fix.txt", out / bidmc_fix_name(f"bidmc_{num}_Fix.txt"))
    return f"{len(list(out.glob('bidmc*.hea')))} records, {len(list(out.glob('*_Fix.txt')))} age files"


def get_capnobase(raw: Path) -> str:
    out = raw / FOLDER["capnobase"]
    url = f"{BOREALIS}/datasets/:persistentId/?persistentId={CAPNO_DOI}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r:
        files = json.load(r)["data"]["latestVersion"]["files"]
    wanted = [f["dataFile"] for f in files if f["dataFile"]["filename"].endswith("_8min.mat")]
    for df in wanted:
        fetch(f"{BOREALIS}/access/datafile/{df['id']}", out / df["filename"])
    return f"{len(list(out.glob('*_8min.mat')))} recordings"


def _get_zip_dataset(raw: Path, key: str, keep_zip: bool) -> str:
    out = raw / FOLDER[key]
    zips = raw / "_zips"
    zip_path = fetch(SCIEBO[key], zips / f"{FOLDER[key]}.zip")
    n = extract_subjects(zip_path, out)
    if not keep_zip:
        zip_path.unlink()
    return f"{n} subjects"


def get_dalia(raw: Path, keep_zip: bool = False) -> str:
    return _get_zip_dataset(raw, "dalia", keep_zip)


def get_wesad(raw: Path, keep_zip: bool = False) -> str:
    return _get_zip_dataset(raw, "wesad", keep_zip)


def get_pulsedb(raw: Path, files: list[str]) -> str:
    out = raw / FOLDER["pulsedb"]
    out.mkdir(parents=True, exist_ok=True)
    have_creds = (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")) or \
        os.environ.get("KAGGLE_API_TOKEN") or (Path.home() / ".kaggle" / "kaggle.json").exists()
    if not have_creds:
        raise RuntimeError("PulseDB comes from Kaggle and needs API credentials: set "
                           "KAGGLE_USERNAME and KAGGLE_KEY, or KAGGLE_API_TOKEN "
                           "(see TEAM_GUIDE C0/C1).")
    for name in files:
        if (out / name).exists():
            continue
        cli = [shutil.which("kaggle")] if shutil.which("kaggle") else [sys.executable, "-m", "kaggle.cli"]
        subprocess.run([*cli, "datasets", "download", PULSEDB_KAGGLE,
                        "-f", name, "-p", str(out)], check=True)
        zipped = out / f"{name}.zip"  # Kaggle zips large single-file downloads
        if zipped.exists():
            with zipfile.ZipFile(zipped) as z:
                z.extractall(out)
            zipped.unlink()
    return f"{len(list(out.glob('*.mat')))} subset file(s)"


# ---------------------------------------------------------------- main

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="raw data folder to fill")
    ap.add_argument("--only", default=",".join(ALL), help=f"comma list from {ALL}")
    ap.add_argument("--pulsedb-files", default=",".join(PULSEDB_DEFAULT),
                    help="comma list of PulseDB Kaggle files (e.g. VitalDB_Train_Subset.mat, 13.8 GB)")
    ap.add_argument("--keep-zips", action="store_true", help="keep DaLiA/WESAD zips after extracting")
    args = ap.parse_args(argv)
    args.only = [x.strip() for x in args.only.split(",") if x.strip()]
    bad = sorted(set(args.only) - set(ALL))
    if bad:
        ap.error(f"unknown dataset(s) {bad}; choose from {ALL}")
    args.pulsedb_files = [x.strip() for x in args.pulsedb_files.split(",") if x.strip()]
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    steps = {
        "bidmc": lambda: get_bidmc(args.raw),
        "capnobase": lambda: get_capnobase(args.raw),
        "dalia": lambda: get_dalia(args.raw, args.keep_zips),
        "wesad": lambda: get_wesad(args.raw, args.keep_zips),
        "pulsedb": lambda: get_pulsedb(args.raw, args.pulsedb_files),
    }
    failed = []
    for name in args.only:
        print(f"== {name} -> {args.raw / FOLDER[name]}", flush=True)
        try:
            print(f"   done: {steps[name]()}", flush=True)
        except Exception as exc:  # report and continue with the other datasets
            print(f"   FAILED: {exc}", flush=True)
            failed.append(name)
    if failed:
        print(f"\nFailed: {failed}. Fix the cause and re-run with --only {','.join(failed)}")
        return 1
    print("\nAll requested datasets are in place.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
