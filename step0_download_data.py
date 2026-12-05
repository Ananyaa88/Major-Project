"""
STEP 0 (optional) - download the datasets, with RESUME and automatic RETRY  (v2).

A broken connection no longer kills the download: the partial file (<name>.zip.part) is kept and the
script continues from the byte where it stopped (HTTP Range request), retrying up to 50 times.

Usage:
    python step0_download_data.py                              # all Zenodo files except background_noise
    python step0_download_data.py --include-background         # + background_noise.zip (17 GB)
    python step0_download_data.py --only background_noise.zip  # just resume/finish that one file
    python step0_download_data.py --kaggle                     # also try the Kaggle CLI
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import time

import requests
from tqdm import tqdm

import config as C

ZENODO_RECORD = "https://zenodo.org/records/14824927/files"
ZENODO_FILES = {
    "AR10m.zip": "77a2e662f493e8ea22d27df67a8f6b33",
    "AR50m.zip": "eea2e1c3a1a713831913c83ca08a7ab4",
    "AR150m.zip": "2d1c9cb2072dfede91c3c0c940bfd90e",
    "AR350m.zip": "433ad60865c67ec9fc6e445cdb1578f6",
    "shotgun10m.zip": "0695597cde1d7182979b102b50618d33",
    "shotgun50m.zip": "e9eef0bebd9b9a8070feee69c58a5500",
    "shotgun150m.zip": "21616967a4313ad201df960e1e9bb528",
    "shotgun350m.zip": "f4f209e5a4afe6d403b4f3c75bd0a53d",
    "hunting_rifle_10m.zip": "b828a90be3c88e58b42069815dc1b40c",
    "hunting_rifle_50m.zip": "53d0673557990496edd9c82d43a8d70c",
    "hunting_rifle_150m.zip": "9f6c5ea434a0d5cf74917702438e6872",
    "hunting_rifle_350m.zip": "4e0336a9d34b56958fb1aae3fb00f794",
    "hyenas.zip": "9e8b98e9b34c6368da2cdeb6ebc62ec8",
    "lions.zip": "168d2d5c3a3d7431f315f6a8384ce972",
    "humanactivity.zip": "5776b93f401683cafe3cb0d3ce7e8510",
    "storm.zip": "055b827c54cdf6f122c32131a5e05515",
    "background_noise.zip": "2639c8ca842b9ba679e65d158cfbd1f6",
}
KAGGLE_SLUG = "zackyzac/firearms-audio-dataset-58-gun-types"
MAX_RETRIES = 50


def md5sum(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(name, md5):
    dest = C.RAW_SOURCES["zenodo"] / name
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists():
        print(f"[check] verifying existing {name} ...")
        if md5sum(dest) == md5:
            print(f"[skip] {name} already downloaded and verified")
            return
        print(f"[warn] {name} is corrupt, downloading again")
        dest.unlink()

    url = f"{ZENODO_RECORD}/{name}?download=1"
    attempts = 0
    while True:
        pos = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        try:
            with requests.get(url, stream=True, headers=headers, timeout=(30, 120)) as r:
                if r.status_code == 416:            # we already have the whole file
                    break
                r.raise_for_status()
                resumed = bool(pos) and r.status_code == 206   # 200 => server ignored Range, restart
                if not resumed:
                    pos = 0
                total = pos + int(r.headers.get("content-length", 0))
                with open(part, "ab" if resumed else "wb") as f, \
                        tqdm(total=total, initial=pos, unit="B", unit_scale=True, desc=name) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            break
        except (requests.exceptions.RequestException, OSError) as e:
            grew = part.exists() and part.stat().st_size > pos
            attempts = 0 if grew else attempts + 1      # progress made -> reset the retry counter
            if attempts > MAX_RETRIES:
                sys.exit(f"[error] giving up on {name}: {e}")
            wait = min(60, 5 * (attempts + 1))
            print(f"\n[retry] {name}: {type(e).__name__} - resuming in {wait}s "
                  f"({part.stat().st_size / 1e9:.2f} GB so far)")
            time.sleep(wait)

    print(f"[check] verifying md5 of {name} ...")
    if md5sum(part) != md5:
        part.unlink(missing_ok=True)
        sys.exit(f"[error] md5 mismatch for {name} - run the script again")
    part.replace(dest)
    print(f"[ok] {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-background", action="store_true", help="also download background_noise.zip (17 GB)")
    ap.add_argument("--only", nargs="+", metavar="ZIP", help="download only these Zenodo files")
    ap.add_argument("--kaggle", action="store_true", help="download the Kaggle dataset with the Kaggle CLI")
    args = ap.parse_args()

    names = args.only or list(ZENODO_FILES)
    for name in names:
        if name not in ZENODO_FILES:
            sys.exit(f"[error] unknown file {name}. Choose from: {list(ZENODO_FILES)}")
        if not args.only and name == "background_noise.zip" and not args.include_background:
            print("[skip] background_noise.zip (17 GB) - use --include-background to get it")
            continue
        download(name, ZENODO_FILES[name])

    if args.kaggle:
        if shutil.which("kaggle") is None:
            sys.exit("[error] Kaggle CLI not found. pip install kaggle, add ~/.kaggle/kaggle.json, "
                     f"or download the zip manually into {C.RAW_SOURCES['kaggle']}")
        subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_SLUG,
                        "-p", str(C.RAW_SOURCES["kaggle"])], check=True)
    else:
        print(f"[info] Kaggle: download manually and put the zip in {C.RAW_SOURCES['kaggle']}")


if __name__ == "__main__":
    main()
