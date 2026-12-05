"""
run_pipeline.py - run the whole pipeline (or part of it) with one command  (v2).

    python run_pipeline.py                        # steps 1-6
    python run_pipeline.py --diagnostics          # steps 1-6 + leakage / baseline / duplicate checks
    python run_pipeline.py --download             # step 0 first (resumable Zenodo download)
    python run_pipeline.py --download --include-background
    python run_pipeline.py --from-step 3          # re-split + retrain (e.g. after changing SPLIT_MODE)
    python run_pipeline.py --from-step 7          # only the diagnostics

Hold-out experiments (the realistic test):
    SPLIT_MODE=leave_distance_out python run_pipeline.py --from-step 3 --diagnostics     (Linux/Mac)
    $env:SPLIT_MODE="leave_distance_out"; python run_pipeline.py --from-step 3 --diagnostics   (PowerShell)
"""
import argparse
import subprocess
import sys
import time

import config as C

STEPS = {
    1: "step1_extract_and_index.py",
    2: "step2_preprocess_audio.py",
    3: "step3_split_dataset.py",
    4: "step4_extract_features.py",
    5: "step5_train_model.py",
    6: "step6_evaluate_model.py",
    7: "diagnostics.py",
}


def run(cmd):
    print(f"\n{'=' * 70}\n>>> {' '.join(cmd)}\n{'=' * 70}")
    t0 = time.time()
    subprocess.run([sys.executable, *cmd], check=True, cwd=C.ROOT)
    print(f"<<< finished in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="run step 0 (download Zenodo files)")
    ap.add_argument("--include-background", action="store_true", help="step 0: also background_noise.zip (17 GB)")
    ap.add_argument("--diagnostics", action="store_true", help="also run diagnostics.py at the end")
    ap.add_argument("--from-step", type=int, default=1, choices=STEPS)
    ap.add_argument("--to-step", type=int, default=6, choices=STEPS)
    args = ap.parse_args()

    if args.download:
        cmd = ["step0_download_data.py"]
        if args.include_background:
            cmd.append("--include-background")
        run(cmd)
    last = 7 if args.diagnostics else args.to_step
    for n in range(args.from_step, last + 1):
        run([STEPS[n]])
    print("\nAll requested steps finished. Results: models/ and reports/")


if __name__ == "__main__":
    main()
