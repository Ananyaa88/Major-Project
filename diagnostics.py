"""
diagnostics.py - is the (too good?) result real?   Run AFTER step 6:  python diagnostics.py

Three checks, all on the already-extracted features:

 1. STRESS TEST         re-score the test set after +/-10 dB gain, time shifts and added noise. A model that
                         has learned the gunshot (not a recording artefact) keeps its AUC.
 2. SIMPLE BASELINE      logistic regression on 3 trivial features (crest factor, kurtosis, spectral
                         centroid). If it comes close to the CNN, the task is easy ("is there a spike?")
                         and the CNN has not shown anything deeper.
 3. NEAR-DUPLICATE CHECK for every test clip: cosine similarity to its nearest TRAIN clip. Many values
                         above ~0.99 mean test clips are near-copies of training clips.
Results are printed and saved in reports/diagnostics.txt
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import kurtosis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import config as C

OUT = []


def say(msg=""):
    print(msg)
    OUT.append(str(msg))


def load_split(split, mean, std):
    X = (np.load(C.FEATURE_DIR / f"X_{split}.npy") - mean) / std
    y = np.load(C.FEATURE_DIR / f"y_{split}.npy")
    meta = pd.read_csv(C.FEATURE_DIR / f"meta_{split}.csv")
    return X, y, meta


def wave_features(rel_path):
    y, _ = sf.read(str(C.ROOT / rel_path), dtype="float32")
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-9
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), 1 / C.SR)
    centroid = float((spec * freqs).sum() / (spec.sum() + 1e-9)) / (C.SR / 2)
    return [float(np.max(np.abs(y))) / rms, float(kurtosis(y)), centroid]


def check_baseline(meta_tr, meta_te):
    say("\n[2] SIMPLE BASELINE (logistic regression on crest factor, kurtosis, spectral centroid)")
    ytr = (meta_tr.binary_name == "gunshot").to_numpy().astype(int)
    yte = (meta_te.binary_name == "gunshot").to_numpy().astype(int)
    Ftr = np.array([wave_features(p) for p in meta_tr.clip_path])
    Fte = np.array([wave_features(p) for p in meta_te.clip_path])
    sc = StandardScaler().fit(Ftr)
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(sc.transform(Ftr), ytr)
    p = lr.predict_proba(sc.transform(Fte))[:, 1]
    auc = roc_auc_score(yte, p) if len(np.unique(yte)) == 2 else float("nan")
    say(f"    baseline test accuracy {accuracy_score(yte, p >= 0.5):.3f} | ROC-AUC {auc:.3f}")
    return auc


def check_stress(Xte, yte, n_classes):
    say("\n[1] ROBUSTNESS STRESS TEST (trained CNN on perturbed test clips)")
    if n_classes != 2:
        say("    skipped (only implemented for the binary task)")
        return None
    import tensorflow as tf
    model = tf.keras.models.load_model(C.MODEL_DIR / "best_model.keras")
    std = json.loads((C.FEATURE_DIR / "stats.json").read_text())["std"]
    rng = np.random.default_rng(C.SEED)
    tests = {"clean": Xte,
             "gain -10 dB": Xte - 10 / std, "gain +10 dB": Xte + 10 / std,
             "time shift +30 frames": np.roll(Xte, 30, axis=2), "time shift -30 frames": np.roll(Xte, -30, axis=2),
             "added noise (0.3 sd)": Xte + rng.normal(0, 0.3, Xte.shape).astype("float32")}
    aucs = {}
    for name, X in tests.items():
        p = model.predict(X, verbose=0).ravel()
        aucs[name] = roc_auc_score(yte, p) if len(np.unique(yte)) == 2 else float("nan")
        say(f"    {name:24s} ROC-AUC {aucs[name]:.3f}")
    return min(aucs.values())


def check_duplicates(Xtr, Xte, yte):
    say("\n[3] NEAR-DUPLICATE CHECK (cosine similarity of each test clip to its nearest train clip)")

    def prep(X):
        F = X.reshape(len(X), -1).astype("float32")
        F = F - F.mean(axis=1, keepdims=True)
        return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)

    sim = prep(Xte) @ prep(Xtr).T
    best = sim.max(axis=1)
    for name, mask in (("gunshot", yte == 1), ("non-gunshot", yte == 0)):
        if mask.any():
            b = best[mask]
            say(f"    {name:12s} n={mask.sum():4d} | median {np.median(b):.3f} | 95th pct {np.percentile(b, 95):.3f} "
                f"| share > 0.99: {(b > 0.99).mean():.1%}")
    return float((best > 0.99).mean())


def main():
    stats = json.loads((C.FEATURE_DIR / "stats.json").read_text())
    classes = json.loads((C.FEATURE_DIR / "labels.json").read_text())
    Xtr, ytr, mtr = load_split("train", stats["mean"], stats["std"])
    Xva, yva, _ = load_split("val", stats["mean"], stats["std"])
    Xte, yte, mte = load_split("test", stats["mean"], stats["std"])
    say(f"split mode: {C.SPLIT_MODE} | train {len(Xtr)} | val {len(Xva)} | test {len(Xte)}")

    auc_stress = check_stress(Xte, yte, len(classes))
    auc_base = check_baseline(mtr, mte)
    dup = check_duplicates(Xtr, Xte, yte)

    say("\n=== VERDICT ===")
    if auc_stress is not None and auc_stress < 0.90:
        say("  ! FRAGILE: AUC drops below 0.90 under simple perturbations - the model may rely on recording artefacts.")
    elif auc_stress is not None:
        say("  ok: the model is stable under gain, time-shift and noise perturbations.")
    if auc_base == auc_base and auc_base > 0.95:
        say("  ! EASY TASK: 3 simple features already separate the classes (AUC > 0.95). "
            "Add hard negatives (data/raw/extra/) and use SPLIT_MODE=leave_distance_out.")
    if dup > 0.10:
        say(f"  ! {dup:.0%} of test clips are near-duplicates of training clips. Increase C.BLOCK_GROUP_SIZE.")
    elif dup == dup:
        say("  ok: few near-duplicates between test and train.")
    (C.REPORT_DIR / "diagnostics.txt").write_text("\n".join(OUT))
    print(f"\n[done] saved reports/diagnostics.txt")


if __name__ == "__main__":
    main()
