"""
STEP 6 - honest evaluation on the held-out TEST split (v2).

v2 changes
  * Threshold chosen for RECALL: the highest validation threshold that still catches C.TARGET_RECALL of the
    gunshots (missing a poacher's shot is worse than a false alarm). Reported next to the default 0.5.
  * 95% Wilson confidence intervals for recall and specificity - they show how little a small test set proves.
  * errors.csv lists every misclassified test clip (score, weapon, distance, source).
  * breakdown.csv: accuracy per source / class / weapon / distance / variant.
  * test_scores.csv: score of every test clip (used by diagnostics.py).
Outputs in reports/.
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)

import config as C


def load(split, mean, std):
    X = (np.load(C.FEATURE_DIR / f"X_{split}.npy") - mean) / std
    y = np.load(C.FEATURE_DIR / f"y_{split}.npy")
    return X, y


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def threshold_for_recall(y, p, target):
    """Highest threshold t such that at least `target` of the positives have score >= t."""
    pos = np.sort(p[y == 1])
    if len(pos) == 0:
        return C.DECISION_THRESHOLD
    k = int(np.floor((1 - target) * len(pos)))
    return float(pos[k])


def binary_report(name, y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    r_lo, r_hi = wilson(tp, tp + fn)
    s_lo, s_hi = wilson(tn, tn + fp)
    lines = [f"\n=== threshold {thr:.3f} ({name}) ===",
             f"caught gunshots {tp}/{tp + fn}  | recall {tp / max(tp + fn, 1):.3f}  (95% CI {r_lo:.3f}-{r_hi:.3f})",
             f"false alarms    {fp}/{tn + fp}  | specificity {tn / max(tn + fp, 1):.3f}  (95% CI {s_lo:.3f}-{s_hi:.3f})",
             classification_report(y, pred, target_names=C.BINARY_CLASSES, digits=4, zero_division=0)]
    return lines, pred


def main():
    stats = json.loads((C.FEATURE_DIR / "stats.json").read_text())
    classes = json.loads((C.FEATURE_DIR / "labels.json").read_text())
    model = tf.keras.models.load_model(C.MODEL_DIR / "best_model.keras")
    X_te, y_te = load("test", stats["mean"], stats["std"])
    meta = pd.read_csv(C.FEATURE_DIR / "meta_test.csv")
    binary = len(classes) == 2
    lines = [f"split mode: {C.SPLIT_MODE} | test clips: {len(y_te)}"]

    if binary:
        X_va, y_va = load("val", stats["mean"], stats["std"])
        p_va = model.predict(X_va, verbose=0).ravel()
        p_te = model.predict(X_te, verbose=0).ravel()
        tuned = threshold_for_recall(y_va, p_va, C.TARGET_RECALL)

        if len(np.unique(y_te)) == 2:
            lines.append(f"ROC-AUC (test): {roc_auc_score(y_te, p_te):.4f}")
            fpr, tpr, _ = roc_curve(y_te, p_te)
            plt.figure(figsize=(5, 5)); plt.plot(fpr, tpr); plt.plot([0, 1], [0, 1], "--", color="grey")
            plt.xlabel("false positive rate"); plt.ylabel("true positive rate"); plt.title("ROC (test)")
            plt.tight_layout(); plt.savefig(C.REPORT_DIR / "roc_curve.png", dpi=150); plt.close()

        l1, _ = binary_report("default", y_te, p_te, C.DECISION_THRESHOLD)
        l2, y_pred = binary_report(f"recall-oriented, target {C.TARGET_RECALL:.0%} on val", y_te, p_te, tuned)
        lines += l1 + l2
        meta["score"] = p_te
    else:
        y_pred = model.predict(X_te, verbose=0).argmax(axis=1)
        lines.append(classification_report(y_te, y_pred, target_names=classes, digits=4, zero_division=0))

    cm = confusion_matrix(y_te, y_pred, labels=range(len(classes)))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap="Blues", xticks_rotation=45)
    plt.tight_layout(); plt.savefig(C.REPORT_DIR / "confusion_matrix.png", dpi=150); plt.close()

    meta["true"] = y_te
    meta["pred"] = y_pred
    meta["correct"] = (meta.true == meta.pred).astype(int)
    meta.to_csv(C.REPORT_DIR / "test_scores.csv", index=False)

    errors = meta[meta.correct == 0]
    errors.to_csv(C.REPORT_DIR / "errors.csv", index=False)
    lines.append(f"\n=== misclassified test clips: {len(errors)} (full list: reports/errors.csv) ===")
    if len(errors):
        cols = [c for c in ("clip_path", "class_name", "subtype", "distance_m", "source", "score") if c in errors]
        lines.append(errors[cols].head(20).to_string(index=False))

    b = meta.fillna({"distance_m": -1, "subtype": ""})
    breakdown = (b.groupby(["source", "class_name", "subtype", "distance_m", "variant"])["correct"]
                 .agg(accuracy="mean", n="count").round(4).reset_index())
    breakdown.to_csv(C.REPORT_DIR / "breakdown.csv", index=False)
    lines.append("\n=== accuracy per source / class / weapon / distance / variant (test) ===")
    lines.append(breakdown.to_string(index=False))

    text = "\n".join(lines)
    (C.REPORT_DIR / "classification_report.txt").write_text(text)
    print(text)
    print(f"\n[done] reports saved in {C.REPORT_DIR.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
