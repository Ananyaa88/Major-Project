"""
STEP 4 - feature extraction: log-mel spectrograms.

Each 2 s clip (32000 samples) becomes a (n_mels, frames, 1) "image" in dB. CNNs work very well on these
for impulsive sounds like gunshots. Saved per split as X_<split>.npy / y_<split>.npy / meta_<split>.csv,
plus stats.json (train mean/std for standardisation) and labels.json (class order).
"""
import json

import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from joblib import Parallel, delayed
from tqdm import tqdm

import config as C


def logmel(rel_path):
    y, _ = sf.read(str(C.ROOT / rel_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.pad(y, (0, max(0, C.CLIP_SAMPLES - len(y))))[:C.CLIP_SAMPLES]
    S = librosa.feature.melspectrogram(y=y, sr=C.SR, n_fft=C.N_FFT, hop_length=C.HOP,
                                       n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX, power=2.0)
    return librosa.power_to_db(S, ref=1.0, amin=1e-10, top_db=None).astype(np.float32)


def main():
    df = pd.read_csv(C.SPLIT_CSV)
    if C.TASK == "binary":
        classes, col = C.BINARY_CLASSES, "binary_name"
    else:
        classes, col = sorted(df.class_name.unique()), "class_name"
    class_to_idx = {c: i for i, c in enumerate(classes)}

    stats = {}
    for split in ("train", "val", "test"):
        part = df[df.split == split].reset_index(drop=True)
        feats = Parallel(n_jobs=C.N_JOBS)(delayed(logmel)(p) for p in tqdm(part.clip_path, desc=split))
        X = np.stack(feats)[..., np.newaxis]
        y = part[col].map(class_to_idx).to_numpy().astype(np.int64)
        np.save(C.FEATURE_DIR / f"X_{split}.npy", X)
        np.save(C.FEATURE_DIR / f"y_{split}.npy", y)
        part.to_csv(C.FEATURE_DIR / f"meta_{split}.csv", index=False)
        print(f"[{split}] X={X.shape}  class counts={np.bincount(y, minlength=len(classes)).tolist()}")
        if split == "train":
            stats = {"mean": float(X.mean()), "std": float(X.std() + 1e-8)}

    stats.update(task=C.TASK, input_shape=list(X.shape[1:]), sr=C.SR, n_fft=C.N_FFT, hop=C.HOP,
                 n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX)
    (C.FEATURE_DIR / "stats.json").write_text(json.dumps(stats, indent=2))
    (C.FEATURE_DIR / "labels.json").write_text(json.dumps(classes))
    print(f"[done] features in {C.FEATURE_DIR.relative_to(C.ROOT)}  classes={classes}")


if __name__ == "__main__":
    main()
