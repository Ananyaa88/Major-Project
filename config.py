"""
config.py - the single place for every path and parameter used by the pipeline  (v2).

NEW in v2
  * RAW_SOURCES["extra"]  : drop your own HARD NEGATIVES here as  data/raw/extra/<class_name>/*.wav
                            (car backfire, door slam, thunder, branch snap, UrbanSound8K classes, ...)
  * SPLIT_MODE            : "group" | "leave_distance_out" | "leave_weapon_out"
                            (override from the shell:  SPLIT_MODE=leave_distance_out python run_pipeline.py --from-step 3)
  * BLOCK_GROUP_SIZE      : neighbouring files are kept in the same split (reduces session/neighbour leakage)
  * AUGMENT_*             : training-time augmentation (gain, time shift, noise)
  * TARGET_RECALL         : the decision threshold is chosen so that this share of gunshots is caught
"""
import os
from pathlib import Path

# ------------------------------------------------------------------ paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_SOURCES = {
    "zenodo": RAW_DIR / "zenodo",
    "kaggle": RAW_DIR / "kaggle",
    "extra": RAW_DIR / "extra",      # hard negatives, layout: extra/<class_name>/file.wav (or zips)
}
EXTRACT_DIR = DATA_DIR / "extracted"
MANIFEST_CSV = DATA_DIR / "manifest.csv"

PROCESSED_DIR = DATA_DIR / "processed"
CLIPS_DIR = PROCESSED_DIR / "clips"
CLIPS_CSV = PROCESSED_DIR / "clips.csv"
SPLIT_CSV = PROCESSED_DIR / "clips_split.csv"

FEATURE_DIR = DATA_DIR / "features"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

for _d in (*RAW_SOURCES.values(), EXTRACT_DIR, PROCESSED_DIR, FEATURE_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

# ------------------------------------------------------------------ audio / preprocessing
SEED = 42
SR = 16_000
CLIP_SEC = 2.0
CLIP_SAMPLES = int(SR * CLIP_SEC)

PEAK_RMS_MULT = 5.0            # gunshot peak = sample > 5 x RMS of the file (Kabealo et al. 2023)
MIN_PEAK_GAP_SEC = 0.25        # at most one gunshot per 0.25 s
PRE_PEAK_SEC = 0.5

NORMALIZE = "peak"             # "peak" or None

# Negatives per noise class = clamp(NEG_TO_POS_RATIO * n_gunshot_clips / n_noise_classes, MIN, MAX)
NEG_TO_POS_RATIO = 6.0
MIN_CLIPS_PER_NOISE_CLASS = 400
MAX_CLIPS_PER_NOISE_CLASS = 1500
MAX_CLIPS_PER_FILE = 20

MIX_BACKGROUND_INTO_KAGGLE = True
MIX_SNR_DB = (0.0, 20.0)

# ------------------------------------------------------------------ split
N_SPLITS = 10                  # 1 fold -> test, 1 fold -> val, rest -> train
SPLIT_MODE = os.environ.get("SPLIT_MODE", "group")   # "group" | "leave_distance_out" | "leave_weapon_out"
HOLDOUT_DISTANCE_M = 350       # used by leave_distance_out (Zenodo gunshots recorded at this distance -> test)
HOLDOUT_WEAPON = "hunting_rifle"  # used by leave_weapon_out: "ar", "shotgun" or "hunting_rifle"
# Files that sort next to each other usually come from the same recording session. They are glued into
# blocks of this many files and each block lives in ONE split. 0 or 1 = group by single file only.
BLOCK_GROUP_SIZE = 20

# ------------------------------------------------------------------ features (log-mel)
N_FFT = 1024
HOP = 256
N_MELS = 64
FMIN = 20
FMAX = SR // 2
N_JOBS = int(os.environ.get("N_JOBS", -1))

# ------------------------------------------------------------------ model
TASK = "binary"                # "binary" or "multiclass"
BINARY_CLASSES = ["non_gunshot", "gunshot"]
EPOCHS = int(os.environ.get("EPOCHS", 40))
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
DECISION_THRESHOLD = 0.5       # the "default" threshold that is reported next to the tuned one
TARGET_RECALL = 0.95           # tuned threshold = highest threshold that still catches this share of val gunshots

AUGMENT = True                 # training-time augmentation on the standardised log-mel
AUG_GAIN_DB = 6.0              # random loudness change, +/- dB
AUG_MAX_SHIFT_FRAMES = 20      # random time shift, +/- frames (1 frame = HOP/SR = 16 ms)
AUG_NOISE_STD = 0.05           # gaussian noise (in standardised units)
