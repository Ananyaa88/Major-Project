"""
STEP 3 - train / validation / test split (v2: leakage-aware).

WHY: a random or per-file split lets near-identical clips (neighbouring snippets of one recording, the same
shot recorded at several distances, clean + noisy copies) fall into both train and test, which inflates
the test score. v2 fixes this in two ways:

  0. CLASS-BY-CLASS  - val/test clips are chosen separately inside every class, so lions, storm, car_backfire...
     are all represented in val and test.
  1. BLOCK GROUPING  - files are sorted by name inside every (source, class, weapon, distance) group and
     glued into blocks of C.BLOCK_GROUP_SIZE files; one block is never split across train/val/test.
     (Assumption: files with neighbouring names come from the same session. Check your file names!)
  2. HOLD-OUT MODES  (C.SPLIT_MODE, or the SPLIT_MODE environment variable)
       group               : ~80/10/10 split by block groups (default)
       leave_distance_out  : ALL Zenodo gunshots recorded at C.HOLDOUT_DISTANCE_M go to the test set
       leave_weapon_out    : ALL Zenodo gunshots of C.HOLDOUT_WEAPON go to the test set
     The last two answer the field question "does it work at a distance / for a weapon it never saw?".
     Negatives are always split by block groups.
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config as C


def add_groups(df):
    df["group"] = df["group_id"]
    B = C.BLOCK_GROUP_SIZE
    if not B or B < 2:
        return df
    key = (df["source"] + "|" + df["class_name"] + "|" + df["subtype"].fillna("").astype(str) + "|"
           + df["distance_m"].fillna(-1).astype(str))
    for k in key.unique():
        idx = df.index[key == k]
        files = sorted(df.loc[idx, "group_id"].unique())
        block = {f: i // B for i, f in enumerate(files)}
        df.loc[idx, "group"] = k + "#" + df.loc[idx, "group_id"].map(block).astype(str)
    return df


def fold_indices(sub, n_wanted):
    """Split `sub` into k folds (k <= n_wanted) without breaking any group. Returns a list of index arrays."""
    n_groups = sub["group"].nunique()
    if n_groups < 3:
        raise SystemExit(f"Only {n_groups} groups available for {len(sub)} clips - cannot split. "
                         f"Lower C.BLOCK_GROUP_SIZE or add more data.")
    k = max(2, min(n_wanted, n_groups))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=C.SEED)
    return [sub.index[idx] for _, idx in sgkf.split(sub, sub["class_name"], groups=sub["group"])]


def class_folds(df, sub):
    """Choose test and validation clips CLASS BY CLASS, so that every class (lions, storm, car_backfire, ...)
    is represented in val and test. Returns (test_index, val_index)."""
    test, val = [], []
    for cls, part in sub.groupby("class_name"):
        if part["group"].nunique() < 3:
            print(f"[warn] class {cls!r} has too few block groups -> splitting it file by file instead")
            df.loc[part.index, "group"] = part["group_id"]
        folds = fold_indices(df.loc[part.index], C.N_SPLITS)
        test += list(folds[0])
        val += list(folds[1])
    return test, val


def main():
    df = pd.read_csv(C.CLIPS_CSV)
    df = add_groups(df)
    df["split"] = "train"
    print(f"[info] SPLIT_MODE = {C.SPLIT_MODE}, BLOCK_GROUP_SIZE = {C.BLOCK_GROUP_SIZE}, "
          f"{df['group'].nunique()} groups")

    if C.SPLIT_MODE == "group":
        test_idx, val_idx = class_folds(df, df)
        df.loc[test_idx, "split"] = "test"
        df.loc[val_idx, "split"] = "val"
    else:
        neg = df[df.binary_name == "non_gunshot"]
        test_idx, val_idx = class_folds(df, neg)
        df.loc[test_idx, "split"] = "test"
        df.loc[val_idx, "split"] = "val"

        gun = df[df.binary_name == "gunshot"]
        if C.SPLIT_MODE == "leave_distance_out":
            hold = gun[(gun.source == "zenodo") & (gun.distance_m == C.HOLDOUT_DISTANCE_M)]
            what = f"{C.HOLDOUT_DISTANCE_M} m"
        elif C.SPLIT_MODE == "leave_weapon_out":
            hold = gun[(gun.source == "zenodo") & (gun.subtype.str.lower() == C.HOLDOUT_WEAPON.lower())]
            what = f"weapon '{C.HOLDOUT_WEAPON}'"
        else:
            raise SystemExit(f"Unknown SPLIT_MODE {C.SPLIT_MODE!r}")
        if hold.empty:
            raise SystemExit(f"No Zenodo gunshots found for the hold-out {what}. Check config.py.")
        df.loc[hold.index, "split"] = "test"
        rest = gun.drop(hold.index)
        _, gval = class_folds(df, rest)
        df.loc[gval, "split"] = "val"
        print(f"[info] all Zenodo gunshots with {what} ({len(hold)} clips) are in the TEST set only")

    # ---- sanity checks
    assert (df.groupby("group")["split"].nunique() == 1).all(), "leakage: a group appears in two splits"
    for sp in ("train", "val", "test"):
        part = df[df.split == sp]
        if part.binary_name.nunique() < 2:
            raise SystemExit(f"The {sp} split has only one class ({part.binary_name.unique()}). "
                             f"Add data, lower C.BLOCK_GROUP_SIZE or change C.SEED.")

    df.to_csv(C.SPLIT_CSV, index=False)
    print(pd.crosstab(df.class_name, df.split), "\n")
    print(pd.crosstab(df.source, df.split), "\n")
    g = df[(df.binary_name == "gunshot") & df.distance_m.notna()]
    if len(g):
        print("gunshot clips per distance (m) and split:\n", pd.crosstab(g.distance_m, g.split), "\n")
    print(f"[done] -> {C.SPLIT_CSV.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
