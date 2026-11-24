#!/usr/bin/env python3
"""
Wildlife Guardian - one pipeline that combines three modules
=============================================================
  1. AUDIO     gunshot detection   (log-mel spectrogram -> small CNN)
  2. VISION    human / poacher detection on camera-trap images (YOLOv8)
  3. SATELLITE animal movement corridors + road/rail conflict hotspots
               (GBIF + Sentinel-2 + DEM + OSM -> Random Forest -> least-cost paths)
  4. FUSION    every audio/camera detection is placed on the corridor map and
               scored, so a gunshot INSIDE a corridor near a HIGH hotspot
               ranks above one in empty terrain.

Usage
-----
  python wildlife_guardian.py audio       # train gunshot CNN
  python wildlife_guardian.py vision      # split dataset + train YOLO
  python wildlife_guardian.py corridor    # build corridors + hotspots
  python wildlife_guardian.py fuse --sensors sensors.csv
  python wildlife_guardian.py all --sensors sensors.csv

sensors.csv columns:  sensor_id, type (audio|camera), lat, lon, file [, timestamp]
Every stage imports its heavy libraries lazily, so you only need the packages
for the stage you run.  Edit the class C below; nothing else needs changing.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
IN_KAGGLE = os.path.exists("/kaggle")


# =====================================================================
# CONFIG  (the only part you normally edit)
# =====================================================================
class C:
    OUT = Path("/kaggle/working/wg_out" if IN_KAGGLE else "./wg_out")

    # ---- audio -------------------------------------------------------
    AUDIO_CSV = Path("data/clips_split.csv")      # your step-3 split file
    AUDIO_PATH_COL = "clip_path"
    AUDIO_LABEL_COL = "label"                      # column holding the class
    AUDIO_SPLIT_COL = "split"                      # train / val / test
    AUDIO_POSITIVE = {"gunshot", "1", "true"}      # values that mean "gunshot"
    SR, CLIP_S = 16000, 2.0
    N_FFT, HOP, N_MELS, FMIN, FMAX, TOP_DB = 1024, 256, 64, 20, 8000, 80   # 64 x 126 mel
    AUDIO_EPOCHS, AUDIO_BATCH = 30, 32
    AUDIO_THRESH = 0.5

    # ---- vision ------------------------------------------------------
    DATASET_ROOT = Path("/kaggle/input/datasets/amisha2704/wildlife-poacher-image-human")
    DATASET_DIR = DATASET_ROOT / "train"           # has images/ and labels/
    VISION_SPLIT_DIR = OUT / "dataset_split"
    VAL_RATIO, YOLO_MODEL, VISION_EPOCHS, IMG_SIZE, BATCH, SEED = 0.2, "yolov8n.pt", 50, 640, 16, 42
    CLASS_NAMES = None                              # e.g. ["human", "poacher", "animal"]
    THREAT_CLASSES = {"poacher", "human", "person"}  # None = every detection counts
    VISION_CONF = 0.25

    # ---- satellite / corridor ---------------------------------------
    BBOX = (78.0, 29.0, 79.3, 30.2)                 # W, S, E, N
    SPECIES = ["Elephas maximus", "Panthera tigris", "Panthera pardus", "Rusa unicolor", "Axis axis"]
    RES, CRS = 100, "EPSG:32644"                    # use EPSG:32643 for 72-78E
    S2_DATES, MIN_PRES = "2023-01-01/2023-12-31", 30
    OSM_ROOT = "/kaggle/input" if IN_KAGGLE else "./osm"   # folder holding roads/rails/rivers/villages .geojson

    # ---- fusion ------------------------------------------------------
    CORRIDOR_NEAR_M = 500       # "inside corridor" tolerance
    HOTSPOT_NEAR_M = 2000       # hotspot influence radius
    CORROBORATE_M = 3000        # audio+camera events this close support each other
    CORROBORATE_MIN = 30        # ...and this close in time (if timestamps exist)


def _p(name):  # output paths
    C.OUT.mkdir(parents=True, exist_ok=True)
    return C.OUT / name


# =====================================================================
# 1. AUDIO  -  gunshot classifier
# =====================================================================
def logmel(path):
    """Audio file -> (N_MELS, frames) log-mel image scaled to 0..1 (0 dB = loudest, -TOP_DB = floor)."""
    import librosa
    y, _ = librosa.load(str(path), sr=C.SR, mono=True, duration=C.CLIP_S)
    n = int(C.SR * C.CLIP_S)
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    S = librosa.feature.melspectrogram(y=y, sr=C.SR, n_fft=C.N_FFT, hop_length=C.HOP,
                                       n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX, power=2.0)
    db = librosa.power_to_db(S, ref=np.max, top_db=C.TOP_DB)
    return ((db + C.TOP_DB) / C.TOP_DB).astype(np.float32)


def _build_cnn(shape):
    import tensorflow as tf
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.Input(shape),
        L.Conv2D(16, 3, padding="same", activation="relu"), L.BatchNormalization(), L.MaxPool2D(2),
        L.Conv2D(32, 3, padding="same", activation="relu"), L.BatchNormalization(), L.MaxPool2D(2),
        L.Conv2D(64, 3, padding="same", activation="relu"), L.BatchNormalization(),
        L.GlobalAveragePooling2D(), L.Dropout(0.3), L.Dense(1, activation="sigmoid"),
    ])


def audio_train(save_images=False):
    import tensorflow as tf
    from sklearn.metrics import roc_auc_score, classification_report

    df = pd.read_csv(C.AUDIO_CSV)
    df["y"] = df[C.AUDIO_LABEL_COL].astype(str).str.lower().isin(C.AUDIO_POSITIVE).astype(int)
    data = {}
    for sp in ["train", "val", "test"]:
        d = df[df[C.AUDIO_SPLIT_COL] == sp]
        if d.empty:
            continue
        X = np.stack([logmel(p) for p in d[C.AUDIO_PATH_COL]])[..., None]
        data[sp] = (X, d.y.values)
        print(f"[audio] {sp}: {len(d)} clips, {d.y.sum()} gunshots")
        if save_images:
            import matplotlib.pyplot as plt
            for (p, yy, x) in zip(d[C.AUDIO_PATH_COL], d.y, X):
                folder = _p(f"spectrograms/{sp}/{'gunshot' if yy else 'non_gunshot'}")
                folder.mkdir(parents=True, exist_ok=True)
                plt.imsave(folder / (Path(p).stem + ".png"), np.flipud(x[..., 0]), cmap="magma", vmin=0, vmax=1)
    assert "train" in data, "No rows with split == 'train' in the audio CSV."

    Xtr, ytr = data["train"]
    val = data.get("val") or data.get("test")
    pos = max(1, int(ytr.sum())); neg = max(1, len(ytr) - pos)
    cw = {0: len(ytr) / (2 * neg), 1: len(ytr) / (2 * pos)}

    model = _build_cnn(Xtr.shape[1:])
    model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    cb = [tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)]
    model.fit(Xtr, ytr, validation_data=val, epochs=C.AUDIO_EPOCHS, batch_size=C.AUDIO_BATCH,
              class_weight=cw, callbacks=cb, verbose=2)
    if "test" in data:
        Xte, yte = data["test"]
        pr = model.predict(Xte, verbose=0).ravel()
        print("[audio] test AUC: %.3f" % roc_auc_score(yte, pr) if len(set(yte)) > 1 else "[audio] test has one class")
        print(classification_report(yte, pr >= C.AUDIO_THRESH, target_names=["non_gunshot", "gunshot"]))
    model.save(_p("audio_cnn.keras"))
    print("[audio] saved", _p("audio_cnn.keras"))


_AUDIO_MODEL = None


def audio_predict(path):
    """Probability (0..1) that the clip contains a gunshot."""
    global _AUDIO_MODEL
    if _AUDIO_MODEL is None:
        import tensorflow as tf
        _AUDIO_MODEL = tf.keras.models.load_model(_p("audio_cnn.keras"))
    return float(_AUDIO_MODEL.predict(logmel(path)[None, ..., None], verbose=0)[0, 0])


# =====================================================================
# 2. VISION  -  YOLOv8 human / poacher detector (from model.py)
# =====================================================================
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def vision_split():
    images = sorted(p for p in (C.DATASET_DIR / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
    random.seed(C.SEED); random.shuffle(images)
    n_val = max(1, int(len(images) * C.VAL_RATIO))
    splits = {"val": images[:n_val], "train": images[n_val:]}
    if C.VISION_SPLIT_DIR.exists():
        shutil.rmtree(C.VISION_SPLIT_DIR)
    for split, files in splits.items():
        (C.VISION_SPLIT_DIR / "images" / split).mkdir(parents=True)
        (C.VISION_SPLIT_DIR / "labels" / split).mkdir(parents=True)
        for img in files:
            shutil.copy(img, C.VISION_SPLIT_DIR / "images" / split / img.name)
            lab = C.DATASET_DIR / "labels" / (img.stem + ".txt")
            if lab.exists():
                shutil.copy(lab, C.VISION_SPLIT_DIR / "labels" / split / lab.name)
    print(f"[vision] train {len(splits['train'])} | val {len(splits['val'])}")


def vision_class_names():
    import yaml
    if C.CLASS_NAMES:
        return list(C.CLASS_NAMES)
    for yp in (p for p in C.DATASET_ROOT.rglob("*") if p.suffix.lower() in {".yaml", ".yml"}):
        try:
            cfg = yaml.safe_load(open(yp))
            if isinstance(cfg, dict) and "names" in cfg:
                names = cfg["names"]
                if isinstance(names, dict):
                    names = [names[k] for k in sorted(names, key=int)]
                print("[vision] class names from", yp)
                return list(names)
        except Exception as e:
            print(f"[vision] could not read {yp}: {e}")
    print("[vision] WARNING: no data.yaml found; inferring class ids. Set C.CLASS_NAMES for real names.")
    ids = set()
    for lf in (C.DATASET_DIR / "labels").glob("*.txt"):
        for line in open(lf):
            if line.strip():
                ids.add(int(float(line.split()[0])))
    return [f"class_{i}" for i in range(max(ids) + 1)]


def vision_train():
    import yaml, torch
    from ultralytics import YOLO
    vision_split()
    names = vision_class_names()
    ypath = C.VISION_SPLIT_DIR / "data.yaml"
    yaml.dump({"path": str(C.VISION_SPLIT_DIR), "train": "images/train", "val": "images/val",
               "nc": len(names), "names": names}, open(ypath, "w"), sort_keys=False)
    print(f"[vision] classes ({len(names)}): {names}")

    model = YOLO(C.YOLO_MODEL)
    model.train(data=str(ypath), epochs=C.VISION_EPOCHS, imgsz=C.IMG_SIZE, batch=C.BATCH,
                project=str(_p("runs")), name="poacher_det", exist_ok=True,
                device=0 if torch.cuda.is_available() else "cpu")
    m = model.val()
    print("[vision] mAP50:", m.box.map50, "| mAP50-95:", m.box.map)
    best = str(model.trainer.best)
    _p("vision_best.txt").write_text(best)
    YOLO(best).predict(source=str(C.VISION_SPLIT_DIR / "images" / "val"), save=True,
                       conf=C.VISION_CONF, project=str(_p("runs")), name="predictions", exist_ok=True)


_YOLO = None


def vision_predict(img):
    """Detect people/poachers in one image -> dict(max_conf, n_threat, detections)."""
    global _YOLO
    if _YOLO is None:
        from ultralytics import YOLO
        _YOLO = YOLO(_p("vision_best.txt").read_text().strip())
    r = _YOLO.predict(str(img), conf=C.VISION_CONF, verbose=False)[0]
    dets = [(r.names[int(b.cls)], float(b.conf)) for b in r.boxes]
    threat = [c for n, c in dets if C.THREAT_CLASSES is None or n.lower() in C.THREAT_CLASSES]
    return dict(max_conf=max(threat, default=0.0), n_threat=len(threat), detections=dets)


# =====================================================================
# 3. SATELLITE  -  habitat model, corridors, conflict hotspots
# =====================================================================
def run_corridor():
    import requests
    import geopandas as gpd
    import matplotlib.pyplot as plt
    from shapely.geometry import shape
    import pystac_client, planetary_computer as pc, odc.stac
    from rasterio import features as rfeat
    from scipy import ndimage as ndi
    from scipy.spatial.distance import cdist
    from skimage.graph import route_through_array
    from skimage.measure import label, regionprops
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score

    BBOX, RES, CRS = C.BBOX, C.RES, C.CRS
    W, S, E, N = BBOX
    rng = np.random.default_rng(42)

    # ---- GBIF sightings
    def gbif_occ(species, page=300, max_records=6000):
        rows, off = [], 0
        while off < max_records:
            r = requests.get("https://api.gbif.org/v1/occurrence/search", timeout=90, params=dict(
                scientificName=species, hasCoordinate="true", hasGeospatialIssue="false",
                decimalLatitude=f"{S},{N}", decimalLongitude=f"{W},{E}", limit=page, offset=off))
            r.raise_for_status(); j = r.json()
            rows += [dict(lon=x["decimalLongitude"], lat=x["decimalLatitude"], species=species, year=x.get("year"),
                          unc=x.get("coordinateUncertaintyInMeters")) for x in j["results"]]
            if j.get("endOfRecords"):
                break
            off += page
        return rows

    occ = []
    for sp in C.SPECIES:
        got = gbif_occ(sp); print(f"[corridor] {sp:20s} {len(got):5d} records"); occ += got
    occ = pd.DataFrame(occ)
    occ = occ[(occ.year.fillna(2000) >= 2000) & (occ.unc.fillna(0) <= 1000)].drop_duplicates(["lon", "lat", "species"])
    pres = gpd.GeoDataFrame(occ, geometry=gpd.points_from_xy(occ.lon, occ.lat), crs=4326).to_crs(CRS)
    print("[corridor] clean presence points:", len(pres))
    assert len(pres) >= C.MIN_PRES, "Too few GBIF points - widen BBOX or add species."
    pres.to_crs(4326).to_file(_p("sightings.geojson"), driver="GeoJSON")

    # ---- OpenStreetMap files
    def load_local(names, geoms):
        for n in names:
            fs = sorted(glob.glob(f"{C.OSM_ROOT}/**/{n.replace('.geojson', '*.geojson')}", recursive=True))
            if fs:
                print("[corridor] loading", fs)
                g = pd.concat([gpd.read_file(f, bbox=(W, S, E, N)) for f in fs], ignore_index=True)
                g = gpd.GeoDataFrame(g, crs=4326)
                return g[g.geom_type.isin(geoms)]
        return None

    def lines(names, kinds=None):
        g = load_local(names, ["LineString", "MultiLineString"])
        if g is None or len(g) == 0:
            return gpd.GeoDataFrame({"kind": []}, geometry=[], crs=CRS)
        k = next((c for c in ["fclass", "highway", "railway", "waterway"] if c in g.columns), None)
        g["kind"] = g[k] if k else ""
        if kinds and k:
            g = g[g.kind.isin(kinds)]
        return g[["kind", "geometry"]].to_crs(CRS)

    roads = lines(["roads.geojson", "gis_osm_roads_free_1.shp"], ["motorway", "trunk", "primary", "secondary", "tertiary"])
    rails = lines(["rails.geojson", "gis_osm_railways_free_1.shp"], ["rail"])
    rivers = lines(["rivers.geojson", "gis_osm_waterways_free_1.shp"], ["river"])
    v = load_local(["villages.geojson", "gis_osm_places_free_1.shp"], ["Point"])
    if v is not None and len(v):
        k = next((c for c in ["fclass", "place"] if c in v.columns), None)
        if k:
            v = v[v[k].isin(["village", "town", "city", "hamlet"])]
        vill = v[["geometry"]].to_crs(CRS)
    else:
        vill = gpd.GeoDataFrame({"name": []}, geometry=[], crs=CRS)
    print(f"[corridor] roads {len(roads)}, rail {len(rails)}, rivers {len(rivers)}, settlements {len(vill)}")
    assert len(roads) + len(rails) > 0, "No road/rail files found - check C.OSM_ROOT and file names."

    # ---- Planetary Computer rasters
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    wc = odc.stac.load(cat.search(collections=["esa-worldcover"], bbox=BBOX).item_collection(),
                       bands=["map"], crs=CRS, resolution=RES, bbox=BBOX, resampling="nearest").compute()
    gbx = wc.odc.geobox
    lc = wc["map"].isel(time=-1).values.astype(np.int16)
    H, Wd = lc.shape; T = gbx.transform
    dem = odc.stac.load(cat.search(collections=["cop-dem-glo-30"], bbox=BBOX).item_collection(), bands=["data"],
                        geobox=gbx, resampling="bilinear").compute()["data"].mean("time").values.astype(np.float32)
    s2_items = cat.search(collections=["sentinel-2-l2a"], bbox=BBOX, datetime=C.S2_DATES,
                          query={"eo:cloud_cover": {"lt": 15}}).item_collection()
    s2_items = sorted(s2_items, key=lambda i: i.properties["eo:cloud_cover"])[:40]
    print("[corridor] grid", H, "x", Wd, "| Sentinel-2 scenes:", len(s2_items))
    s2 = odc.stac.load(s2_items, bands=["B04", "B08", "SCL"], geobox=gbx, chunks={"x": 1024, "y": 1024},
                       groupby="solar_day", resampling={"SCL": "nearest", "*": "average"})
    red, nir = s2.B04.astype("float32"), s2.B08.astype("float32")
    ndvi = ((nir - red) / (nir + red)).where(s2.SCL.isin([4, 5, 6, 7]) & ((nir + red) > 0)).chunk({"time": -1})
    ndvi_med = ndvi.median("time", skipna=True).compute().values.astype(np.float32)
    ndvi_std = ndvi.std("time", skipna=True).compute().values.astype(np.float32)

    # ---- feature stack
    def rasterize(gdf, buffer=0):
        geoms = gdf.geometry.buffer(buffer) if buffer else gdf.geometry
        if len(geoms) == 0:
            return np.zeros((H, Wd), bool)
        return rfeat.rasterize([(g, 1) for g in geoms], out_shape=(H, Wd), transform=T, all_touched=True, fill=0).astype(bool)

    def dist_to(m):
        return (ndi.distance_transform_edt(~m) * RES).astype(np.float32) if m.any() else np.full((H, Wd), 1e5, np.float32)

    road_m, rail_m, river_m, vill_m = rasterize(roads), rasterize(rails), rasterize(rivers), rasterize(vill, 150)
    water_m, built_m = (lc == 80) | river_m, (lc == 50) | vill_m
    focal = lambda m, size=5: ndi.uniform_filter(m.astype(np.float32), size=size)
    slope = np.degrees(np.arctan(np.hypot(*np.gradient(dem, RES)))).astype(np.float32)
    feats = {"ndvi": ndvi_med, "ndvi_seasonality": ndvi_std, "elev": dem, "slope": slope,
             "tree_frac": focal(lc == 10), "grass_frac": focal(lc == 30), "crop_frac": focal(lc == 40),
             "built_frac": focal(built_m), "d_water": dist_to(water_m), "d_road": dist_to(road_m | rail_m),
             "d_built": dist_to(built_m)}
    names = list(feats); X_all = np.stack([feats[k] for k in names]).astype(np.float32)
    for i in range(len(names)):
        X_all[i][~np.isfinite(X_all[i])] = np.nanmedian(X_all[i])

    # ---- presence vs background training set
    x0, y0 = T.c, T.f
    cols = ((pres.geometry.x.values - x0) / RES).astype(int); rws = ((y0 - pres.geometry.y.values) / RES).astype(int)
    ok = (rws >= 0) & (rws < H) & (cols >= 0) & (cols < Wd) & (lc[np.clip(rws, 0, H - 1), np.clip(cols, 0, Wd - 1)] > 0)
    prc = pd.DataFrame({"r": rws[ok], "c": cols[ok]}).drop_duplicates()
    n_bg = max(5 * len(prc), 3000)
    br, bc = rng.integers(0, H, n_bg), rng.integers(0, Wd, n_bg)
    valid = lc[br, bc] > 0; br, bc = br[valid], bc[valid]
    R, Cc = np.r_[prc.r.values, br], np.r_[prc.c.values, bc]
    yv = np.r_[np.ones(len(prc)), np.zeros(len(br))].astype(int)
    X = X_all[:, R, Cc].T
    groups = (R // 100) * 1000 + (Cc // 100)

    mk = lambda: RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample",
                                        n_jobs=-1, random_state=0)
    aucs = []
    for tr, te in GroupKFold(n_splits=min(5, len(np.unique(groups)))).split(X, yv, groups):
        if yv[te].sum() == 0 or yv[tr].sum() == 0:
            continue
        aucs.append(roc_auc_score(yv[te], mk().fit(X[tr], yv[tr]).predict_proba(X[te])[:, 1]))
    print("[corridor] spatial-CV AUC: %.3f +/- %.3f" % (np.mean(aucs), np.std(aucs)))
    model = mk().fit(X, yv)
    print(pd.Series(model.feature_importances_, names).sort_values(ascending=False).round(3))
    flat = X_all.reshape(len(names), -1).T
    suit = np.concatenate([model.predict_proba(flat[i:i + 500000])[:, 1] for i in range(0, len(flat), 500000)])
    suit = suit.reshape(H, Wd).astype(np.float32); suit[lc == 0] = 0
    np.save(_p("suitability.npy"), suit)
    json.dump(dict(x0=x0, y0=y0, res=RES, H=H, W=Wd, crs=CRS), open(_p("grid.json"), "w"))

    # ---- resistance surface + least-cost corridors
    resist = 1 + 99 * (1 - suit) ** 2
    resist[road_m] += 15; resist[rail_m] += 25; resist[built_m] += 60; resist[lc == 80] += 40
    resist[lc == 0] = 1000
    core = label(suit >= np.quantile(suit[lc > 0], 0.95))
    props = sorted([p for p in regionprops(core) if p.area >= 20], key=lambda p: -p.area)[:15]
    seeds = []
    for p in props:
        rr, cc = p.coords[:, 0], p.coords[:, 1]; k = np.argmax(suit[rr, cc]); seeds.append((rr[k], cc[k]))
    assert len(seeds) >= 2, "Fewer than 2 core habitat patches found."
    usage = np.zeros((H, Wd), np.float32); done = set(); D = cdist(seeds, seeds)
    for i in range(len(seeds)):
        for j in np.argsort(D[i])[1:4]:
            key = tuple(sorted((i, int(j))))
            if key in done:
                continue
            done.add(key)
            path, _ = route_through_array(resist, seeds[i], seeds[int(j)], fully_connected=True, geometric=True)
            a, b = np.array(path).T; usage[a, b] += 1
    print(f"[corridor] core patches {len(seeds)}, paths {len(done)}")

    corr_mask = ndi.binary_dilation(usage > 0, iterations=3)
    corridors = gpd.GeoDataFrame(geometry=[shape(g) for g, val in rfeat.shapes(corr_mask.astype(np.uint8), mask=corr_mask, transform=T) if val == 1], crs=CRS)
    dil = ndi.maximum_filter(usage, size=7)
    corridors["usage"] = [float(dil[rfeat.rasterize([(g, 1)], out_shape=(H, Wd), transform=T, fill=0).astype(bool)].max())
                          for g in corridors.geometry]

    # ---- conflict hotspots
    def conflicts(lns, label_, weight):
        if len(lns) == 0:
            return gpd.GeoDataFrame(columns=["type", "weight", "usage", "geometry"], crs=CRS)
        x = gpd.overlay(lns[["geometry"]], corridors[["usage", "geometry"]], how="intersection", keep_geom_type=False)
        x = x[~x.is_empty].copy(); x["geometry"] = x.geometry.centroid; x["type"] = label_; x["weight"] = weight
        return x[["type", "weight", "usage", "geometry"]]

    conf = gpd.GeoDataFrame(pd.concat([conflicts(roads, "road", 1.0), conflicts(rails, "railway", 2.0)], ignore_index=True), crs=CRS)
    assert len(conf), "Corridors do not cross any road or railway."
    conf["cell"] = (conf.geometry.x // 1000).astype(int).astype(str) + "_" + (conf.geometry.y // 1000).astype(int).astype(str)
    hot = conf.groupby("cell").agg(type=("type", lambda s: "/".join(sorted(set(s)))), risk=("weight", "sum"),
                                   usage=("usage", "max"), x=("geometry", lambda g: g.x.mean()),
                                   y=("geometry", lambda g: g.y.mean())).reset_index()
    hot["risk"] = hot.risk * (1 + hot.usage)
    hot = gpd.GeoDataFrame(hot, geometry=gpd.points_from_xy(hot.x, hot.y), crs=CRS).sort_values("risk", ascending=False)
    hot["level"] = (pd.qcut(hot.risk.rank(method="first"), 3, labels=["LOW", "MEDIUM", "HIGH"]).astype(str)
                    if len(hot) >= 3 else "HIGH")
    print(f"[corridor] hotspots {len(hot)}")

    h = hot.to_crs(4326); h["lon"], h["lat"] = h.geometry.x, h.geometry.y
    h.to_file(_p("hotspots.geojson"), driver="GeoJSON")
    h[["lat", "lon", "type", "risk", "level"]].to_csv(_p("hotspots.csv"), index=False)
    corridors.to_crs(4326).to_file(_p("corridors.geojson"), driver="GeoJSON")

    ext = [x0, x0 + Wd * RES, y0 - H * RES, y0]
    fig, ax = plt.subplots(1, 2, figsize=(18, 8))
    ax[0].imshow(suit, extent=ext, cmap="YlGn"); ax[0].set_title("Habitat suitability")
    ax[1].imshow(suit, extent=ext, cmap="Greys", alpha=.5)
    corridors.plot(ax=ax[1], color="tab:green", alpha=.6)
    if len(roads): roads.plot(ax=ax[1], color="orange", lw=.5)
    if len(rails): rails.plot(ax=ax[1], color="black", lw=.8)
    hot.plot(ax=ax[1], color="red", markersize=25, zorder=5); pres.plot(ax=ax[1], color="blue", markersize=3)
    ax[1].set_title("Corridors, roads/rail, hotspots (red), sightings (blue)")
    plt.tight_layout(); plt.savefig(_p("corridor_map.png"), dpi=130); plt.close()
    print("[corridor] saved corridors, hotspots, suitability, map in", C.OUT)


# =====================================================================
# 4. FUSION  -  put audio + camera detections on the corridor map
# =====================================================================
def score_event(conf, weight, in_corridor, hot_dist_m, hot_level, corroborated):
    """Threat score. Weights are judgement calls - tune them."""
    s = conf * weight
    if in_corridor:
        s += 0.25
    if hot_dist_m is not None and hot_dist_m <= C.HOTSPOT_NEAR_M:
        s += {"HIGH": 0.20, "MEDIUM": 0.10, "LOW": 0.05}.get(hot_level, 0.05)
    if corroborated:
        s += 0.30
    return s


def score_level(s):
    return "CRITICAL" if s >= 1.2 else "HIGH" if s >= 0.8 else "MEDIUM" if s >= 0.5 else "LOW"


def run_fusion(sensors_csv):
    import geopandas as gpd
    import folium
    from folium.plugins import HeatMap

    sens = pd.read_csv(sensors_csv)
    ev = []
    for _, s in sens.iterrows():
        if s["type"] == "audio":
            conf, kind, thr, w = audio_predict(s["file"]), "gunshot", C.AUDIO_THRESH, 1.0
        elif s["type"] == "camera":
            conf, kind, thr, w = vision_predict(s["file"])["max_conf"], "human/poacher", C.VISION_CONF, 0.8
        else:
            print("skip unknown sensor type:", s["type"]); continue
        ev.append(dict(sensor_id=s["sensor_id"], type=s["type"], kind=kind, lat=s["lat"], lon=s["lon"], file=s["file"],
                       conf=round(conf, 3), detected=conf >= thr, weight=w,
                       ts=pd.to_datetime(s["timestamp"]) if "timestamp" in s and pd.notna(s.get("timestamp")) else pd.NaT))
    ev = pd.DataFrame(ev)
    g = gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev.lon, ev.lat), crs=4326).to_crs(C.CRS)

    corr = gpd.read_file(_p("corridors.geojson")).to_crs(C.CRS)
    hot = gpd.read_file(_p("hotspots.geojson")).to_crs(C.CRS)
    cu = corr.union_all() if hasattr(corr, "union_all") else corr.unary_union
    grid = json.load(open(_p("grid.json"))); suit = np.load(_p("suitability.npy"))

    rows = []
    for i, r in g.iterrows():
        pt = r.geometry
        d_corr = float(pt.distance(cu))
        hd = hot.geometry.distance(pt); j = hd.idxmin()
        rr, cc = int((grid["y0"] - pt.y) / grid["res"]), int((pt.x - grid["x0"]) / grid["res"])
        sv = float(suit[rr, cc]) if 0 <= rr < grid["H"] and 0 <= cc < grid["W"] else float("nan")
        corro = False
        if r.detected:
            for k, o in g.iterrows():
                if k == i or not o.detected or o.type == r.type:
                    continue
                near = pt.distance(o.geometry) <= C.CORROBORATE_M
                dt_ok = True if (pd.isna(r.ts) or pd.isna(o.ts)) else abs((r.ts - o.ts).total_seconds()) <= C.CORROBORATE_MIN * 60
                corro = corro or (near and dt_ok)
        sc = score_event(r.conf, r.weight, d_corr <= C.CORRIDOR_NEAR_M, float(hd[j]), hot.loc[j, "level"], corro) if r.detected else 0.0
        rows.append(dict(sensor_id=r.sensor_id, type=r.type, event=r.kind if r.detected else "none", conf=r.conf,
                         lat=r.lat, lon=r.lon, dist_to_corridor_m=round(d_corr), nearest_hotspot_m=round(float(hd[j])),
                         habitat_suitability=round(sv, 3), corroborated=corro, score=round(sc, 3),
                         priority=score_level(sc) if r.detected else "NONE"))
    out = pd.DataFrame(rows).sort_values("score", ascending=False)
    out.to_csv(_p("alerts.csv"), index=False)
    print(out.to_string(index=False))

    m = folium.Map(location=[(C.BBOX[1] + C.BBOX[3]) / 2, (C.BBOX[0] + C.BBOX[2]) / 2], zoom_start=9, tiles=None)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Satellite").add_to(m)
    folium.GeoJson(corr.to_crs(4326).simplify(0.0005).__geo_interface__, name="Corridors",
                   style_function=lambda f: {"color": "green", "weight": 1, "fillOpacity": .4}).add_to(m)
    hc = {"HIGH": "red", "MEDIUM": "orange", "LOW": "yellow"}
    for _, r in hot.to_crs(4326).iterrows():
        folium.CircleMarker([r.geometry.y, r.geometry.x], radius=5, color=hc.get(str(r.level), "red"), fill=True,
                            popup=f"road/rail hotspot | {r.level}").add_to(m)
    pc_ = {"CRITICAL": "darkred", "HIGH": "red", "MEDIUM": "orange", "LOW": "blue", "NONE": "gray"}
    for _, r in out.iterrows():
        folium.Marker([r.lat, r.lon], icon=folium.Icon(color=pc_[r.priority], icon="bell" if r.type == "audio" else "camera", prefix="fa"),
                      popup=f"{r.sensor_id} ({r.type}) {r.event} conf {r.conf} | {r.priority} score {r.score}").add_to(m)
    sp = _p("sightings.geojson")
    if sp.exists():
        s = gpd.read_file(sp); HeatMap([[p.y, p.x] for p in s.geometry], name="Sightings heatmap", radius=12, show=False).add_to(m)
    folium.LayerControl().add_to(m); m.save(_p("alerts_map.html"))
    print("[fusion] saved alerts.csv and alerts_map.html in", C.OUT)


# =====================================================================
# CLI
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description="Wildlife Guardian: audio + camera + satellite")
    ap.add_argument("stage", choices=["audio", "vision", "corridor", "fuse", "all"])
    ap.add_argument("--sensors", default="sensors.csv", help="CSV for the fusion stage")
    ap.add_argument("--audio-images", action="store_true", help="also save spectrogram PNGs")
    a = ap.parse_args()
    if a.stage in ("audio", "all"): audio_train(a.audio_images)
    if a.stage in ("vision", "all"): vision_train()
    if a.stage in ("corridor", "all"): run_corridor()
    if a.stage in ("fuse", "all"): run_fusion(a.sensors)


if __name__ == "__main__":
    main()
