"""Crop the Kaggle images with the same detector as FF++.
Run from the repo folder:  python -m src.image_processing.images_extract_and_crop"""
import csv
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import kagglehub
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

import src.video_processing.extract_and_crop as ec

# ================================================================ SETTINGS
LIMIT = None  # images per split and class for a first test. Set to None for all images
WORKERS = 6
MARGIN, SIZE, MIN_PROB = 0.3, 224, 0.90  # same as the FF++ crops
MAX_DIST = 4  # dHash distance that counts as a duplicate
SPLITS = {"Train": "train", "Validation": "val", "Test": "test"}


def get_raw_root():
    return Path(kagglehub.dataset_download("manjilkarki/deepfake-and-real-images"))/"Dataset"

FIELDS = ["crop", "status", "ambiguous", "crop_side_px", "padded", "dhash", "error"]


def list_images(root):
    rows = []
    for folder, split in SPLITS.items():
        for label, name in enumerate(["real", "fake"]):  # 0 = real, 1 = fake
            files = sorted((root / folder / name.capitalize()).glob("*.jpg"))
            if LIMIT:
                files = random.Random(0).sample(files, min(LIMIT, len(files)))
            rows += [(str(p), split, label, f"{split}/{name}/{p.stem}.png") for p in files]
    return pd.DataFrame(rows, columns=["original", "split", "label", "crop"])


def dhash(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return "h" + np.packbits(a[:, 1:] > a[:, :-1]).tobytes().hex()  # "h" keeps it text in the CSV


def crop_inside(frame, box):
    """Same square and margin as FF++, but shifted (or shrunk) to stay inside the image: no black borders."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    side = int(round(min(max(x2 - x1, y2 - y1) * (1 + MARGIN), h, w)))
    if side < 8:
        raise ValueError("degenerate face box")
    left = int(round(min(max((x1 + x2) / 2 - side / 2, 0), w - side)))
    top = int(round(min(max((y1 + y2) / 2 - side / 2, 0), h - side)))
    return cv2.resize(frame[top:top + side, left:left + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def crop_one(job):
    original, name, out = job
    row = dict(crop=name, status="no_face")
    try:
        row["dhash"] = dhash(original)
        frame = cv2.imread(original)
        if frame is None:
            raise OSError("could not read the image")
        box, row["ambiguous"] = ec.detect_face(ec._WORKER_DETECTOR, frame, min_prob=MIN_PROB)
        if box is not None:
            face = crop_inside(frame, box)
            x1, y1, x2, y2 = box
            side, h, w = max(x2 - x1, y2 - y1) * (1 + MARGIN), *frame.shape[:2]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            row["crop_side_px"] = round(side, 1)
            row["padded"] = bool(min(cx, cy) < side / 2 or cx + side / 2 > w or cy + side / 2 > h)
            if not cv2.imwrite(str(Path(out) / name), face):
                raise OSError("could not write the crop")
            row["status"] = "ok"
    except Exception as e:  # one bad image must not stop the run
        row["status"], row["error"] = "error", f"{type(e).__name__}: {e}".replace("\n", " ")[:200]
    return row


def crop_new_image(path, detector):
    """Face crop (BGR, 224x224) of one new image, or None if no face is found. Nothing is saved or logged."""
    frame = cv2.imread(str(path))
    if frame is None:
        raise OSError(f"could not read {path}")
    box, _ = ec.detect_face(detector, frame, min_prob=MIN_PROB)
    return None if box is None else crop_inside(frame, box)


def flag_duplicates(df):
    raw = np.stack([np.frombuffer(bytes.fromhex(x[1:]), np.uint8) for x in df["dhash"]])
    bits = np.unpackbits(raw, axis=1).astype(np.float32) * 2 - 1  # distance = (64 - dot product) / 2
    split = df["split"].to_numpy()
    repeated = df.duplicated(["split", "dhash"])
    conflict = df.groupby(["split", "dhash"])["label"].transform("nunique") > 1
    df["duplicate"] = repeated | conflict
    # val must not resemble train; test must not resemble train or val
    for name, refs in {"val": ["train"], "test": ["train", "val"]}.items():
        # torch, because numpy prints false "divide by zero" warnings for this product on Apple chips
        ref, query = torch.from_numpy(bits[np.isin(split, refs)]).T, torch.from_numpy(bits[split == name])
        nearest = torch.cat([(64 - (q @ ref).amax(1)) / 2 for q in query.split(512)]).numpy()
        df.loc[split == name, "duplicate"] |= nearest <= MAX_DIST
    return df


def match_sizes(df):
    """Mark equal numbers of real and fake images in every 4-pixel face-size range, so size gives nothing away.
    train.py uses only the images marked here. The same images are chosen every time."""
    d = df[df["use"] & (df["padded"].astype(str) == "False")]
    keep = []
    for _, g in d.groupby(["split", d["crop_side_px"] // 4]):
        n = min((g["label"] == 0).sum(), (g["label"] == 1).sum())
        for label in (0, 1):
            keep += list(g[g["label"] == label].sample(n, random_state=0).index)
    df["matched"] = df.index.isin(keep)
    return df


def main():
    root = get_raw_root()
    out = root.parent / "cropped_m30_s224_p90"
    log_file = out / "crop_log.csv"
    for s in SPLITS.values():
        for c in ("real", "fake"):
            (out / s / c).mkdir(parents=True, exist_ok=True)
    df = list_images(root)

    # Resume: images already in the log are skipped, except ones that hit an error
    done = set()
    if log_file.exists():
        old = pd.read_csv(log_file)
        done = set(old.loc[old["status"] != "error", "crop"])
    jobs = [(o, c, str(out)) for o, c in zip(df["original"], df["crop"]) if c not in done]
    print(f"{len(df)} images, {len(done)} already done, {len(jobs)} to do -> {out}")

    new_log = not log_file.exists()
    with open(log_file, "a", newline="") as f, \
            ProcessPoolExecutor(WORKERS, initializer=ec.init_worker, initargs=("cpu",)) as pool:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_log:
            writer.writeheader()
        for row in tqdm(pool.map(crop_one, jobs, chunksize=16), total=len(jobs), desc="cropping"):
            writer.writerow(row)

    log = pd.read_csv(log_file).drop_duplicates("crop", keep="last")
    df = df.merge(log, on="crop", validate="one_to_one")
    df = flag_duplicates(df[df["dhash"].notna()].reset_index(drop=True))
    df["use"] = (df["status"] == "ok") & ~df["duplicate"]
    df = match_sizes(df)
    tmp = out / "manifest.tmp"  # write first, then rename: never a half-written manifest
    df.to_csv(tmp, index=False)
    tmp.replace(out / "manifest.csv")

    ok = df[df["status"] == "ok"]
    by = ["split", "label"]
    print(pd.DataFrame({
        "images": df.groupby(by).size(),
        "face_found": (df["status"] == "ok").groupby([df["split"], df["label"]]).mean(),
        "usable": df.groupby(by)["use"].sum(),
        "matched": df.groupby(by)["matched"].sum(),
        "median_crop_px": ok.groupby(by)["crop_side_px"].median(),
        "padded": ok["padded"].astype(float).groupby([ok["split"], ok["label"]]).mean(),
        "two_faces": ok["ambiguous"].astype(float).groupby([ok["split"], ok["label"]]).mean(),
    }).round(3).to_string())
    print("\nStatus:", df["status"].value_counts().to_dict())
    if df["error"].notna().any():
        print("Errors:\n", df["error"].value_counts().head().to_string())


if __name__ == "__main__":
    main()