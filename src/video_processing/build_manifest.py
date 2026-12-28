from __future__ import annotations
import json
import urllib.request
from pathlib import Path
import kagglehub
import pandas as pd
import os
BASE_URL = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits"

def get_raw_root() -> Path:
    """Folder that contains csv/, dataset/ and the FF++ videos.
    FFPP_ROOT, if set, should point directly at the FaceForensics++_C23 folder.
    """
    env = os.environ.get("FFPP_ROOT")
    if env:
        return Path(env)
    return Path(kagglehub.dataset_download("xdxd003/ff-c23/versions/1")) / "FaceForensics++_C23"

def download_official_splits(split_dir: Path) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train.json", "val.json", "test.json"):
        dest = split_dir / name
        if not dest.exists():
            url = f"{BASE_URL}/{name}"
            print(f"Downloading {url} -> {dest}")
            urllib.request.urlretrieve(url, dest)
    print(f"Official splits ready in {split_dir}")

def normalize_metadata(df: pd.DataFrame, root:Path) -> pd.DataFrame:
    """Maps Kaggle FF++_Metadata.csv columns to what build_manifest expects."""
    df = df.copy()
    # Build full path to the mp4 file
    root = Path(root)
    df["filepath"] = df["File Path"].apply(lambda p: str(root / str(p).lstrip("/")))

    # Extract method (parent folder name) and video_id (filename without .mp4)
    df["method"] = df["File Path"].apply(lambda p: Path(p).parent.name)
    df["video_id"] = df["File Path"].apply(lambda p: Path(p).stem)

    # Lowercase/standardize label column name
    df["label"] = df["Label"].str.lower()

    # Flag corrupted/empty videos based on Frame Count
    df["is_corrupted"] = df["Frame Count"].fillna(0) <= 0

    return df

def load_official_splits(split_dir: str| Path) -> dict[str, str]:
    """Reads official train.json, val.json, test.json into {video_id: split}."""
    id_to_split = {}
    for split_name in ("train", "val", "test"):
        json_path = Path(split_dir) / f"{split_name}.json"
        with open(json_path, "r") as f:
            pairs = json.load(f)
        for a, b in pairs:
            # Zero-pad to 3 digits just in case, keeping as strings ("000", "003")
            id_to_split[str(a).zfill(3)] = split_name
            id_to_split[str(b).zfill(3)] = split_name
    return id_to_split


def get_base_id(video_id: str, method: str) -> str:
    if method == "DeepFakeDetection":
        return ""
    vid = str(video_id)
    return vid if method == "original" else vid.split("_")[0]


def build_manifest(
    metadata_csv: str | Path,
    split_dir: str | Path,          # folder containing train.json, val.json, test.json
    out_csv: str | Path,
    raw_root: str| Path,
    fake_methods: tuple = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"),
    train_fake_per_method: int | None = None,  # was 180. None = use all
    eval_per_method: int = 100,
    seed: int = 42,
):
    #build some features
    raw_df = pd.read_csv(metadata_csv)
    df = normalize_metadata(raw_df,raw_root)
    df = df[~df["is_corrupted"]].copy()

    # 1. Load official GitHub split
    id_to_split = load_official_splits(split_dir)
    df["base_id"] = [get_base_id(v, m) for v, m in zip(df["video_id"], df["method"])]
    df["split"] = df["base_id"].map(id_to_split).fillna("eval_only")

    # 2. Sanity check: verify both IDs in every paired fake share the exact same split
    pair_methods = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter")
    fk = df[df["method"].isin(pair_methods)]
    a = fk["video_id"].str.split("_").str[0].map(id_to_split)
    b = fk["video_id"].str.split("_").str[1].map(id_to_split)

    # Check if any video IDs in the Kaggle dataset were missing from the JSONs
    missing = a.isna().sum() + b.isna().sum()
    if missing > 0:
        print(f"Warning: {missing} fake ID references were not found in the JSON files.")
    assert (a == b).all(), "Leak or mismatch: a fake mixes IDs from different splits!"
    print("Official split sanity check PASSED (no cross-split leakage).")

    # 3.selection logic
    selected_parts = [df[df["method"] == "original"].copy()]

    #to prepare dataset, sample subset
    def select_subset(method: str, source_split: str | None = None, max_samples: int | None = None,
                      target_split: str | None = None, seed: int = 42) -> pd.DataFrame:

        sub = df[df["method"] == method]
        if source_split is not None:
            sub = sub[sub["split"]==source_split]
        if max_samples is not None and len(sub) > max_samples:
            sub = sub.sample(n=max_samples, random_state=seed)
        sub = sub.copy()
        if target_split is not None:
            sub["split"] = target_split
        return sub

    for method in fake_methods:
        #sample
        selected_parts.append(
            select_subset(method, source_split="train", max_samples=train_fake_per_method, seed=seed)
        )
        #don't sample for test,val for these methods
        selected_parts.append(
            select_subset(method, source_split="val")
        )
        selected_parts.append(
            select_subset(method, source_split="test")
        )

    # Unseen method (test identities only) + cross-domain external test(deepfakedetection folder)
    #sample for both
    selected_parts.append(
        select_subset("FaceShifter", source_split="val", target_split="val_unseen")
    )
    selected_parts.append(
        select_subset("FaceShifter", source_split="test", max_samples=eval_per_method, target_split="eval_only", seed=seed))

    selected_parts.append(
        select_subset("DeepFakeDetection", max_samples=eval_per_method, target_split="eval_only", seed=seed)
    )

    manifest = pd.concat(selected_parts, ignore_index=True) #creating a csv file
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True) #saving to out_csv path
    manifest.to_csv(out_csv, index=False)

    print(f"\nSaved manifest with {len(manifest)} videos to {out_csv}\n")
    print(pd.crosstab(manifest["method"], manifest["split"], margins=True))
    return manifest


if __name__ == "__main__":
    # download dataset
    print("Fetching dataset (downloads only if not already cached)...")
    RAW_DATA_ROOT = get_raw_root()
    METADATA_CSV = RAW_DATA_ROOT / "csv" / "FF++_Metadata.csv"

    if not METADATA_CSV.exists():
        raise FileNotFoundError(f"Dataset incomplete: {METADATA_CSV} is missing")

    n_videos = sum(1 for _ in RAW_DATA_ROOT.rglob("*.mp4"))
    print(f"Dataset ready at {RAW_DATA_ROOT} ({n_videos} videos found)")

    DATASET_DIR = RAW_DATA_ROOT / "dataset"
    SPLITS_DIR = DATASET_DIR / "splits"
    MANIFEST_CSV = DATASET_DIR / "manifest.csv"

    download_official_splits(SPLITS_DIR)
    build_manifest(
        metadata_csv=METADATA_CSV,
        split_dir=SPLITS_DIR,
        out_csv=MANIFEST_CSV,
        raw_root=RAW_DATA_ROOT,
    )
