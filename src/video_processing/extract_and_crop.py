"""
extract_and_crop.py

Reads manifest.csv, samples evenly spaced frames from each video, detects the
largest confident face with MTCNN (on a downscaled copy), crops it at full
resolution with a square margin, and saves only the 224x224 crops.

Run from the terminal (not a notebook):  python extract_and_crop.py
"""
from __future__ import annotations
import csv
import cv2
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from facenet_pytorch import MTCNN
from tqdm import tqdm
import kagglehub
import os
from src.video_processing.build_manifest import get_raw_root
_WORKER_DETECTOR = None

# Statuses that count as "finished" (deterministic, no point retrying).
# A row that also recorded an error is NOT treated as finished, so it gets retried.
FINAL_STATUSES = ("ok", "skipped", "partial", "low_faces")
PROBLEM_STATUSES = ("failed", "zero", "low_faces", "partial")
LOG_FIELDS = ["video_id", "method", "split", "saved", "status", "ambiguous_frames", "first_error"]

# --------------------------------------------------------------------------
# Worker setup
# --------------------------------------------------------------------------
def init_worker(device: str = "cpu"):
    global _WORKER_DETECTOR
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _WORKER_DETECTOR = MTCNN(keep_all=True, device=device)


# --------------------------------------------------------------------------
# Sampling / detection / cropping
# --------------------------------------------------------------------------
def sample_indices(frame_count: int, n_frames: int) -> list[int]:
    if frame_count <= 0:
        return []
    if frame_count <= n_frames:
        return list(range(frame_count))
    edges = np.linspace(0, frame_count, n_frames + 1).astype(int)
    rng = np.random.default_rng(frame_count)  # same indices for a real video and its fakes
    return [int(rng.integers(lo, max(lo + 1, hi))) for lo, hi in zip(edges[:-1], edges[1:])]


def too_small(h, w, det_max_side=720):
    """MTCNN crashes if the short side is under about 20 pixels (after the downscaling in detect_face)."""
    return min(h, w) * min(1.0, det_max_side / max(h, w)) < 21


def detect_face(detector, frame_bgr, min_prob=0.90, det_max_side=720):
    """Returns (box, ambiguous).

    box: float64 array [x1, y1, x2, y2] in ORIGINAL-resolution coordinates of the
         largest confident face, or None if no confident face was found.
    ambiguous: True if a second confident face is at least half the size of the largest.
    Always returns a 2-tuple.
    """
    h, w = frame_bgr.shape[:2]
    if too_small(h, w, det_max_side):
        return None, False
    scale = min(1.0, det_max_side / max(h, w))
    if scale < 1.0:
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr

    boxes, probs = detector.detect(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    if boxes is None or probs is None:
        return None, False

    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)   # None -> NaN -> filtered out
    keep = probs >= min_prob
    if not keep.any():
        return None, False

    boxes = boxes[keep]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = np.argsort(-areas)
    boxes, areas = boxes[order], areas[order]

    ambiguous = bool(len(boxes) > 1 and areas[1] >= 0.5 * areas[0])
    return boxes[0] / scale, ambiguous


def crop_face(frame, box, margin=0.3, size=224):
    """Square crop with margin; black padding if the box leaves the image.
    Reuse this exact function in training and in the web app."""
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + margin)
    if side < 8:
        raise ValueError("degenerate face box")

    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = int(round(cx + side / 2)), int(round(cy + side / 2))

    h, w = frame.shape[:2]
    pad_l, pad_t = max(0, -x1), max(0, -y1)
    pad_r, pad_b = max(0, x2 - w), max(0, y2 - h)
    padded = cv2.copyMakeBorder(frame, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=0)
    face = padded[y1 + pad_t:y2 + pad_t, x1 + pad_l:x2 + pad_l]
    return cv2.resize(face, (size, size), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------
# Per-video processing
# --------------------------------------------------------------------------
def _result(video_id, method, split, saved, status, ambiguous=0, first_error=""):
    return {
        "video_id": video_id, "method": method, "split": split, "saved": saved,
        "status": status, "ambiguous_frames": ambiguous, "first_error": first_error,
    }


def _clean_error(e: Exception) -> str:
    return f"{type(e).__name__}: {e}".replace("\n", " ")[:200]


def _process_video(args: tuple) -> dict:
    (video_id, label, method, split, filepath, out_root,
     n_frames, margin, size, min_prob, min_faces_ok) = args

    out_dir = Path(out_root) / split / label / method / str(video_id) / f"f{n_frames}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for tmp in out_dir.glob("*.tmp.png"):   # leftovers from a crashed run
        tmp.unlink(missing_ok=True)

    existing = len(list(out_dir.glob("??????.png")))
    if existing >= n_frames:
        return _result(video_id, method, split, existing, "skipped")

    cap = cv2.VideoCapture(str(filepath))
    if not cap.isOpened():
        return _result(video_id, method, split, 0, "failed_open")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = set(sample_indices(total, n_frames))
    if not wanted:
        cap.release()
        return _result(video_id, method, split, 0, "zero_frames")

    max_wanted = max(wanted)
    saved, ambiguous_count, first_error, i = 0, 0, "", 0

    try:
        while i <= max_wanted:
            if not cap.grab():
                break
            if i in wanted:
                try:  # one bad frame must not lose the whole video
                    ok, frame_bgr = cap.retrieve()
                    if ok and frame_bgr is not None:
                        box, ambiguous = detect_face(_WORKER_DETECTOR, frame_bgr, min_prob=min_prob)
                        if box is not None:
                            crop = crop_face(frame_bgr, box, margin=margin, size=size)
                            final_path = out_dir / f"{i:06d}.png"
                            tmp_path = out_dir / f"{i:06d}.tmp.png"
                            if crop.size > 0 and cv2.imwrite(str(tmp_path), crop):
                                tmp_path.replace(final_path)  # atomic rename
                                saved += 1
                                ambiguous_count += int(ambiguous)
                except Exception as e:
                    if not first_error:           # record it instead of hiding it
                        first_error = _clean_error(e)
            i += 1
    finally:
        cap.release()

    if saved < min_faces_ok:
        status = f"low_faces_{saved}"
    elif saved < n_frames:
        status = f"partial_{saved}"
    else:
        status = "ok"
    return _result(video_id, method, split, saved, status, ambiguous_count, first_error)


def process_video_worker(args: tuple) -> dict:
    """Safe wrapper: an exception never kills the pool."""
    try:
        return _process_video(args)
    except Exception as e:
        return _result(args[0], args[2], args[3], 0, f"failed_{type(e).__name__}", 0, _clean_error(e))


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def run_extract_and_crop(
    manifest_csv: str,
    out_base: str,
    n_frames_train: int = 10,
    n_frames_eval: int = 16,
    margin: float = 0.3,
    size: int = 224,
    min_prob: float = 0.90,
    min_faces_ok: int = 3,
    max_workers: int = 4,
    device: str = "cpu",
    limit_per_group: int | None = None,
):
    out_root = Path(out_base) / f"cropped_m{int(round(margin * 100))}_s{size}_p{int(round(min_prob * 100))}"
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "crop_log.csv"

    df = pd.read_csv(manifest_csv, dtype={"video_id": str})
    if limit_per_group is not None:
        df = df.groupby(["method", "split"], group_keys=False).head(limit_per_group)
    else:
        df.to_csv(out_root / "selected_videos.csv", index=False)

    # Resume: skip finished videos only; failed videos and videos that logged an error are retried
    done_keys = set()
    if log_path.exists():
        prev = pd.read_csv(log_path, dtype={"video_id": str})
        if "first_error" not in prev.columns:
            raise RuntimeError(f"{log_path} is from an older script version. Delete it and rerun.")
        finished = prev["status"].str.startswith(FINAL_STATUSES) & prev["first_error"].isna()
        prev = prev[finished]
        done_keys = set(zip(prev["method"], prev["video_id"], prev["split"]))
        print(f"Resuming: {len(done_keys)} videos already finished in {log_path}")

    tasks = []
    for row in df.itertuples(index=False):
        if (row.method, str(row.video_id), row.split) in done_keys:
            continue
        n_fr = n_frames_eval if row.split in ("val", "test", "eval_only", "val_unseen") else n_frames_train
        tasks.append((
            str(row.video_id), row.label, row.method, row.split, row.filepath,
            str(out_root), n_fr, margin, size, min_prob, min_faces_ok,
        ))

    if not tasks:
        print("Nothing to do: all selected videos are already processed.")
    else:
        print(f"Processing {len(tasks)} videos | workers={max_workers} | device={device}")
        write_header = not log_path.exists()

        with open(log_path, "a", newline="") as log_file:
            writer = csv.DictWriter(log_file, fieldnames=LOG_FIELDS)
            if write_header:
                writer.writeheader()
                log_file.flush()

            try:
                if max_workers <= 1:
                    init_worker(device)  # same setup, in this process
                    for t in tqdm(tasks, desc="Extracting & cropping"):
                        writer.writerow(process_video_worker(t))
                        log_file.flush()
                else:
                    with ProcessPoolExecutor(
                        max_workers=max_workers,
                        initializer=init_worker,
                        initargs=(device,),
                    ) as executor:
                        futures = [executor.submit(process_video_worker, t) for t in tasks]
                        for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting & cropping"):
                            writer.writerow(fut.result())
                            log_file.flush()
            except BrokenProcessPool:
                print("\nThe worker pool failed to start or a worker died (see any error printed above). "
                      "Progress is saved: fix the cause and rerun to resume.")
            except KeyboardInterrupt:
                print("\nInterrupted. Progress is saved: rerun to resume.")

    # ----- Summary (latest log row per video wins) -----
    if not log_path.exists():
        return
    full_log = pd.read_csv(log_path, dtype={"video_id": str})
    full_log = full_log.drop_duplicates(subset=["method", "video_id", "split"], keep="last")

    problems = full_log[full_log["status"].str.startswith(PROBLEM_STATUSES)]
    if not problems.empty:
        problems.to_csv(out_root / "crop_failures.csv", index=False)
        print(f"\n{len(problems)} low-face/partial/failed videos -> {out_root / 'crop_failures.csv'}")

    full_log["status_group"] = full_log["status"].str.replace(r"_\d+$", "", regex=True)
    print("\nStatus counts per method:")
    print(pd.crosstab(full_log["method"], full_log["status_group"]).to_string())

    errors = full_log["first_error"].dropna()
    if not errors.empty:
        print("\nMost common errors (first error per video):")
        print(errors.value_counts().head(5).to_string())

    print(f"\nVideos with ambiguous (multi-face) frames: {int((full_log['ambiguous_frames'] > 0).sum())}")
    print(f"Total face crops on disk (per log): {int(full_log['saved'].sum()):,}")
    print(f"Output folder: {out_root}")


def crop_new_video(path, detector, n_frames=16):
    """Face crops (BGR, 224x224) of one new video (inference). Nothing is saved; an empty list means no face was found."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"could not open {path}")
    wanted = set(sample_indices(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), n_frames))
    faces = []
    for i in range(max(wanted, default=-1) + 1):
        if not cap.grab():
            break
        if i in wanted:
            ok, frame = cap.retrieve()
            box = detect_face(detector, frame)[0] if ok else None
            if box is not None:
                faces.append(crop_face(frame, box))
    cap.release()
    return faces

if __name__ == "__main__":
    RAW_DATA_ROOT = get_raw_root()
    DATASET_DIR = RAW_DATA_ROOT / "dataset"
    MANIFEST_CSV = DATASET_DIR / "manifest.csv"

    run_extract_and_crop(
        manifest_csv=f"{MANIFEST_CSV}",
        out_base=f"{DATASET_DIR}",
        n_frames_train=10,
        n_frames_eval=16,
        margin=0.3,
        size=224,
        min_prob=0.90,
        min_faces_ok=3,
        max_workers=4,
        device="cpu",
        limit_per_group=None,   # smoke test first! set to None for the full run
    )