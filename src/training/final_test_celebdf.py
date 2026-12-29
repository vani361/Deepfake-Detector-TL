"""
Extra final test: the official Celeb-DF v2 test list (new people, new videos, new fake method).
Uses the scaling and cutoffs already fixed in results/final/settings.json; nothing is trained or chosen here.

  python -m src.training.final_test_celebdf check     crops a few videos and loads one model, but shows no scores
  python -m src.training.final_test_celebdf           the real test

Made for Kaggle (see notebooks/celebdf_test.ipynb). Somewhere else, set CELEB_INPUT to the dataset folder.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import src.video_processing.extract_and_crop as ec
from src.training import final_test as ft

INPUT = Path(os.environ.get("CELEB_INPUT", "/kaggle/input"))
CROPS = Path(os.environ.get("CELEB_CROPS", "/tmp/celebdf_crops"))
MIN_FACES = 3                   # videos with fewer faces get no answer, as in predict.py
SKIP = ("F_",)                  # skipping this baseline

def load_list():
    lists = sorted(INPUT.rglob("List_of_testing_videos.txt"))
    assert lists, "Celeb-DF v2 was not found: add the dataset reubensuju/celeb-df-v2"
    rows = []
    for line in lists[0].read_text().splitlines():
        if line.strip():
            flag, name = line.split()
            folder, label = name.split("/")[0], int(name.startswith("Celeb-synthesis"))     # 0 = real, 1 = fake
            assert int(flag) == 1 - label, line                                             # the official list uses 1 = real
            rows.append((label, folder, Path(name).stem, str(lists[0].parent / name)))
    d = pd.DataFrame(rows, columns=[*ft.KEYS, "file"])
    missing = [f for f in d["file"] if not Path(f).exists()]
    assert not missing, f"{len(missing)} videos are missing, for example {missing[:2]}"
    return d


def crop(job):
    """Saves the face crops of one video. Finished videos are skipped, so an interrupted run can continue."""
    file, folder = job
    if not (folder / "done").exists():
        folder.mkdir(parents=True, exist_ok=True)
        for i, face in enumerate(ec.crop_new_video(file, ec._WORKER_DETECTOR)):
            assert cv2.imwrite(str(folder / f"{i:02d}.png"), face)
        (folder / "done").touch()
    return len(list(folder.glob("*.png")))


def report(settings, detectors):
    rows, picks = [], None
    for k, members in detectors.items():
        d = ft.detector_scores(members, "celebdf", "test", settings["scale"])
        s, y, cutoff = d["score"].to_numpy(), d["label"].to_numpy(), settings["cutoff"][k]["video"]
        if picks is None:       # resample people, keeping each person's videos together (YouTube videos count one by one)
            person = d["video"].str.split("_").str[0].where(d["method"] != "YouTube-real", "youtube" + d["video"])
            code, rng = pd.factorize(person)[0], np.random.default_rng(0)
            groups = [np.flatnonzero(code == c) for c in range(code.max() + 1)]
            picks = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(1000)]
        boot = [roc_auc_score(y[i], s[i]) for i in picks if 0 < y[i].mean() < 1]
        flagged = (d["score"] >= cutoff).groupby(d["method"]).mean()
        rows.append((k, roc_auc_score(y, s), *np.percentile(boot, [2.5, 97.5]), (s[y == 1] >= cutoff).mean(),
                     (s[y == 0] >= cutoff).mean(), flagged["Celeb-real"], flagged["YouTube-real"]))
    t = pd.DataFrame(rows, columns=["detector", "auc", "low", "high", "fakes_caught", "real_flagged", "celeb_real_flagged", "youtube_real_flagged"])
    g = t.drop(columns=["low", "high"]).assign(detector=t["detector"].str.rsplit("_seed", n=1).str[0]).groupby("detector", sort=False)
    a = g.mean().assign(seeds=g.size()).reset_index()
    for title, x in (("summary", t), ("averages", a)):
        x.round(4).to_csv(ft.OUT / f"celebdf_{title}.csv", index=False)
        print(f"\n===== celebdf {title}\n{x.round(3).to_string(index=False)}")


def main():
    check = sys.argv[1:] == ["check"]
    assert check or not sys.argv[1:], "Use no word (the real test) or check"
    d = load_list()
    print(d.groupby(["label", "method"]).size().to_string(), f"\n{len(d)} videos, using {ft.DEVICE}", flush=True)
    if check:
        d = d.groupby("method").head(3).reset_index(drop=True)
    d["folder"] = [CROPS / m / v for m, v in zip(d["method"], d["video"])]
    with ProcessPoolExecutor(os.cpu_count(), initializer=ec.init_worker) as pool:
        d["faces"] = list(tqdm(pool.map(crop, zip(d["file"], d["folder"])), total=len(d), desc="cropping", mininterval=20))
    few = d["faces"] < MIN_FACES
    print(f"Videos left out because fewer than {MIN_FACES} faces were found:", d[few].groupby("method").size().to_dict() or 0, flush=True)
    images = pd.DataFrame([(str(p), r.label, r.method, r.video) for r in d[~few].itertuples() for p in sorted(r.folder.glob("*.png"))],
                          columns=["path", *ft.KEYS])
    if check:
        ft.AutoModelForImageClassification.from_pretrained(ft.model_folder("T1fix_seed0"))
        print(f"Check finished: {len(images)} faces cropped and the model loads. No scores shown.")
        return
    ft.load_images = lambda name, split: images
    settings = json.loads(ft.SETTINGS.read_text())
    report(settings, {k: m for k, m in settings["detectors"].items() if not k.startswith(SKIP)})


if __name__ == "__main__":
    main()
