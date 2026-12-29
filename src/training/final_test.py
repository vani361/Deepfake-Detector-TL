"""
Final test of the detector (T1fix + J averaged), next to the simpler models.

  python -m src.training.final_test          rehearsal: validation data only. Fixes the scaling and cutoffs in results/settings.json
  python -m src.training.final_test OPEN     opens the sealed test sets, using those fixed settings. Do this once, at the very end.

A step that is already finished is not repeated: its saved tables are shown. Delete them to run it again.

Where the results are saved (split = val or test):
  results/DATASET/split_averages.csv         all detectors next to each other, averaged over the seeds
  results/DATASET/split_differences.csv      AUC of the final detector (seed 0) minus each other detector
  results/DATASET/DETECTOR/split.csv         one detector, one row per seed
  results/DATASET/MODEL/scores/              the score of every image (large, not on GitHub)

Models are taken from results/finetune_full (where train.py saves them) and otherwise from the Hugging Face repo.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.training.fit_layer import fit
from src.training.train import DEVICE, FFPP, REPO, ROOT, load_ffpp, load_kaggle, predict

# ================================================================
# SETTINGS
# ================================================================

SEEDS = [0, 1, 2]
FINAL = ["T1fix", "J"]                      # these two are averaged
PREVIOUS = ["L2K", "J"]                     # the earlier choice, averaged the same way, for comparison
BASELINES = ["L2", "H", "F"]                # seed 0 only, for comparison
FILES = {"J_seed0": "Jsnap_seed0", "H_seed0": "Hsnap_seed0"}      # the repeat runs, which the validation tables used
LOCAL = ROOT / "results/finetune_full"
KAGGLE_VAL_PER_CLASS = 1000
DATASETS = ("ffpp", "kaggle", "faceshifter")
OUT = ROOT / "results"
SETTINGS = OUT / "settings.json"
KEYS = ["label", "method", "video"]


# ================================================================ DATA
def load_faceshifter(split):
    real, fake = {"val": ("val/real/original", "val_unseen/fake/FaceShifter"),
                  "test": ("test/real/original", "eval_only/fake/FaceShifter")}[split]
    rows = [(str(p), label, folder.split("/")[-1], v.name)
            for folder, label in ((real, 0), (fake, 1)) for v in sorted((FFPP / folder).iterdir()) if v.is_dir()
            for p in sorted(v.glob("f*/*.png"))]
    df = pd.DataFrame(rows, columns=["path", *KEYS])
    people = df.groupby("label")["video"].agg(lambda s: {v.split("_")[0] for v in s})
    assert people[1] <= people[0], f"FaceShifter {split}: some fakes show people who are not in the {split} split"
    return df


def load_images(name, split):
    if name == "ffpp":
        return load_ffpp(split)
    if name == "faceshifter":
        return load_faceshifter(split)
    return load_kaggle(split, KAGGLE_VAL_PER_CLASS if split == "val" else None)


# ================================================================
# SCORING
# ================================================================
def file_name(model):
    """A model you trained yourself (in results/finetune_full) is used first, otherwise the original run."""
    return model if (LOCAL / f"{model}_best").exists() else FILES.get(model, model)


def model_folder(model):
    name = f"{file_name(model)}_best"
    if (LOCAL / name).exists():
        return LOCAL / name
    return Path(snapshot_download(REPO, allow_patterns=f"finetune_full/{name}/*")) / "finetune_full" / name


def frame_scores(model, name, split):
    """
    model gives every face a fake probability, saved in a CSV.
    One row per image. Finished files are reused, so an interrupted run can continue.
    """
    run, seed = model.rsplit("_", 1)
    file = OUT / name / run / "scores" / f"{seed}_{split}.csv"
    if not file.exists():
        if (name, split) == ("ffpp", "val"):            # already scored at the end of training
            src = LOCAL / f"{file_name(model)}_ffpp_val.csv"
            if not src.exists():
                src = hf_hub_download(REPO, f"finetune_full/{src.name}")
            pred = pd.read_csv(src, dtype={"video": str})
        else:
            print(f"Scoring {model} on {name} {split}", flush=True)
            folder = model_folder(model)
            p = AutoImageProcessor.from_pretrained(folder)
            norm = np.array(p.image_mean, np.float32), np.array(p.image_std, np.float32)
            net = AutoModelForImageClassification.from_pretrained(folder).float().to(DEVICE)
            pred = predict(net, load_images(name, split), norm)
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".tmp")
        pred[[*KEYS, "prob"]].to_csv(tmp, index=False)
        tmp.replace(file)
    return pd.read_csv(file, dtype={"video": str})


def video_scores(model, name, split):
    """Average log-odds of a video's frames (a Kaggle image counts as a one-frame video)."""
    d = frame_scores(model, name, split)
    p = d["prob"].clip(1e-6, 1 - 1e-6)
    return d.assign(z=np.log(p / (1 - p))).groupby(KEYS)["z"].mean()


def detector_scores(members, name, split, scale):
    """
    puts T1fix and J on the same scale and averages them. This is the ensemble.
    """
    parts = [(video_scores(m, name, split) - scale[m][0]) / scale[m][1] for m in members]
    s = pd.concat(parts, axis=1)
    assert s.notna().all().all(), "The models were not scored on the same images"
    return s.mean(axis=1).rename("score").reset_index()


def trained_cutoff(d):
    """The cutoff of the last layer (see fit_layer.py), trained in the same way for every detector."""
    return fit(d["score"].to_numpy(), d["label"].to_numpy())[1]


# ================================================================ REPORT
def draws(d, n=1000):
    """
    Repeats the calculation 1,000 times on random re-picks of the people in the videos,
    which gives the low and high range around each AUC (bootstrapping).
    """
    images = set(d["method"]) <= {"real", "fake"}       # Kaggle images have no person name
    person = d["video"] if images else d["video"].str.split("_").str[0]
    code = pd.factorize(person)[0]
    order, rng = np.argsort(code, kind="stable"), np.random.default_rng(0)
    groups = np.split(order, np.cumsum(np.bincount(code))[:-1])
    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(n)]


def save(table, file):
    file.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(file, index=False)


def report(detectors, settings, split, names=DATASETS):
    """names: the datasets to report. Every dataset gets its own folder, with one folder per detector inside."""
    #reference detector (for comparison)
    first = f"{'+'.join(FINAL)}_seed{SEEDS[0]}"

    for name in names:
        rows, diffs = [], []
        scored = {k: detector_scores(m, name, split, settings["scale"]) for k, m in detectors.items()}
        d0 = scored[first] #score table of reference detector

        idx, y = draws(d0), d0["label"].to_numpy() #runs detector scores multiple times
        boot = {}
        for k, d in scored.items(): #scored dataframe of each detector
            assert d[KEYS].equals(d0[KEYS])
            s, cut = d["score"].to_numpy(), settings["cutoff"][k]["image" if name == "kaggle" else "video"] #score and cutoff
            boot[k] = np.array([roc_auc_score(y[i], s[i]) for i in idx]) #auc over 1000 resamples
            caught, passed = (s[y == 1] >= cut).mean(), (s[y == 0] < cut).mean()
            detector, seed = k.rsplit("_seed", 1)
            low, high = np.percentile(boot[k], [2.5, 97.5])
            row = {"detector": detector, "seed": int(seed), "auc": roc_auc_score(y, s), "low": low, "high": high,
                   "accuracy": (caught + passed) / 2, "fakes_caught": caught, "real_flagged": 1 - passed}
            if name == "ffpp": #auc of each fake method against real
                for m in sorted(set(d["method"]) - {"original"}):
                    q = ((d["label"] == 0) | (d["method"] == m)).to_numpy()
                    row[f"auc_{m}"] = roc_auc_score(y[q], s[q])
            rows.append(row)
            if k != first: #auc difference
                diffs.append((f"{first} - {k}", roc_auc_score(y, d0["score"]) - roc_auc_score(y, s),
                              *np.percentile(boot[first] - boot[k], [2.5, 97.5])))

        t = pd.DataFrame(rows)
        for detector, d in t.groupby("detector", sort=False): #one file per detector
            save(d.drop(columns="detector"), OUT / name / detector / f"{split}.csv")
        #for 3 seeds-> take avg
        seeds = t.groupby("detector", sort=False)
        averages = seeds.mean().drop(columns=["seed", "low", "high"])
        averages.insert(0, "seeds", seeds.size())
        save(averages.reset_index(), OUT / name / f"{split}_averages.csv")
        save(pd.DataFrame(diffs, columns=["comparison", "auc_difference", "low", "high"]), OUT / name / f"{split}_differences.csv")
    show_saved(detectors, split, names)


def show_saved(detectors, split, names=DATASETS):
    """Show the saved tables. False if they are missing, or were made for other detectors."""
    runs = pd.Series([k.rsplit("_seed", 1) for k in detectors])
    order = list(dict.fromkeys(runs.str[0]))
    shown = []
    for name in names:
        files = {k: OUT / name / k / f"{split}.csv" for k in order}
        both = [OUT / name / f"{split}_{kind}.csv" for kind in ("averages", "differences")]
        if not all(f.exists() for f in [*files.values(), *both]):
            return False
        each = pd.concat([pd.read_csv(f).assign(detector=k) for k, f in files.items()], ignore_index=True)
        if set(each["detector"] + "_seed" + each["seed"].astype(str)) != set(detectors) or set(pd.read_csv(both[0])["detector"]) != set(order):
            return False
        each = each[["detector", *each.columns.drop("detector")]]
        shown += [(f"{name} {split}: {kind}", t) for kind, t in
                  (("each seed", each), ("differences", pd.read_csv(both[1])), ("averages", pd.read_csv(both[0])))]
    for title, t in shown:
        print(f"\n===== {title}\n{t.round(3).to_string(index=False)}")
    return True


def already_finished(detectors, split, names=DATASETS):
    if not show_saved(detectors, split, names):
        return False
    print(f"\nAlready finished, nothing was scored again. The tables are in {OUT}, in: {', '.join(names)}")
    return True


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    #Build a list of detectors to evaluate
    detectors = {f"{'+'.join(FINAL)}_seed{s}": [f"{m}_seed{s}" for m in FINAL] for s in SEEDS}
    detectors |= {f"{'+'.join(PREVIOUS)}_seed{s}": [f"{m}_seed{s}" for m in PREVIOUS] for s in SEEDS}
    detectors |= {f"{m}_seed{s}": [f"{m}_seed{s}"] for s in SEEDS for m in FINAL}
    detectors |= {f"{m}_seed0": [f"{m}_seed0"] for m in BASELINES}

    if sys.argv[1:] == ["OPEN"]:
        assert SETTINGS.exists(), "Run the rehearsal first: python -m src.training.final_test"
        settings = json.loads(SETTINGS.read_text())
        assert settings["detectors"] == detectors, "SEEDS or models changed since the rehearsal: run the rehearsal again first"
        if already_finished(detectors, "test"): #checks if test results already exists
            return
        report(detectors, settings, "test")
        return
    assert not sys.argv[1:], "Use no word (rehearsal) or OPEN"
    if SETTINGS.exists() and json.loads(SETTINGS.read_text())["detectors"] == detectors and already_finished(detectors, "val"):
        return
    assert not list(OUT.glob("*/*/scores/*_test.csv")), "The test sets were already opened, so the settings must not change any more"

    models = sorted({m for ms in detectors.values() for m in ms})
    scale = {}
    #for each model, scale stores mean and std of val scores  (balanced weightage given)
    for m in models:
        z = video_scores(m, "ffpp", "val")
        scale[m] = [float(z.mean()), float(z.std())]
    cutoff = {k: {"video": trained_cutoff(detector_scores(ms, "ffpp", "val", scale)),
                  "image": trained_cutoff(detector_scores(ms, "kaggle", "val", scale))} for k, ms in detectors.items()}
    settings = {"detectors": detectors, "scale": scale, "cutoff": cutoff}
    SETTINGS.write_text(json.dumps(settings, indent=1))
    report(detectors, settings, "val")

    print("\n===== Test files found (counted only, not scored)")
    for name in DATASETS:
        d = load_images(name, "test")
        print(d.groupby(["label", "method"]).agg(videos=("video", "nunique"), images=("path", "size")).to_string())


if __name__ == "__main__":
    main()
