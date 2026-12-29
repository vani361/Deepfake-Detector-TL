"""Trains the models.
Works on an NVIDIA GPU (Kaggle) and on Mac.
Run from the repo folder:  python -m src.training.train T1fix J --seed 0
  (--test = a short 20-step test)
Without a name, all runs are trained one after another.

The final detector is T1fix + J. The other runs are the experiments that led to it.
The face crops are looked up in the kagglehub cache.
===================================================================================
NOTE:
Set FFPP_CROPS and KAGGLE_CROPS if they are somewhere else.
===================================================================================
"""
import argparse, io, os, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

# ================================================================ SETTINGS
CONVNEXT = "facebook/convnext-tiny-224"
CLIP = "openai/clip-vit-base-patch16"
EFFNET = "google/efficientnet-b4"
RUNS = {                        # name: (model, training data, steps)
    "F": (CONVNEXT, ["ffpp"], 2000),
    "G": (CONVNEXT, ["ffpp", "kaggle"], 2000),
    "G4000": (CONVNEXT, ["ffpp", "kaggle"], 4000),      # sees as many FF++ images as F
    "H": (CLIP, ["ffpp"], 2000),
    "I": (EFFNET, ["ffpp"], 2000),
    "J": (CLIP, ["ffpp", "kaggle"], 4000),
    "K": (EFFNET, ["ffpp", "kaggle"], 4000),
    "L1": (CLIP, ["ffpp"], 2000),
    "L2": (CLIP, ["ffpp"], 2000),
    "L3": (CLIP, ["ffpp"], 4000),
    "L2K": (CLIP, ["ffpp", "kaggle"], 4000),
    "T1fix": (CLIP, ["ffpp", "kaggle"], 4000),          # L2K with a lower learning rate
    "T2": (CLIP, ["ffpp", "kaggle"], 4000),             # L2K with stronger image changes
}
#F to K -> fully fine-tuned
# these runs train ONLY the normalization layers + classifier, with this learning rate
NORM_ONLY = {"L1": 1e-4, "L2": 3e-4, "L3": 1e-3, "L2K": 3e-4, "T1fix": 1e-4, "T2": 3e-4}
DEGRADE_TWICE = {"T2"}          # half of the training images go through the random changes twice

ROOT = Path(__file__).resolve().parents[2]      # the repo folder, wherever the script is started from
CACHE = Path.home() / ".cache/kagglehub/datasets"
FFPP = Path(os.environ.get("FFPP_CROPS", CACHE / "xdxd003/ff-c23/versions/1/FaceForensics++_C23/dataset/cropped_m30_s224_p90"))
KAGGLE = Path(os.environ.get("KAGGLE_CROPS", CACHE / "manjilkarki/deepfake-and-real-images/versions/1/cropped_m30_s224_p90"))

REPO = "vanipatel/deepfake-runs"      # Hugging Face repo with the trained models

BATCH_SIZE, LR, WEIGHT_DECAY = 32, 3e-5, 0.05
VAL_FRAMES = 4                  # frames per val video during training; final scoring uses all
SIZE, WORKERS = 224, 4

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
CUDA = DEVICE == "cuda"

# On the Mac GPU (torch 2.6), a normalization layer whose input needs no gradient gets a badly wrong gradient itself.
# That happens in the first layer when most weights are frozen. Marking the input as needing one fixes it.
layer_norm = torch.nn.LayerNorm.forward


def safe_layer_norm(self, x):
    if torch.is_grad_enabled() and not x.requires_grad:
        x = x.detach().requires_grad_()
    return layer_norm(self, x)


torch.nn.LayerNorm.forward = safe_layer_norm


def forward(model, x):
    with torch.autocast("cuda", dtype=torch.float16, enabled=CUDA):
        return model(pixel_values=x.to(DEVICE, non_blocking=CUDA)).logits.float()


# ================================================================
# DATA   (0 = real, 1 = fake)
# ================================================================
def load_ffpp(split, max_frames=None):
    rows = []
    for video in sorted((FFPP / split).glob("*/*/*")):
        frames = sorted(video.glob("f*/*.png"))
        if max_frames and len(frames) > max_frames:
            frames = [frames[i] for i in np.linspace(0, len(frames) - 1, max_frames).astype(int)]
        rows += [(str(p), int(video.parts[-3] == "fake"), video.parts[-2], video.name) for p in frames]
    df = pd.DataFrame(rows, columns=["path", "label", "method", "video"]).assign(source="ffpp")
    assert df["label"].nunique() == 2, f"{split}: no images found, check the FFPP path"
    return df


def load_kaggle(split, per_class=None):
    m = pd.read_csv(KAGGLE / "manifest.csv")
    m = m[m["matched"] & (m["split"] == split)].sample(frac=1, random_state=0)
    if per_class:
        m = m.groupby("label").head(per_class)
    return pd.DataFrame({"path": [str(KAGGLE / c) for c in m["crop"]], "label": m["label"].to_numpy(),
                         "method": m["label"].map({0: "real", 1: "fake"}).to_numpy(),
                         "video": [Path(c).stem for c in m["crop"]], "source": "kaggle"})


def sampling_weights(df):
    """Equal chance for each source, then real/fake, then method, then video, then frame."""
    levels = ["source", "label", "method", "video"]
    w = np.full(len(df), 1 / df["source"].nunique())
    for i in range(1, len(levels)):
        w /= df.groupby(levels[:i])[levels[i]].transform("nunique").to_numpy()
    w /= df.groupby(levels)["path"].transform("size").to_numpy()
    return w / w.sum()


def trim_black(im):
    """Cut off fully black strips at the edges and keep a centred square."""
    dark = np.asarray(im).max(axis=2) <= 2
    rows, cols = dark.all(axis=1), dark.all(axis=0)
    if rows.all() or not (rows[0] or rows[-1] or cols[0] or cols[-1]):
        return im
    t, b, l, r = (int(v.argmin()) for v in (rows, rows[::-1], cols, cols[::-1]))
    w, h = im.size
    side = min(w - l - r, h - t - b)
    x, y = l + (w - l - r - side) // 2, t + (h - t - b - side) // 2
    return im.crop((x, y, x + side, y + side))


def augment(im, rng):
    w, h = im.size
    s = rng.uniform(0.8, 1.0)                                       # crop-margin jitter
    cw, ch = int(w * s), int(h * s)
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    im = im.crop((x, y, x + cw, y + ch)).resize((SIZE, SIZE), Image.BILINEAR)
    if rng.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.3:                                          # downscale, then upscale
        small = int(SIZE * rng.uniform(0.4, 0.9))
        im = im.resize((small, small), Image.BILINEAR).resize((SIZE, SIZE), Image.BILINEAR)
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))
    if rng.random() < 0.5:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=rng.randint(50, 95))
        im = Image.open(buf).convert("RGB")
    return im


class Images(Dataset):
    """order=None: every image once, no augmentation. Otherwise: training, beginning at position `start`."""

    def __init__(self, df, norm, order=None, seed=0, start=0, twice=False):
        self.mean, self.std = norm
        self.paths, self.labels = df["path"].tolist(), df["label"].tolist()
        self.order, self.seed, self.start, self.twice = order, seed, start, twice

    def __len__(self):
        return len(self.paths) if self.order is None else len(self.order) - self.start

    def __getitem__(self, i):
        i += self.start
        j = i if self.order is None else int(self.order[i])
        with Image.open(self.paths[j]) as im:
            im = trim_black(im.convert("RGB"))
        if self.order is None:
            im = im.resize((SIZE, SIZE), Image.BILINEAR)
        else:
            rng = random.Random(self.seed * 10_000_019 + i)
            im = augment(im, rng)
            if self.twice and rng.random() < 0.5:
                im = augment(im, rng)
        x = (np.asarray(im, dtype=np.float32) / 255 - self.mean) / self.std
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), self.labels[j]


# ================================================================ EVALUATION
@torch.inference_mode()
def predict(model, df, norm):
    model.eval()
    probs = []
    for x, _ in DataLoader(Images(df, norm), batch_size=128, num_workers=WORKERS, pin_memory=CUDA):
        probs.append(forward(model, x).softmax(1)[:, 1].cpu())
    return df.assign(prob=torch.cat(probs).numpy())


def summarize(pred):
    v = pred.groupby(["method", "video"], as_index=False).agg(label=("label", "first"), prob=("prob", "mean"))
    row = {"ffpp_video_auc": roc_auc_score(v["label"], v["prob"])}
    for m in sorted(v.loc[v["label"] == 1, "method"].unique()):
        d = v[(v["label"] == 0) | (v["method"] == m)]
        row[m] = roc_auc_score(d["label"], d["prob"])
    return row


# ================================================================
# ONE RUN
# ================================================================
def already_trained(tag, folder, check_hf=True):
    """Where the finished model is (this computer or Hugging Face), or None. The _ffpp_val.csv is written last."""
    done = f"{tag}_ffpp_val.csv"
    if (folder / done).exists():
        return folder
    if check_hf:
        from huggingface_hub import HfApi
        try:
            if HfApi().file_exists(REPO, f"finetune_full/{done}"):
                return f"Hugging Face ({REPO})"
        except Exception as e:          # no internet or no access: treat it as not trained
            print(f"Could not check Hugging Face: {type(e).__name__}")
    return None


def train_run(run, seed=0, test=False, retrain=False):
    from transformers import AutoImageProcessor, AutoModelForImageClassification, get_cosine_schedule_with_warmup

    OUT = ROOT / "results" / ("finetune_test" if test else "finetune_full")     # test and full runs get separate folders
    WARMUP, EVAL_EVERY = (2, 10) if test else (200, 250)
    found = already_trained(f"{run}_seed{seed}", OUT, check_hf=not (test or retrain))
    if found:
        print(f"{run} seed {seed} is already trained, skipping. Found in: {found}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    has_kaggle = (KAGGLE / "manifest.csv").exists()
    print("Kaggle crops found:", has_kaggle)
    MODEL, sources, STEPS = RUNS[run]
    STEPS = 20 if test else STEPS
    print(f"\n===== {run}: {MODEL}, {' + '.join(sources)}, {STEPS} steps")
    assert has_kaggle or "kaggle" not in sources, f"Run {run} needs the Kaggle crops: check the KAGGLE path"
    train = pd.concat([{"ffpp": load_ffpp, "kaggle": load_kaggle}[s]("train") for s in sources], ignore_index=True)
    val, val_full = load_ffpp("val", VAL_FRAMES), load_ffpp("val", VAL_FRAMES if test else None)
    kaggle_val = load_kaggle("val", 200 if test else 2000) if has_kaggle else None
    print(train.groupby(["source", "label"]).size().to_string())

    tag, start = f"{run}_seed{seed}", time.time()
    best_dir, ckpt_file = OUT / f"{tag}_best", OUT / f"{tag}_resume.pt"
    processor = AutoImageProcessor.from_pretrained(MODEL)
    if getattr(processor, "crop_pct", None):
        processor.crop_pct = 1.0    # no centre crop, same as in training
    if "efficientnet" in MODEL:     # the saved processor must prepare images the way training does
        processor.size, processor.do_center_crop = {"height": SIZE, "width": SIZE}, False
        processor.include_top = False       # otherwise it normalises twice
    norm = np.array(processor.image_mean, np.float32), np.array(processor.image_std, np.float32)
    torch.manual_seed(seed)
    model = AutoModelForImageClassification.from_pretrained(
        MODEL, num_labels=2, id2label={0: "real", 1: "fake"}, label2id={"real": 0, "fake": 1},
        ignore_mismatched_sizes=True).float().to(DEVICE)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.momentum = 0.1        # EfficientNet ships with 0.99 here, which keeps only the last batch's statistics
    if run in NORM_ONLY:
        for name, p in model.named_parameters():
            p.requires_grad = "norm" in name or name.startswith("classifier")
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Training {sum(p.numel() for p in trainable):,} of {sum(p.numel() for p in model.parameters()):,} weights")
    opt = torch.optim.AdamW(trainable, lr=NORM_ONLY.get(run, LR), weight_decay=WEIGHT_DECAY)
    sched = get_cosine_schedule_with_warmup(opt, WARMUP, STEPS)
    scaler = torch.amp.GradScaler("cuda", enabled=CUDA)
    rows, losses, best, best_step, done, minutes_before = [], [], -1, 0, 0, 0

    if ckpt_file.exists():          # continue an interrupted run
        c = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"])
        rows, best, best_step, done, minutes_before = c["rows"], c["best"], c["best_step"], c["step"], c["minutes"]
        print(f"Resuming {tag} from step {done}")

    order = np.random.default_rng(seed).choice(len(train), STEPS * BATCH_SIZE, p=sampling_weights(train))
    loader = DataLoader(Images(train, norm, order, seed, start=done * BATCH_SIZE, twice=run in DEGRADE_TWICE), batch_size=BATCH_SIZE,
                        num_workers=WORKERS, pin_memory=CUDA)


    def log(step, phase, loss, df):
        pred = predict(model, df, norm)
        row = {"run": run, "seed": seed, "phase": phase, "step": step, "train_loss": loss, **summarize(pred)}
        if kaggle_val is not None:
            k = predict(model, kaggle_val, norm)
            row["kaggle_auc"] = roc_auc_score(k["label"], k["prob"])
        row["minutes"] = minutes_before + (time.time() - start) / 60
        rows.append(row)
        pd.DataFrame(rows).round(4).to_csv(OUT / f"{tag}.csv", index=False)
        print(f"\n{tag} {phase} step {step}: FF++ video AUC {row['ffpp_video_auc']:.3f}, "
              f"Kaggle AUC {row.get('kaggle_auc', float('nan')):.3f}, {row['minutes']:.1f} min", flush=True)
        return row, pred


    # ================================================================ TRAINING
    for step, (x, y) in enumerate(tqdm(loader, desc=tag, initial=done, total=STEPS, mininterval=30), done + 1):
        model.train()
        loss = torch.nn.functional.cross_entropy(forward(model, x), y.to(DEVICE))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad()
        losses.append(loss.item())

        if step % EVAL_EVERY == 0 or step == STEPS:
            row, _ = log(step, "train", float(np.mean(losses)), val)
            losses = []
            if row["ffpp_video_auc"] > best:
                best, best_step = row["ffpp_video_auc"], step
                model.save_pretrained(best_dir)
                processor.save_pretrained(best_dir)
            if step % (STEPS // 4) == 0:
                model.save_pretrained(OUT / f"{tag}_step{step}")
                processor.save_pretrained(OUT / f"{tag}_step{step}")
            tmp = ckpt_file.with_suffix(".tmp")         # write first, then rename: never a half-saved file
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "rows": rows, "best": best, "best_step": best_step,
                        "step": step, "minutes": row["minutes"]}, tmp)
            tmp.replace(ckpt_file)

    model = AutoModelForImageClassification.from_pretrained(best_dir).float().to(DEVICE)
    _, pred = log(best_step, "final", None, val_full)
    pred.to_csv(OUT / f"{tag}_ffpp_val.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", help="run names; none = every run, one after another")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--retrain", action="store_true", help="train even if the model is already on Hugging Face")
    args = parser.parse_args()
    unknown = [name for name in args.runs if name not in RUNS]
    if unknown:
        parser.error(f"unknown run {', '.join(unknown)}. Choose from: {', '.join(RUNS)}")
    for name in args.runs or RUNS:          # finished runs are skipped, interrupted ones continue
        train_run(name, args.seed, args.test, args.retrain)
