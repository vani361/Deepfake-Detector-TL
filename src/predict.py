"""Check new images or videos for deepfakes.
Run from the repo folder:  python -m src.predict photo.jpg video.mp4

In an app:  detector = Detector()  once, then  detector.predict(path)  for each file.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.image_processing.images_extract_and_crop import crop_new_image
from src.training.fit_layer import CONFIG, evaluate
from src.video_processing.extract_and_crop import crop_new_video, too_small

# ================================================================ SETTINGS
# Seed 0 of the final detector. All numbers were fixed on validation data .
REPO = "vanipatel/deepfake-detector"        # public: only the two final models

# Written by fit_layer.py
# models: mean and std of each model's scores; layer: weight and cutoff for videos and images.
# fake probability = sigmoid(weight * (score - cutoff)), so 50% or more means "Fake"
MODELS = json.loads(CONFIG.read_text())["models"]
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MIN_FACES = 3                               # a video with fewer usable frames gets no answer
SIZE = 224


def trim_black(im):
    """Cut off fully black strips at the edges and keep a centred square (same as in training)."""
    dark = np.asarray(im).max(axis=2) <= 2
    rows, cols = dark.all(axis=1), dark.all(axis=0)
    if rows.all() or not (rows[0] or rows[-1] or cols[0] or cols[-1]):
        return im
    t, b, l, r = (int(v.argmin()) for v in (rows, rows[::-1], cols, cols[::-1]))
    w, h = im.size
    side = min(w - l - r, h - t - b)
    x, y = l + (w - l - r - side) // 2, t + (h - t - b - side) // 2
    return im.crop((x, y, x + side, y + side))


def file_size(path, kind):
    """Height and width of an image or video in pixels."""
    if kind == "image":
        return cv2.imread(str(path)).shape[:2]
    cap = cv2.VideoCapture(str(path))
    size = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    return size


def model_root():
    local = os.environ.get("DEEPFAKE_MODELS")
    if local:
        return Path(local)
    return Path(snapshot_download(REPO, allow_patterns=[f"{m}/*" for m in MODELS]))


class Detector:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.faces = MTCNN(keep_all=True, device="cpu")
        root = model_root()
        self.models = {name: AutoModelForImageClassification.from_pretrained(root / name).float().to(self.device).eval()
                       for name in MODELS}
        p = AutoImageProcessor.from_pretrained(root / next(iter(MODELS)))       # both models use CLIP's values
        self.mean, self.std = np.array(p.image_mean, np.float32), np.array(p.image_std, np.float32)

    def _prepare(self, crop):
        im = trim_black(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).resize((SIZE, SIZE), Image.BILINEAR)
        return ((np.asarray(im, dtype=np.float32) / 255 - self.mean) / self.std).transpose(2, 0, 1)

    @torch.inference_mode()
    def score(self, crops):
        """Combined score of the face crops (BGR) of one image or video. Higher = more signs of manipulation."""
        x = torch.from_numpy(np.stack([self._prepare(c) for c in crops])).to(self.device)
        parts = []
        for name, scale in MODELS.items():
            p = self.models[name](pixel_values=x).logits.float().softmax(1)[:, 1].cpu().double().clamp(1e-6, 1 - 1e-6)
            parts.append((torch.log(p / (1 - p)).mean().item() - scale["mean"]) / scale["std"])
        return float(np.mean(parts))

    def predict(self, path):
        """label is "Real" or "Fake". label and fake_probability are None if there were not enough faces."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        kind = "image" if path.suffix.lower() in IMAGES else "video" if path.suffix.lower() in VIDEOS else None
        if kind is None:
            raise ValueError(f"Unsupported file type: {path.name}")
        if kind == "image":
            crop = crop_new_image(path, self.faces)
            crops = [] if crop is None else [crop]
        else:
            crops = crop_new_video(path, self.faces)

        result = {"file": path.name, "kind": kind, "faces": len(crops), "label": None, "fake_probability": None}
        if len(crops) < (1 if kind == "image" else MIN_FACES):
            h, w = file_size(path, kind)
            if min(h, w) > 0 and too_small(h, w):
                return {**result, "message": f"{kind.capitalize()} too small"}
            return {**result, "message": "No answer: not enough faces found"}
        #convert score to probability
        probability = evaluate(self.score(crops), kind)
        label = "Fake" if probability >= 0.5 else "Real"
        return {**result, "label": label, "fake_probability": probability,
                "message": "Likely fake" if label == "Fake" else "Likely real (new kinds of fakes can be missed)"}


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m src.predict FILE [FILE ...]")
    detector = Detector()
    for path in sys.argv[1:]:
        try:
            r = detector.predict(path)
        except (OSError, ValueError) as e:
            print(f"{path}: {e}")
            continue
        chance = "" if r["label"] is None else f"  | fake probability {r['fake_probability']:.0%}"
        print(f"{r['file']}: {r['message']}  | faces used: {r['faces']}{chance}")


if __name__ == "__main__":
    main()
