"""
Trains the last layer of the detector (seed 0):
combined score -> probability of fake.
Validation data only.

python -m src.training.fit_layer        writes src/detector_config.json, which predict.py reads

probability = sigmoid(weight * (score - cutoff)).
The weight and the cutoff are both trained with logistic regression (Platt scaling). 50% or more means "Fake".
final_test.py trains the cutoffs of all compared detectors with the same fit().
Real and fake count equally, so the probability assumes that half of all files are fake.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

NAME = "T1fix+J_seed0"
CONFIG = Path(__file__).parents[1] / "detector_config.json"       # the trained numbers are saved here


def fit(s, y):
    """Logistic regression on the combined score.
     balanced: real and fake count equally. C=1e9: no pull towards zero."""
    model = LogisticRegression(C=1e9, class_weight="balanced", tol=1e-10).fit(s.reshape(-1, 1), y)
    weight, constant = model.coef_[0, 0], model.intercept_[0]
    assert weight > 0, "a higher score should mean more likely fake"
    return float(weight), float(-constant / weight)         # weight * score + constant = weight * (score - cutoff)


def evaluate(score, kind):
    """Use the trained layer: combined score -> probability of fake. kind is "video" or "image"."""
    layer = json.loads(CONFIG.read_text())["layer"][kind]
    return float(1 / (1 + np.exp(-layer["weight"] * (score - layer["cutoff"]))))


if __name__ == "__main__":
    from src.training import final_test as ft       # only needed for training, so predict.py does not load it

    settings = json.loads(ft.SETTINGS.read_text())
    layer = {}
    for kind, data in (("video", "ffpp"), ("image", "kaggle")):
        #1. training on val data
        d = ft.detector_scores(settings["detectors"][NAME], data, "val", settings["scale"])
        s, y = d["score"].to_numpy(), d["label"].to_numpy()
        weight, cutoff = fit(s, y) #log regression for score and label
        layer[kind] = {"weight": weight, "cutoff": cutoff} #save
        print(f"{kind}: weight {weight:.4f}, cutoff {cutoff:.4f}")
        print(f"fakes caught {(s[y == 1] >= cutoff).mean():.1%}, real flagged {(s[y == 0] >= cutoff).mean():.1%}")

        # 2. does the percentage mean what it says?
        # each video/image is scored by a layer that never saw that person/image

        #group files by person (for videos)
        names = d["video"].str.split("_").str[0] if kind == "video" else d["video"]
        person = np.unique(names, return_inverse=True)[1]
        #put each person in one of the 5 groups (all their videos in that)
        fold, p = np.random.default_rng(0).integers(0, 5, person.max() + 1)[person], np.zeros(len(s))
        #train on 4, predict on 5 ->cross val
        for k in range(5):
            w, c = fit(s[fold != k], y[fold != k])
            p[fold == k] = 1 / (1 + np.exp(-w * (s[fold == k] - c)))
        #Make real and fake count equally (balance counts)
        share = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum())
        for lo, hi in ((0, .2), (.2, .5), (.5, .8), (.8, 1.01)): #check for overconfidence
            q = (p >= lo) & (p < hi)
            if q.any():
                print(f" says {lo:.0%}-{min(hi, 1):.0%}: {q.sum()} files, average said {np.average(p[q], weights=share[q]):.0%}, really fake {np.average(y[q], weights=share[q]):.0%}")

        #for new fake method
        if kind == "video":
            new = ft.detector_scores(settings["detectors"][NAME], "faceshifter", "val", settings["scale"]).query("label == 1")["score"]
            q = 1 / (1 + np.exp(-weight * (new - cutoff)))
            print(f"FaceShifter fakes (never trained on): says under 20% for {(q < .2).mean():.0%} of them, 50% or more for {(q >= .5).mean():.0%}")

    #3. save these
    models = {}
    for m in settings["detectors"][NAME]:
        mean, std = settings["scale"][m]
        models[f"{ft.FILES.get(m, m)}_best"] = {"mean": mean, "std": std} #each model's mean and std
    CONFIG.write_text(json.dumps({"detector": NAME, "models": models, "layer": layer}, indent=2) + "\n")
