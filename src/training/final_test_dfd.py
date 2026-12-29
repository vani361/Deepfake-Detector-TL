"""
Extra final test: DeepFakeDetection (100 fakes held out from training and validation).
Uses the scaling and cutoffs already fixed in results/final/settings.json; nothing is chosen here.
Run after final_test OPEN:  python -m src.training.final_test_dfd
(add the word check to only count the images)

The dataset has no real videos of these actors, so the reals are the FF++ test reals.
'fakes_caught' is the main number. The AUC also reflects studio-versus-YouTube differences.
"""
import json, sys

import pandas as pd

from src.training import final_test as ft

NAME = "deepfakedetection"


def load_dfd():
    """The 100 fakes, plus the 140 real FF++ test videos to compare them with."""
    folder = ft.FFPP / "eval_only/fake/DeepFakeDetection"
    rows = [(str(p), 1, "DeepFakeDetection", v.name) for v in sorted(folder.iterdir()) if v.is_dir()
            for p in sorted(v.glob("f*/*.png"))]
    fake = pd.DataFrame(rows, columns=["path", *ft.KEYS])
    real = ft.load_ffpp("test").query("label == 0")
    assert fake["video"].nunique() == 100 and real["video"].nunique() == 140 #stops if any video missing
    return pd.concat([real[["path", *ft.KEYS]], fake], ignore_index=True)


def main():
    d = load_dfd()
    print(d.groupby(["label", "method"]).agg(videos=("video", "nunique"), images=("path", "size")).to_string(), flush=True)
    if sys.argv[1:] == ["check"]:
        return
    settings = json.loads(ft.SETTINGS.read_text()) #read frozen settings
    if ft.show_saved(settings["detectors"], "dfd"): #already tested: show the tables and stop
        return
    ft.load_images = lambda name, split: d #final_test now scores these images
    ft.report(settings["detectors"], settings, "test", names=[NAME], title="dfd") #uses test script's report function


if __name__ == "__main__":
    main()
