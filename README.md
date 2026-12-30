# Deepfake Detector

The model detects manipulated faces in images and short videos. Faces are detected by zeroshotting from pytorch-facenet pretrained model and cropped from the input and then scored by two fine-tuned CLIP models, and the scores are averaged. These scores are then passed to a final logistic regression head that decides the cutoff for fake and real.

The main focus was how well a detector works on **fake methods it has never seen**, so out of 6 methods in faceforensics, 2 were kept out of training and used only for evaluation.


## Data

| Dataset | Train | Validation | Test |
|---|---|---|---|
| FF++ C23 real videos | 720 | 140 | 140 |
| FF++ C23 fakes, for each of Deepfakes, Face2Face, FaceSwap, NeuralTextures | 720 | 140 | 140 |
| FaceShifter | – | 140 | 100 |
| DeepFakeDetection | – | – | 100 |
| Celeb-DF v2, real / fake | – | – | 178 / 340 |
| Kaggle images, real / fake | 23,551 / 23,551 | 5,396 / 5,396 | 1,846 / 1,846 |

- FF++ uses the official splits, so nobody appears in more than one split.
- Near-duplicate Kaggle images across splits are removed, and real and fake images are matched by face size so that size gives nothing away.
- FaceShifter validation videos were used to compare models, but never for training.

No videos, images or face crops are included here. Get them from the original sources and follow their terms: [FaceForensics++](https://github.com/ondyari/FaceForensics), [FF++ C23 on Kaggle](https://www.kaggle.com/datasets/xdxd003/ff-c23), [Deepfake and Real Images](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images), [Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics).


#### Extra test set: used celebdf-v2 test dataset to see generalisation 

## Results

Test sets, average of 3 training seeds. Everything was trained and chosen on training and validation data only.

| Test set | Seen in training? | AUC | Fakes caught | Reals wrongly flagged |
|---|---|---|---|---|
| FaceForensics++ (4 methods) | Yes | 0.955 | 85% | 6% |
| Deepfake and Real Images (Kaggle dataset) | Yes | 0.985 | 98% | 11% |
| FaceShifter | **No** | 0.814 | 40% | 6% |
| DeepFakeDetection* | **No** | 0.879 | 67% | 6% |
| Celeb-DF v2† | **No** | 0.920 | 89% | 23% |

All test sets are scored per video, except Kaggle, which is scored per image.

\* These fakes show paid actors, but the dataset has no real videos of them, so they are compared with the FF++ real videos. Differences in filming style may affect this result. 

† The official test list (178 real and 340 fake videos). It was tested last, with all models, scaling and cutoffs already fixed, and nothing was changed afterwards. The detector finds most of these fakes, but wrongly flags almost a quarter of the real videos. This was similar for celebrity videos (24%) and YouTube videos (23%). The run is in [notebooks/celebdf_test.ipynb](notebooks/celebdf_test.ipynb).

**About the cutoffs:** two models are combined and the cutoffs are trained ones (logistic regression on validation data), which was tested on final test sets. 

`predict.py` uses seed 0, which catches 86%, 98%, 47%, 74% and 89% of the fakes and wrongly flags 6%, 11%, 6%, 6% and 24% of the reals.

### Why two models?

| AUC on the test sets | FF++ | Kaggle | FaceShifter | DeepFakeDetection | Celeb-DF v2 |
|---|---|---|---|---|---|
| Fully fine-tuned CLIP | **0.983** | **0.989** | 0.549 | 0.811 | 0.878 |
| CLIP, only normalisation layers + classifier trained | 0.843 | 0.927 | **0.818** | 0.855 | 0.848 |
| **Average of both (final)** | 0.955 | 0.985 | 0.814 | **0.879** | **0.920** |

Full fine-tuning learns the known methods very well but is close to guessing on FaceShifter. Training very few weights keeps more of CLIP's general knowledge and transfers better. The average keeps most of both strengths.

An earlier version, with a learning rate of 3e-4 for the partly trained model, was weaker on FaceShifter (AUC 0.754) but better on FF++ (0.975), DeepFakeDetection (0.916) and Celeb-DF v2 (0.936, with 12% of the reals flagged instead of 23%). The final version was chosen on validation data, before these results were known.

## How it works

1. **Frames:** 16 frames per video for evaluation, 10 for training.
2. **Faces:** MTCNN finds the largest face, which is cropped with a 30% margin and resized to 224×224.
3. **Scoring:** both models score each face, and the log-odds are averaged over the video.
4. **Combining:** each score is standardised with its FF++ validation mean and spread, then the two are averaged with equal weight.
5. **Decision:** a small layer trained on validation scores turns the result into a fake probability. 50% or more is called fake.

## Training

| Setting | Partly trained model (`T1fix`) | Fully trained model (`J`) |
|---|---|---|
| Base model | `openai/clip-vit-base-patch16` | same |
| Weights trained | 41,474 of 85.8M | all 85.8M |
| Learning rate | 1e-4 | 3e-5 |

Both use 4,000 steps, batch size 32, AdamW (weight decay 0.05), 200 warm-up steps with cosine decay, and cross-entropy loss. Training images are randomly cropped, flipped, downscaled, blurred and JPEG-compressed. The checkpoint with the best FF++ validation AUC is kept.

Sampling is balanced: equal chance of each dataset, then real or fake, then each fake method, then each video.

## What was tried

Validation results used to choose the final detector. FaceShifter was never trained on.

| Run | What changed | FF++ AUC | Kaggle AUC | FaceShifter AUC |
|---|---|---|---|---|
| F | ConvNeXt-Tiny, all weights, FF++ only | 0.972 | 0.503 | 0.528 |
| H | CLIP, all weights, FF++ only | 0.986 | 0.522 | 0.645 |
| L2 | CLIP, normalisation layers only, FF++ only | 0.927 | 0.741 | 0.746 |
| J | CLIP, all weights, FF++ and Kaggle | 0.979 | 0.997 | 0.575 |
| L2K | CLIP, normalisation layers only, FF++ and Kaggle | 0.928 | 0.982 | 0.758 |
| T1fix | L2K with a lower learning rate | 0.848 | 0.972 | 0.809 |
| L2K + J | Average of two models | 0.970 | 0.997 | 0.728 |
| **T1fix + J** | **Average of two models (final)** | 0.949 | 0.997 | **0.784** |

F, H and L2 are one seed; the others are averages of 3 seeds.

After the final test, a learned combiner (logistic regression on the two scores) was also compared with the equal average on validation data. It put about 99% of the weight on J, and its FaceShifter AUC fell to 0.584, so the equal average was kept.

## Setup

```bash
git clone https://github.com/vani361/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
pip install -r requirements.txt
```

## Check an image or video

```bash
python -m src.predict photo.jpg video.mp4
```

This prints "Likely fake" or "Likely real" with a fake probability. The two trained models (about 700 MB) are downloaded from [Hugging Face](https://huggingface.co/vanipatel/deepfake-detector) the first time. To use your own copies, set `DEEPFAKE_MODELS` to a folder that contains `T1fix_seed0` and `J_seed0`.

**The probability is only calibrated for the kinds of fakes seen in training, and assumes equal numbers of real and fake files. A new kind of fake can get a very low probability.**

## Prepare the FF++ data

```bash
python -m src.video_processing.build_manifest
python -m src.video_processing.extract_and_crop
```

## Prepare the Kaggle images

```bash
python -m src.image_processing.images_extract_and_crop
```

## Train and evaluate

```bash
python -m src.training.train T1fix J --seed 0      # repeat with --seed 1 and --seed 2
python -m src.training.final_test                  # validation only: trains the scaling and cutoffs
python -m src.training.final_test OPEN             # test sets
python -m src.training.final_test_dfd              # DeepFakeDetection
python -m src.training.final_test_celebdf          # Celeb-DF v2 (made for Kaggle, see notebooks/celebdf_test.ipynb)
python -m src.training.fit_layer                   # trains the last layer, writes src/detector_config.json
```

One model takes about 25-30 minutes on a Kaggle GPU and 2.5 hours on a Mac. `final_test` compares 12 models (T1fix, J and L2K with seeds 0-2, and L2, H and F with seed 0) and looks for them in `results/finetune_full`, then in the [Hugging Face repo with all runs](https://huggingface.co/vanipatel/deepfake-runs).

Models that are already in that repo are not trained again. Add `--retrain` to train them yourself.

## Result files

The [results](results) folder is sorted by dataset, then by model:

```
results/
  settings.json                  fixed scaling and cutoffs, used by the test scripts
  ffpp/                          also kaggle/, faceshifter/, deepfakedetection/, celebdf/
    test_averages.csv            all models next to each other (start here)
    test_differences.csv         AUC of the final detector (seed 0) minus each other model
    T1fix+J/test.csv             one model, one row per training seed
    ...
  training_logs/                 loss and AUC during training, by model
```

Files starting with `val` are the same tables for the validation data. `T1fix+J` is the final detector.


## Limitations

- **New fake methods are often missed.** Only 40% of FaceShifter fakes are caught, ranging from 36% to 47% between seeds.
- **False alarms rise on new images.** On Kaggle, 11% of real test images are flagged, compared with 2% in validation. On Celeb-DF v2, 23% of real videos are flagged.
- **NeuralTextures is the hardest known method** (AUC 0.87; the other three are 0.96 or higher).
- Not tested on heavily compressed social media videos, or on fully AI-generated images as a separate category.
