# 🐶 Dog Breed Classification (120 breeds)

Image classifier for 120 dog breeds (Kaggle *Dog Breed Identification* data), built with transfer learning on **EfficientNetV2-B0** (ImageNet weights) in TensorFlow/Keras.

## Results
Measured on a **held-out, stratified test split** (964 images never used for training or validation; exact-duplicate images removed first):

| Metric | Value |
|---|---|
| Top-1 accuracy | **87.1%** |
| Top-5 accuracy | **98.6%** |
| Macro F1 | 0.867 |

These numbers are from `--mode head` (frozen EfficientNetV2-B0 features + a small classifier, trained on CPU).
Weakest breeds (F1): eskimo_dog 0.36, siberian_husky 0.47, lhasa 0.53, american_staffordshire_terrier 0.55, miniature_poodle 0.59 — visually similar breeds get confused.
`--mode finetune` (augmentation + fine-tuning the top backbone layers, GPU) is implemented and smoke-tested, but its full-run accuracy has not been measured yet.

## Data
The dataset is included in `data/` (`data/train/`, `data/test/`, `data/labels.csv`; ~290 MB). Run with `--data data`.
Source: Kaggle *Dog Breed Identification* competition data (derived from Stanford Dogs) - check Kaggle's terms before reusing it elsewhere.
- 120 breeds, 57–119 images each. `labels.csv` lists 10,222 images; the copy used here had 9,653 of them on disk (missing ones are skipped automatically).
- Data cleaning: 9 byte-identical duplicate images and 12 images whose duplicates carry *conflicting* labels are removed (`drop_duplicates` in `train.py`), so no image leaks across splits. Run `python check_data.py data` for a full integrity report.
- Split: stratified 80 / 10 / 10 (train / val / test), `random_state=42`.
- The Kaggle `test/` folder has no labels, so it is only used to write `submission.csv`.

## Project structure
| File | Purpose |
|---|---|
| `train.py` | Data loading, split, training (`head` / `finetune`), evaluation, submission |
| `Dog_Breed_Classification.ipynb` | Clean Colab walkthrough: EDA → training → confusion matrix → predict your own image |
| `check_data.py` | Dataset integrity report (missing/corrupt/duplicate images, label conflicts) |
| `requirements.txt` | Pinned dependencies |

## Usage
```bash
pip install -r requirements.txt
# CPU-friendly baseline
python train.py --data data --mode head
# GPU (e.g. Colab): augmentation + fine-tuning
python train.py --data data --mode finetune --epochs 15 --finetune-epochs 15
```
Outputs go to `outputs/`: `results.json`, `confusion_matrix.npy`, `dog_breed_model.keras`, `breeds.json`, `submission.csv`.

## Notes
- Built as the final project for the Deep Learning School.
- Earlier versions of this README claimed 1000 breeds, ResNet-50 and 90%/98% accuracy; that did not match the code and has been corrected.
