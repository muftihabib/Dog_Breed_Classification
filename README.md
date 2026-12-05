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

## Live demo
**https://muftihabib.github.io/Dog_Breed_Classification/**

Upload a dog photo and get the top-5 breeds. It is a static site on GitHub Pages: the model (converted to ONNX) runs in your browser with onnxruntime-web, so photos never leave your device and no server is needed. The first visit downloads the 23 MB model.

## Project structure
```
Dog_Breed_Classification/
├── .github/workflows/ci.yml   # lint, data check, tests
├── data/                      # labels.csv, train/, test/
├── src/
│   ├── data/check_data.py     # dataset integrity report
│   └── models/train.py        # split, train (head / finetune), evaluate, submission
├── models/                    # trained model: dog_breed_model.keras, breeds.json
├── docs/                      # GitHub Pages site: index.html + model/ (ONNX)
├── scripts/export_onnx.py     # .keras -> docs/model/dog_breed.onnx
├── notebooks/                 # Colab walkthrough
├── tests/test_data.py
├── outputs/                   # training outputs (gitignored)
├── requirements.txt           # training deps
└── Makefile
```

## Usage
```bash
pip install -r requirements.txt
make check                      # dataset report
make train                      # CPU baseline (python src/models/train.py --data data --mode head)
# GPU (e.g. Colab): python src/models/train.py --data data --mode finetune --epochs 15 --finetune-epochs 15
make site                       # preview the web app locally
```
After retraining: copy `outputs/dog_breed_model.keras` and `breeds.json` into `models/`, then `pip install tf2onnx onnx` and `make onnx` to rebuild the browser model.

## Notes
- Built as the final project for the Deep Learning School.
- Earlier versions of this README claimed 1000 breeds, ResNet-50 and 90%/98% accuracy; that did not match the code and has been corrected.
