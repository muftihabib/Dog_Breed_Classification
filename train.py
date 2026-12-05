"""Dog breed classification (120 breeds, Kaggle "Dog Breed Identification").

Two modes:
  head      Extract frozen EfficientNetV2-B0 features once, train a small classifier on top.
            Fast, works on CPU. Good baseline.
  finetune  End-to-end: augmentation + frozen-backbone warmup, then unfreeze the top of the
            backbone and fine-tune at a low learning rate. Use a GPU (e.g. Colab).

Usage:
  python train.py --data "G:/My Drive/Colab Notebooks/Dog_vision" --mode head
  python train.py --data /content/drive/MyDrive/Colab\\ Notebooks/Dog_vision --mode finetune
"""
import argparse
import hashlib
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

IMG_SIZE = 224
SEED = 42


def load_labels(data_dir):
    """Read labels.csv and keep only rows whose image file really exists."""
    df = pd.read_csv(os.path.join(data_dir, "labels.csv"))
    df["path"] = df["id"].map(lambda i: os.path.join(data_dir, "train", f"{i}.jpg"))
    exists = df["path"].map(os.path.exists)
    if not exists.all():
        print(f"WARNING: {(~exists).sum()} labelled images are missing on disk and are skipped.")
    df = df[exists].reset_index(drop=True)
    breeds = sorted(df["breed"].unique())
    df["label"] = df["breed"].map({b: i for i, b in enumerate(breeds)})
    return df, breeds


def drop_duplicates(df, cache_path):
    """Remove byte-identical images. If copies carry different labels, drop all of them (label noise).
    Exact duplicates in different splits would leak train images into val/test and inflate accuracy."""
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    for p in df["path"]:
        if p not in cache:
            cache[p] = hashlib.md5(open(p, "rb").read()).hexdigest()
    json.dump(cache, open(cache_path, "w"))
    df = df.assign(md5=df["path"].map(cache))
    n_labels = df.groupby("md5")["label"].transform("nunique")
    conflicting = n_labels > 1
    df = df[~conflicting]
    dup = df.duplicated("md5", keep="first")
    print(f"Removed {conflicting.sum()} images with conflicting duplicate labels and {dup.sum()} exact duplicates.")
    return df[~dup].reset_index(drop=True)


def split(df):
    """Stratified 80/10/10 split (every breed appears in every split)."""
    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    # EfficientNetV2 has its own preprocessing built in, so keep raw 0-255 pixels.
    return tf.image.resize(img, [IMG_SIZE, IMG_SIZE])


def make_ds(paths, labels=None, batch=32, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices(paths if labels is None else (paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED)
    if labels is None:
        ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda p, y: (load_image(p), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def backbone():
    return tf.keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling="avg"
    )


def head_layers(n_classes):
    return [
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ]


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(5, name="top5")],
    )


def callbacks(patience=4):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=patience,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]


def extract_features(base, paths, batch):
    return base.predict(make_ds(paths, batch=batch), verbose=1)


def train_head(args, tr, va, te, n):
    base = backbone()
    feats = {}
    for name, d in (("train", tr), ("val", va), ("test", te)):
        cache = os.path.join(args.out, f"feats_{name}.npy")
        if os.path.exists(cache) and not args.refresh:
            feats[name] = np.load(cache)
        else:
            feats[name] = extract_features(base, d["path"].values, args.batch)
            np.save(cache, feats[name])
    model = tf.keras.Sequential([tf.keras.Input(shape=(feats["train"].shape[1],))] + head_layers(n))
    compile_model(model, 1e-3)
    model.fit(feats["train"], tr["label"].values, validation_data=(feats["val"], va["label"].values),
              epochs=args.epochs, batch_size=64, callbacks=callbacks(), verbose=2)
    probs = model.predict(feats["test"], verbose=0)
    # Full model (backbone + head) so it can be used directly on images.
    full = tf.keras.Sequential([tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)), base] + [
        tf.keras.layers.Dropout(0.3), model.layers[-1]])
    return full, probs


def train_finetune(args, tr, va, te, n):
    base = backbone()
    base.trainable = False
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.15),
    ])
    model = tf.keras.Sequential([tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)), aug, base] + head_layers(n))
    train_ds = make_ds(tr["path"].values, tr["label"].values, args.batch, shuffle=True)
    val_ds = make_ds(va["path"].values, va["label"].values, args.batch)

    compile_model(model, 1e-3)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks(), verbose=2)

    # Phase 2: unfreeze top of the backbone (keep BatchNorm frozen), low learning rate.
    base.trainable = True
    for layer in base.layers[:-args.unfreeze]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, 1e-5)
    model.fit(train_ds, validation_data=val_ds, epochs=args.finetune_epochs, callbacks=callbacks(), verbose=2)
    probs = model.predict(make_ds(te["path"].values, batch=args.batch), verbose=0)
    return model, probs


def evaluate(probs, te, breeds, out):
    y = te["label"].values
    top1 = float((probs.argmax(1) == y).mean())
    top5 = float(np.mean([y[i] in np.argsort(probs[i])[-5:] for i in range(len(y))]))
    report = classification_report(y, probs.argmax(1), labels=range(len(breeds)),
                                   target_names=breeds, output_dict=True, zero_division=0)
    per_class = {b: report[b]["f1-score"] for b in breeds}
    worst = sorted(per_class.items(), key=lambda kv: kv[1])[:10]
    cm = confusion_matrix(y, probs.argmax(1), labels=range(len(breeds)))
    np.save(os.path.join(out, "confusion_matrix.npy"), cm)
    res = {"n_test": int(len(y)), "top1": round(top1, 4), "top5": round(top5, 4),
           "macro_f1": round(report["macro avg"]["f1-score"], 4),
           "worst_10_breeds_f1": [(b, round(f, 3)) for b, f in worst]}
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))
    return res


def write_submission(model, data_dir, breeds, out, batch):
    test_dir = os.path.join(data_dir, "test")
    if not os.path.isdir(test_dir):
        return
    files = sorted(f for f in os.listdir(test_dir) if f.lower().endswith(".jpg"))
    paths = [os.path.join(test_dir, f) for f in files]
    probs = model.predict(make_ds(paths, batch=batch), verbose=1)
    sub = pd.DataFrame(probs, columns=breeds)
    sub.insert(0, "id", [os.path.splitext(f)[0] for f in files])
    sub.to_csv(os.path.join(out, "submission.csv"), index=False)
    print(f"Wrote submission.csv with {len(sub)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with train/, test/, labels.csv")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--mode", choices=["head", "finetune"], default="head")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--finetune-epochs", type=int, default=10)
    ap.add_argument("--unfreeze", type=int, default=60, help="number of top backbone layers to unfreeze")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="use only N images (smoke test)")
    ap.add_argument("--refresh", action="store_true", help="recompute cached features")
    ap.add_argument("--no-submission", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    df, breeds = load_labels(args.data)
    if args.limit:
        df = df.groupby("label", group_keys=False).head(max(2, args.limit // len(breeds)))
        df = df.reset_index(drop=True)
    df = drop_duplicates(df, os.path.join(args.out, "md5_cache.json"))
    print(f"{len(df)} images, {len(breeds)} breeds")
    tr, va, te = split(df)
    print(f"train {len(tr)} / val {len(va)} / test {len(te)}")

    fn = train_head if args.mode == "head" else train_finetune
    model, probs = fn(args, tr, va, te, len(breeds))
    evaluate(probs, te, breeds, args.out)
    model.save(os.path.join(args.out, "dog_breed_model.keras"))
    json.dump(breeds, open(os.path.join(args.out, "breeds.json"), "w"))
    if not args.no_submission:
        write_submission(model, args.data, breeds, args.out, args.batch)


if __name__ == "__main__":
    main()
