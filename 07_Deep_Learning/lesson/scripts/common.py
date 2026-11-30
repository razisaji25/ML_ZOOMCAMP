"""Fungsi bersama untuk semua skrip lesson (Keras 3, TensorFlow 2.21, CPU)."""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # kurangi log TensorFlow

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                                # simpan gambar ke file, tanpa jendela
import matplotlib.pyplot as plt
import numpy as np
import keras
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "clothing-dataset-small"
CACHE = ROOT / "cache"
OUT = ROOT / "outputs"
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

CLASSES = ["dress", "hat", "longsleeve", "outwear", "pants",
           "shirt", "shoes", "shorts", "skirt", "t-shirt"]
SEED = 42


def seed_all(seed: int = SEED) -> None:
    keras.utils.set_random_seed(seed)


def make_ds(split: str, size: int, preprocess, shuffle: bool, batch_size: int = 32,
            augment=None):
    """Pengganti ImageDataGenerator.flow_from_directory (sudah dihapus di Keras 3)."""
    ds = keras.utils.image_dataset_from_directory(
        DATA / split,
        label_mode="categorical",
        class_names=CLASSES,
        image_size=(size, size),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=SEED,
        verbose=0,
    )
    if augment is not None:
        ds = ds.map(lambda x, y: (augment(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(lambda x, y: (preprocess(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def xception_base(size: int):
    """Xception tanpa 'top' + average pooling: gambar -> vektor 2048 angka."""
    return keras.applications.Xception(
        weights="imagenet", include_top=False, pooling="avg",
        input_shape=(size, size, 3))


def xception_preprocess(x):
    return keras.applications.xception.preprocess_input(x)


def extract_features(split: str, size: int, batch_size: int = 32):
    """Hitung vektor 2048-d sekali saja lalu simpan di cache/ (lihat lesson 5).
    batch_size tidak mengubah hasil, hanya memori: pakai kecil (8) untuk 299px."""
    f = CACHE / f"xception_{size}_{split}.npz"
    if f.exists():
        d = np.load(f)
        return d["X"], d["y"]
    base = xception_base(size)
    ds = make_ds(split, size, xception_preprocess, shuffle=False, batch_size=batch_size)
    xs, ys = [], []
    t0 = time.time()
    for i, (xb, yb) in enumerate(ds):
        xs.append(base(xb, training=False).numpy())
        ys.append(yb.numpy().argmax(1))
        if i % 20 == 0:
            print(f"  [{split} {size}px] batch {i}  ({time.time() - t0:.0f} dtk)", flush=True)
    X, y = np.concatenate(xs), np.concatenate(ys)
    np.savez_compressed(f, X=X, y=y)
    print(f"  {split} {size}px: {X.shape} selesai dalam {time.time() - t0:.0f} dtk", flush=True)
    return X, y


def onehot(y):
    return keras.utils.to_categorical(y, num_classes=len(CLASSES))


def make_head(learning_rate=0.001, size_inner=None, droprate=0.0, in_dim=2048):
    """Bagian 'dense' di atas vektor 2048. Sama persis dengan top di materi."""
    inputs = keras.Input(shape=(in_dim,))
    x = inputs
    if size_inner:
        x = keras.layers.Dense(size_inner, activation="relu")(x)
        if droprate:
            x = keras.layers.Dropout(droprate)(x)
    outputs = keras.layers.Dense(len(CLASSES))(x)          # logits, tanpa softmax
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def plot_curves(curves: dict, key: str, title: str, fname: str, ylim=None):
    plt.figure(figsize=(7, 4))
    for label, h in curves.items():
        plt.plot(h[key], label=str(label))
    plt.xlabel("epoch")
    plt.ylabel(key)
    plt.title(title)
    if ylim:
        plt.ylim(*ylim)
    plt.legend()
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=110)
    plt.close()
    print("gambar disimpan:", OUT / fname)


def make_full_model(size: int, learning_rate=0.001, size_inner=None, droprate=0.0):
    """Model utuh gambar -> Xception beku -> head (seperti make_model di materi)."""
    base = xception_base(size)
    base.trainable = False
    head = make_head(learning_rate, size_inner, droprate)
    inputs = keras.Input(shape=(size, size, 3))
    vectors = base(inputs, training=False)
    outputs = head(vectors)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.CategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model, head


def gap(h):
    """Selisih train_accuracy - val_accuracy di epoch terakhir (ukuran overfit)."""
    return h["accuracy"][-1] - h["val_accuracy"][-1]
