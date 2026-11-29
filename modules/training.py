from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from modules.dataset import CLASS_CODES, sample_image
from modules.preprocessing import preprocess_image

MODEL_PATH = Path(__file__).resolve().parent.parent / "dermacnn_model.keras"
MIN_PER_CLASS = 10


def train_model(df, method, epochs, batch_size, img_size, limit_per_class=0, progress=None):
    """Latih CNN sederhana. Return dict hasil (dipakai halaman Evaluation).

    progress: fungsi opsional progress(stage, current, total) untuk UI.
    """
    import tensorflow as tf  # di-import saat dibutuhkan saja

    labels = list(CLASS_CODES)
    work = df.copy()
    if limit_per_class and limit_per_class > 0:
        work = pd.concat(
            [g.sample(min(len(g), int(limit_per_class)), random_state=42) for _, g in work.groupby("label")],
            ignore_index=True,
        )

    counts = work["label"].value_counts().to_dict()
    if any(counts.get(c, 0) < MIN_PER_CLASS for c in labels):
        raise ValueError(
            f"Data terlalu sedikit. Tiap kelas minimal {MIN_PER_CLASS} gambar, "
            f"saat ini: " + ", ".join(f"{c}={counts.get(c, 0)}" for c in labels)
        )

    x, y = [], []
    total = len(work)
    for n, (_, row) in enumerate(work.iterrows(), start=1):
        image = sample_image(row["path"])
        if image is None:
            continue
        image = preprocess_image(image, method)
        x.append(cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_AREA))
        y.append(labels.index(row["label"]))
        if progress and n % 20 == 0:
            progress("load", n, total)
    x = np.asarray(x, dtype=np.uint8)
    y = np.asarray(y, dtype=np.int64)

    x_train, x_tmp, y_train, y_tmp = train_test_split(x, y, test_size=0.30, random_state=42, stratify=y)
    x_val, x_test, y_val, y_test = train_test_split(x_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)

    weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=y_train)
    class_weight = {i: float(w) for i, w in enumerate(weights)}

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(img_size, img_size, 3)),
        tf.keras.layers.Rescaling(1.0 / 255),
        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(len(labels), activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    callbacks = []
    if progress:
        class _Report(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progress("epoch", epoch + 1, epochs)
        callbacks.append(_Report())

    history = model.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        epochs=epochs, batch_size=batch_size, class_weight=class_weight,
        callbacks=callbacks, verbose=0,
    )

    pred = model.predict(x_test, verbose=0).argmax(axis=1)

    saved = None
    try:
        model.save(MODEL_PATH)
        saved = str(MODEL_PATH)
    except Exception:
        pass

    return {
        "model": model,
        "history": history.history,
        "test_accuracy": accuracy_score(y_test, pred),
        "y_test": y_test,
        "pred": pred,
        "class_codes": labels,
        "report": classification_report(y_test, pred, labels=list(range(len(labels))), target_names=labels, zero_division=0),
        "split": {"train": len(x_train), "val": len(x_val), "test": len(x_test)},
        "model_path": saved,
    }
