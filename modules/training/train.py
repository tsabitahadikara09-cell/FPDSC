"""Training CNN DermaCNN untuk ISIC 2018 MEL/NV/BCC.
Arsitektur CNN Conv2D yang dipakai pada project awal dipertahankan.
"""
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "dermacnn_isic2018.keras"
CLASS_CODES = ["MEL", "NV", "BCC"]

def _make_dataset(tf, paths, labels, img_size, batch_size, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((paths.astype(str), labels.astype(np.int32)))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 4096), seed=42, reshuffle_each_iteration=True)
    def load_image(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, [img_size, img_size])
        image = tf.cast(image, tf.float32) / 255.0
        return image, label
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

def train_model(df, epochs=10, batch_size=16, img_size=128, progress=None):
    import tensorflow as tf
    if df is None or df.empty:
        raise ValueError("Dataset training kosong. Muat ISIC 2018 Ground Truth dan Training_Input terlebih dahulu.")
    work = df[df.label.isin(CLASS_CODES)].dropna(subset=["path", "label"]).copy()
    counts = work.label.value_counts().to_dict()
    missing = [c for c in CLASS_CODES if counts.get(c, 0) < 3]
    if missing:
        raise ValueError("Data tiap kelas belum cukup untuk split stratified. Kelas kurang: " + ", ".join(f"{c}={counts.get(c,0)}" for c in missing))
    paths = work.path.astype(str).to_numpy()
    y = work.label.map({c:i for i,c in enumerate(CLASS_CODES)}).to_numpy(dtype=np.int32)
    indices = np.arange(len(y))
    train_idx, temp_idx = train_test_split(indices, test_size=0.30, random_state=42, stratify=y)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=42, stratify=y[temp_idx])
    train_ds = _make_dataset(tf, paths[train_idx], y[train_idx], img_size, batch_size, shuffle=True)
    val_ds = _make_dataset(tf, paths[val_idx], y[val_idx], img_size, batch_size)
    test_ds = _make_dataset(tf, paths[test_idx], y[test_idx], img_size, batch_size)
    weights = compute_class_weight(class_weight="balanced", classes=np.arange(len(CLASS_CODES)), y=y[train_idx])
    class_weight = {i: float(weight) for i, weight in enumerate(weights)}

    # Arsitektur CNN asli dari modules/training.py pada ZIP pengguna.
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(img_size, img_size, 3)),
        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(3, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)]
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    callbacks.append(tf.keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_loss", save_best_only=True))
    if progress:
        class ProgressCallback(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progress("epoch", epoch + 1, int(epochs), logs or {})
        callbacks.append(ProgressCallback())
    history = model.fit(train_ds, validation_data=val_ds, epochs=int(epochs), class_weight=class_weight, callbacks=callbacks, verbose=0)
    probabilities = model.predict(test_ds, verbose=0)
    y_pred = probabilities.argmax(axis=1)
    y_test = y[test_idx]
    report = classification_report(y_test, y_pred, labels=[0,1,2], target_names=CLASS_CODES, output_dict=True, zero_division=0)
    return {
        "model": model, "history": history.history, "test_accuracy": accuracy_score(y_test, y_pred),
        "y_test": y_test, "pred": y_pred, "y_score": probabilities, "class_codes": CLASS_CODES,
        "report": report, "test_paths": paths[test_idx].tolist(),
        "split": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "class_counts": {c: int(counts.get(c,0)) for c in CLASS_CODES}, "model_path": str(MODEL_PATH),
    }
