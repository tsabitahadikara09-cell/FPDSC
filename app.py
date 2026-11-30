# ============================================================
# DermaCNN | ISIC 2018 - MEL, NV, BKL
# Dataset paths are detected automatically. No manual path inputs.
# ============================================================
import os, glob, random, warnings
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

try:
    import cv2
except Exception:
    cv2 = None

st.set_page_config(page_title="DermaCNN | ISIC 2018", page_icon="🧬", layout="wide")

# ---------------------------- CONFIG ----------------------------
TARGET_CLASSES = ["MEL", "NV", "BKL"]
CLASS_NAMES = {"MEL": "Melanoma", "NV": "Melanocytic Nevus", "BKL": "Benign Keratosis"}

# app.py is expected in D:\DSC FP\Streamlit. Dataset is one folder above it.
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
IMAGE_DIR_CANDIDATES = [
    PROJECT_ROOT / "ISIC2018_Task3_Training_Input",
    APP_DIR / "ISIC2018_Task3_Training_Input",
    APP_DIR / "dataset" / "images",
    APP_DIR / "dataset" / "ISIC2018_Task3_Training_Input",
    Path(r"D:\DSC FP\ISIC2018_Task3_Training_Input"),
]
GT_DIR_CANDIDATES = [
    PROJECT_ROOT / "ISIC2018_Task3_Training_GroundTruth",
    APP_DIR / "ISIC2018_Task3_Training_GroundTruth",
    APP_DIR / "dataset" / "ISIC2018_Task3_Training_GroundTruth",
    Path(r"D:\DSC FP\ISIC2018_Task3_Training_GroundTruth"),
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ----------------------- AUTO PATH DETECTION --------------------
def detect_image_folder():
    for folder in IMAGE_DIR_CANDIDATES:
        if folder.is_dir():
            found = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            if found:
                return folder
    return None


def detect_groundtruth_csv():
    for folder in GT_DIR_CANDIDATES:
        if folder.is_file() and folder.suffix.lower() == ".csv":
            return folder
        if folder.is_dir():
            csvs = list(folder.glob("*.csv")) + list(folder.glob("**/*.csv"))
            csvs = list(dict.fromkeys(csvs))
            # Prefer the official Training GroundTruth CSV, not supplement/grouping files.
            preferred = [p for p in csvs if "groundtruth" in p.name.lower() and "supplement" not in p.name.lower() and "group" not in p.name.lower()]
            if preferred:
                return preferred[0]
            if csvs:
                return csvs[0]
    # Also check common CSV directly in project root
    for root in [PROJECT_ROOT, APP_DIR]:
        if root.exists():
            candidates = list(root.glob("*Training*GroundTruth*.csv"))
            candidates = [p for p in candidates if "supplement" not in p.name.lower() and "group" not in p.name.lower()]
            if candidates:
                return candidates[0]
    return None


@st.cache_data(show_spinner=False)
def list_images(folder_string):
    if not folder_string or not Path(folder_string).is_dir():
        return []
    return sorted([p for p in Path(folder_string).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])



@st.cache_data(show_spinner=False)
def read_groundtruth(csv_string):
    if not csv_string or not Path(csv_string).is_file():
        return None
    try:
        return pd.read_csv(csv_string)
    except Exception:
        return None



def normalize_id(value):
    value = str(value).strip()
    return Path(value).stem



def make_dataset(image_folder, csv_file):
    files = list_images(str(image_folder) if image_folder else "")
    gt = read_groundtruth(str(csv_file) if csv_file else "")
    if not files or gt is None or gt.empty:
        return pd.DataFrame(columns=["image_id", "path", "label"]), files, gt

    # Normalize headers; official ISIC CSV usually has image + MEL/NV/BKL columns.
    gt.columns = [str(c).strip() for c in gt.columns]
    lower_map = {str(c).lower(): c for c in gt.columns}
    label_cols = [lower_map[c.lower()] for c in TARGET_CLASSES if c.lower() in lower_map]
    if not label_cols:
        return pd.DataFrame(columns=["image_id", "path", "label"]), files, gt

    id_col = None
    for candidate in ["image", "image_id", "filename", "file", "name"]:
        if candidate in lower_map:
            id_col = lower_map[candidate]
            break
    if id_col is None:
        id_col = gt.columns[0]

    work = gt[[id_col] + label_cols].copy()
    work[label_cols] = work[label_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    # Accept only rows with exactly one positive target label (avoid all-zero rows
    # being silently classified as MEL by idxmax).
    positive = work[label_cols].eq(1)
    valid_rows = positive.sum(axis=1) == 1
    work = work.loc[valid_rows].copy()
    work["label"] = positive.loc[valid_rows].idxmax(axis=1).map(lambda c: str(c).upper())
    work["image_id"] = work[id_col].astype(str).map(normalize_id)

    image_map = {p.stem: str(p) for p in files}
    rows = []
    for row in work.itertuples(index=False):
        image_id = getattr(row, "image_id")
        label = getattr(row, "label")
        if image_id in image_map and label in TARGET_CLASSES:
            rows.append({"image_id": image_id, "path": image_map[image_id], "label": label})
    # If a malformed CSV has duplicate IDs, retain one row per image.
    dataset = pd.DataFrame(rows).drop_duplicates("image_id") if rows else pd.DataFrame(columns=["image_id", "path", "label"])
    return dataset, files, gt



def load_rgb(path):
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def pil_to_np(img):
    return np.asarray(img.convert("RGB"))


def apply_filter(arr, method, kernel):
    if cv2 is None:
        return arr
    kernel = max(3, int(kernel))
    if kernel % 2 == 0:
        kernel += 1
    if method == "Median":
        return cv2.medianBlur(arr, kernel)
    if method == "Gaussian":
        return cv2.GaussianBlur(arr, (kernel, kernel), 0)
    if method == "Bilateral":
        return cv2.bilateralFilter(arr, kernel, 50, 50)
    return arr


def segmentation(arr, threshold_mode="Otsu"):
    """Segmentasikan area lesi secara konservatif, fokus pada pusat lesi.

    Return mask biner (lesi=255, background=0). Rambut panjang/tipis ditekan
    dengan morphology dan komponen yang terlalu memanjang tidak diprioritaskan.
    """
    rgb = np.asarray(arr, dtype=np.uint8)
    h, w = rgb.shape[:2]
    if cv2 is None:
        return np.full((h, w), 255, dtype=np.uint8)

    # Working resolution keeps morphology stable and fast.
    scale = min(1.0, 512.0 / max(h, w))
    small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else rgb.copy()
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0]
    smooth = cv2.GaussianBlur(l_channel, (5, 5), 0)

    # Use a central ROI, avoiding image-edge artifacts and stray hairs.
    margin_x, margin_y = int(sw * 0.08), int(sh * 0.08)
    roi = np.zeros((sh, sw), dtype=np.uint8)
    roi[margin_y:sh-margin_y, margin_x:sw-margin_x] = 255
    if threshold_mode == "Otsu":
        vals = smooth[roi > 0]
        if vals.size:
            otsu_threshold, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            otsu_threshold = int(np.median(smooth))
        # Lesion may be darker OR more chromatically distinct; combine dark-L threshold
        # with a central color-distance cue, then retain the central candidate.
        dark_candidate = (smooth < otsu_threshold).astype(np.uint8) * 255
        # Adaptive threshold complements global Otsu for uneven illumination.
        adaptive = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5)
        candidate = cv2.bitwise_or(dark_candidate, adaptive)
    else:
        threshold = int(threshold_mode)
        candidate = (smooth < threshold).astype(np.uint8) * 255

    candidate = cv2.bitwise_and(candidate, roi)
    # Remove thin elongated structures (hair) and clean small noise.
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    candidate = cv2.medianBlur(candidate, 5)


    # Choose component near the center; penalize narrow/elongated components.
    n, labels, stats, centers = cv2.connectedComponentsWithStats(candidate, 8)
    center = np.array([sw / 2.0, sh / 2.0])
    diagonal = max(np.hypot(sw, sh), 1.0)
    best_id, best_score = 0, -1.0
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < max(30, 0.002 * sh * sw):
            continue
        dist = np.linalg.norm(centers[i] - center) / diagonal
        elongation = max(cw, ch) / max(1, min(cw, ch))
        score = area * (1.0 - min(dist, 1.0)) / (1.0 + max(0.0, elongation - 3.0) * 0.15)
        if score > best_score:
            best_score, best_id = score, i

    mask = np.zeros((sh, sw), dtype=np.uint8)
    if best_id:
        mask[labels == best_id] = 255
        # Smooth outline without over-expanding into surrounding skin.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    if scale < 1:
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def clahe_enhance(arr, clip_limit=2.0, grid=8):
    if cv2 is None:
        return arr
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(grid), int(grid)))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def remove_hair(arr, strength=17):
    if cv2 is None:
        return arr
    k = max(3, int(strength))
    if k % 2 == 0:
        k += 1
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    return cv2.inpaint(arr, mask, 3, cv2.INPAINT_TELEA)


def to_gray(arr):
    if cv2 is not None:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return np.asarray(Image.fromarray(arr).convert("L"))


def plot_image(arr, title, cmap=None):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(arr, cmap=cmap)
    ax.set_title(title)
    ax.axis("off")
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)



def dataset_status(dataset, all_files, image_dir, gt_csv):
    st.sidebar.markdown("### Dataset Status")
    st.sidebar.caption(f"Input: {image_dir if image_dir else 'Folder gambar tidak ditemukan'}")
    st.sidebar.caption(f"Ground Truth: {gt_csv if gt_csv else 'CSV tidak ditemukan'}")
    if len(dataset):
        st.sidebar.success(f"{len(dataset):,} gambar berlabel terbaca")
        for cls in TARGET_CLASSES:
            st.sidebar.caption(f"{cls}: {int((dataset.label == cls).sum()):,}")
    else:
        st.sidebar.error("Dataset belum terbaca. Cek folder dan file Ground Truth.")

# --------------------------- SIDEBAR ---------------------------
st.sidebar.markdown("# 🧬 DermaCNN")
st.sidebar.caption("Skin Lesion Classification | ISIC 2018")
page = st.sidebar.radio("Navigasi", ["Home", "Dataset", "Filtering", "Segmentation & Masking", "Enhancement", "Hair Removal", "Grayscale", "Training (CNN)", "Evaluation"])
st.sidebar.divider()

image_dir = detect_image_folder()
gt_csv = detect_groundtruth_csv()
df, all_image_files, ground_truth = make_dataset(image_dir, gt_csv)
dataset_status(df, all_image_files, image_dir, gt_csv)
if st.sidebar.button("🔄 Refresh Dataset", use_container_width=True):
    list_images.clear(); read_groundtruth.clear(); st.rerun()


# Selected image shared by image-processing pages
if len(df) > 0:
    selected_id = st.sidebar.selectbox("Pilih gambar", df["image_id"].tolist(), key="selected_image_id")
    selected_row = df.loc[df.image_id == selected_id].iloc[0]
    selected_path = selected_row["path"]
    selected_label = selected_row["label"]
    original_pil = load_rgb(selected_path)
    original = pil_to_np(original_pil)
else:
    selected_id = selected_path = selected_label = original_pil = original = None

# ---------------------------- HOME ----------------------------
if page == "Home":
    st.title("🧬 DermaCNN")
    st.subheader("Skin Lesion Classification — ISIC 2018")
    st.write("Eksplorasi preprocessing citra lesi kulit dan klasifikasi CNN menggunakan tiga kelas target: **MEL, NV, dan BKL**.")
    if image_dir and gt_csv:
        st.info("Path folder gambar dan Ground Truth dideteksi otomatis dari struktur folder project.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total file gambar", f"{len(all_image_files):,}")
    c2.metric("Gambar dengan label target", f"{len(df):,}")
    c3.metric("Kelas target", "3")
    st.markdown("### Distribusi kelas")
    if len(df):
        counts = df.label.value_counts().reindex(TARGET_CLASSES, fill_value=0)
        st.bar_chart(counts)
        cols = st.columns(3)
        for i, cls in enumerate(TARGET_CLASSES):
            cols[i].metric(cls, int(counts[cls]))
            cols[i].caption(CLASS_NAMES[cls])
    else:
        st.warning("Dataset belum terdeteksi. Aplikasi mencari folder input dan Ground Truth secara otomatis.")
        st.code(f"Folder yang dicari:\n{PROJECT_ROOT / 'ISIC2018_Task3_Training_Input'}\n\nGround Truth yang dicari:\n{PROJECT_ROOT / 'ISIC2018_Task3_Training_GroundTruth'}")
    st.markdown("---")
    st.caption("Catatan: path lokal laptop hanya dapat digunakan ketika Streamlit berjalan secara lokal. Deployment Cloud memerlukan dataset tersedia di server.")

# --------------------------- DATASET ---------------------------
elif page == "Dataset":
    st.title("📁 Dataset Explorer")
    st.caption("ISIC 2018 Training Dataset — MEL, NV, BKL")
    if len(df) == 0:
        st.error("Dataset belum terbaca. Periksa struktur folder dan file CSV Ground Truth.")
        st.write("**Folder Input:**", str(image_dir) if image_dir else "Tidak ditemukan")
        st.write("**Ground Truth:**", str(gt_csv) if gt_csv else "Tidak ditemukan")
        if ground_truth is not None:
            st.write("Kolom CSV yang terbaca:", list(ground_truth.columns))
    else:
        counts = df.label.value_counts().reindex(TARGET_CLASSES, fill_value=0)
        c1, c2 = st.columns([2, 1])
        with c1:
            st.dataframe(df[["image_id", "label"]], use_container_width=True, hide_index=True, height=450)
        with c2:
            st.bar_chart(counts)
        st.markdown("### Contoh gambar per kelas")
        cols = st.columns(3)
        for i, cls in enumerate(TARGET_CLASSES):
            sample = df[df.label == cls].head(3)
            with cols[i]:
                st.markdown(f"**{cls} — {CLASS_NAMES[cls]}**")
                for row in sample.itertuples():
                    st.image(row.path, caption=row.image_id, use_container_width=True)

# ------------------------- FILTERING --------------------------
elif page == "Filtering":
    st.title("🧹 Filtering")
    if original is None:
        st.warning("Dataset belum terbaca."); st.stop()
    method = st.selectbox("Metode", ["Median", "Gaussian", "Bilateral"])
    kernel = st.slider("Kernel size", 3, 15, 5, step=2)
    result = apply_filter(original, method, kernel)
    c1, c2 = st.columns(2)
    c1.image(original, caption=f"Original | {selected_id}", use_container_width=True)
    c2.image(result, caption=f"{method} Filtering", use_container_width=True)
    st.caption(f"Label ground truth: {selected_label}")

# ------------------- SEGMENTATION / MASKING -------------------
elif page == "Segmentation & Masking":
    st.title("✂️ Segmentation & Masking")
    if original is None:
        st.warning("Dataset belum terbaca."); st.stop()
    mode = st.selectbox("Metode threshold", ["Otsu", "Manual"])
    threshold = 0 if mode == "Otsu" else st.slider("Threshold", 0, 255, 120)
    mask = segmentation(original, "Otsu" if mode == "Otsu" else threshold)
    masked = original.copy()
    masked[mask == 0] = 0
    c1, c2, c3 = st.columns(3)
    c1.image(original, caption="Original", use_container_width=True)
    c2.image(mask, caption="Mask", use_container_width=True)
    c3.image(masked, caption="Masked", use_container_width=True)

# ------------------------ ENHANCEMENT -------------------------
elif page == "Enhancement":
    st.title("✨ Image Enhancement")
    if original is None:
        st.warning("Dataset belum terbaca."); st.stop()
    clip = st.slider("CLAHE clip limit", 1.0, 5.0, 2.0, 0.5)
    grid = st.slider("Grid size", 2, 16, 8)
    result = clahe_enhance(original, clip, grid)
    c1, c2 = st.columns(2)
    c1.image(original, caption="Original", use_container_width=True)
    c2.image(result, caption="Enhanced (CLAHE)", use_container_width=True)

# ------------------------ HAIR REMOVAL ------------------------
elif page == "Hair Removal":
    st.title("🪒 Hair Removal")
    if original is None:
        st.warning("Dataset belum terbaca."); st.stop()
    strength = st.slider("Black-hat kernel", 7, 31, 17, step=2)
    result = remove_hair(original, strength)
    c1, c2 = st.columns(2)
    c1.image(original, caption="Original", use_container_width=True)
    c2.image(result, caption="Hair removal (Black-hat + Inpainting)", use_container_width=True)

# ------------------------- GRAYSCALE --------------------------
elif page == "Grayscale":
    st.title("⚫ Grayscale")
    if original is None:
        st.warning("Dataset belum terbaca."); st.stop()
    gray = to_gray(original)
    c1, c2 = st.columns(2)
    c1.image(original, caption="Original", use_container_width=True)
    c2.image(gray, caption="Grayscale", use_container_width=True)

# -------------------------- TRAINING --------------------------
elif page == "Training (CNN)":
    st.title("🧠 Training CNN")
    if len(df) == 0:
        st.error("Dataset belum tersedia untuk training."); st.stop()
    st.markdown("Training menggunakan pembagian **train / validation / test** terstratifikasi dan data augmentation ringan.")
    st.info("TensorFlow harus tersedia pada environment Python Streamlit. Jika belum, install dengan: `py -m pip install tensorflow scikit-learn`.")
    epochs = st.slider("Epoch", 1, 50, 12)
    batch_size = st.selectbox("Batch size", [8, 16, 32], index=1)
    image_size = st.selectbox("Image size", [128, 160, 224], index=2)
    max_per_class = st.number_input("Maksimum gambar per kelas (0 = semua)", min_value=0, value=300, step=50)
    test_ratio = st.slider("Proporsi test set", 0.10, 0.30, 0.20, 0.05)
    val_ratio = st.slider("Proporsi validation dari train", 0.10, 0.30, 0.20, 0.05)
    if st.button("🚀 Mulai Training", type="primary"):
        try:
            import tensorflow as tf
            from sklearn.model_selection import train_test_split
            from sklearn.utils.class_weight import compute_class_weight
            from tensorflow.keras import layers, models, callbacks

            tf.keras.utils.set_random_seed(42)
            work = df.copy()
            if int(max_per_class) > 0:
                work = work.groupby("label", group_keys=False).head(int(max_per_class))
            work = work[work.path.map(lambda p: Path(p).is_file())]
            if work.label.nunique() < 2 or work.label.value_counts().min() < 3:
                st.error("Setiap kelas membutuhkan minimal 3 gambar agar pembagian train/validation/test dapat dilakukan.")
                st.stop()
            paths = work.path.to_numpy()
            labels = work.label.to_numpy()
            # First split test set; then validation set from remaining training portion.
            p_trainval, p_test, y_trainval, y_test = train_test_split(paths, labels, test_size=float(test_ratio), random_state=42, stratify=labels)
            relative_val = float(val_ratio)
            p_train, p_val, y_train, y_val = train_test_split(p_trainval, y_trainval, test_size=relative_val, random_state=42, stratify=y_trainval)

            class_to_idx = {cls: i for i, cls in enumerate(TARGET_CLASSES)}
            y_train_idx = np.array([class_to_idx[x] for x in y_train], dtype=np.int32)
            y_val_idx = np.array([class_to_idx[x] for x in y_val], dtype=np.int32)
            y_test_idx = np.array([class_to_idx[x] for x in y_test], dtype=np.int32)

            def make_ds(paths, y, training=False):
                path_ds = tf.data.Dataset.from_tensor_slices(paths)
                label_ds = tf.data.Dataset.from_tensor_slices(y)
                ds = tf.data.Dataset.zip((path_ds, label_ds))
                def read_img(path, label):
                    raw = tf.io.read_file(path)
                    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
                    img.set_shape([None, None, 3])
                    img = tf.image.resize(img, [image_size, image_size])
                    img = tf.cast(img, tf.float32) / 255.0
                    return img, label
                ds = ds.map(read_img, num_parallel_calls=tf.data.AUTOTUNE)
                if training:
                    ds = ds.shuffle(min(len(paths), 2000), seed=42, reshuffle_each_iteration=True)
                ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
                return ds

            train_ds = make_ds(p_train, y_train_idx, True)
            val_ds = make_ds(p_val, y_val_idx)
            test_ds = make_ds(p_test, y_test_idx)

            augmentation = models.Sequential([
                layers.RandomFlip("horizontal"),
                layers.RandomRotation(0.08),
                layers.RandomZoom(0.08),
            ], name="augmentation")
            model = models.Sequential([
                layers.Input(shape=(image_size, image_size, 3)),
                augmentation,
                layers.Conv2D(32, 3, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling2D(),
                layers.Conv2D(64, 3, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling2D(),
                layers.Conv2D(128, 3, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling2D(),
                layers.Conv2D(192, 3, padding="same", activation="relu"), layers.GlobalAveragePooling2D(),
                layers.Dense(128, activation="relu"), layers.Dropout(0.40),
                layers.Dense(len(TARGET_CLASSES), activation="softmax")
            ])
            model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            class_weights_values = compute_class_weight(class_weight="balanced", classes=np.unique(y_train_idx), y=y_train_idx)
            class_weights = {int(cls): float(weight) for cls, weight in zip(np.unique(y_train_idx), class_weights_values)}
            callbacks_list = [
                callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
            ]
            with st.spinner("Training CNN sedang berjalan. Proses dapat memerlukan waktu..."):
                history = model.fit(train_ds, validation_data=val_ds, epochs=int(epochs), class_weight=class_weights, callbacks=callbacks_list, verbose=0)
                test_loss, test_acc = model.evaluate(test_ds, verbose=0)
                probabilities = model.predict(test_ds, verbose=0)
                predictions = probabilities.argmax(axis=1)

            st.session_state["cnn_model"] = model
            st.session_state["cnn_class_names"] = TARGET_CLASSES
            st.session_state["cnn_history"] = history.history
            st.session_state["cnn_test_loss"] = float(test_loss)
            st.session_state["cnn_test_accuracy"] = float(test_acc)
            st.session_state["cnn_y_test"] = y_test_idx
            st.session_state["cnn_y_pred"] = predictions
            st.session_state["cnn_probabilities"] = probabilities
            st.session_state["cnn_test_paths"] = list(p_test)
            st.session_state["cnn_image_size"] = int(image_size)
            st.session_state["cnn_class_weights"] = class_weights
            st.success(f"Training selesai! Test accuracy: {test_acc:.3f} | Test loss: {test_loss:.3f}")
            hist = history.history
            c1, c2 = st.columns(2)
            with c1:
                fig, ax = plt.subplots(); ax.plot(hist.get("accuracy", []), label="Train"); ax.plot(hist.get("val_accuracy", []), label="Validation"); ax.set_title("Accuracy"); ax.set_xlabel("Epoch"); ax.legend(); st.pyplot(fig); plt.close(fig)
            with c2:
                fig, ax = plt.subplots(); ax.plot(hist.get("loss", []), label="Train"); ax.plot(hist.get("val_loss", []), label="Validation"); ax.set_title("Loss"); ax.set_xlabel("Epoch"); ax.legend(); st.pyplot(fig); plt.close(fig)
            st.write("**Pembagian data:**", f"Train {len(p_train):,} | Validation {len(p_val):,} | Test {len(p_test):,}")
            st.write("**Class weights:**", class_weights)
        except ModuleNotFoundError as e:
            st.error(f"Library belum terinstal: {e}. Install: `py -m pip install tensorflow scikit-learn`.")
        except Exception as e:
            st.exception(e)

# ------------------------- EVALUATION -------------------------
elif page == "Evaluation":
    st.title("📊 Evaluation")
    if "cnn_model" not in st.session_state:
        st.info("Belum ada model yang dilatih dalam sesi ini. Jalankan Training (CNN) terlebih dahulu.")
    else:
        loss = st.session_state.get("cnn_test_loss", np.nan)
        accuracy = st.session_state.get("cnn_test_accuracy", np.nan)
        c1, c2 = st.columns(2)
        c1.metric("Test Accuracy", f"{accuracy:.3%}")
        c2.metric("Test Loss", f"{loss:.4f}")
        history = st.session_state.get("cnn_history", {})
        if history:
            st.markdown("### Training Curves")
            c1, c2 = st.columns(2)
            with c1:
                fig, ax = plt.subplots(); ax.plot(history.get("accuracy", []), label="Train"); ax.plot(history.get("val_accuracy", []), label="Validation"); ax.set_title("Accuracy"); ax.set_xlabel("Epoch"); ax.legend(); st.pyplot(fig); plt.close(fig)
            with c2:
                fig, ax = plt.subplots(); ax.plot(history.get("loss", []), label="Train"); ax.plot(history.get("val_loss", []), label="Validation"); ax.set_title("Loss"); ax.set_xlabel("Epoch"); ax.legend(); st.pyplot(fig); plt.close(fig)
        try:
            from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
            y_true = st.session_state.get("cnn_y_test")
            y_pred = st.session_state.get("cnn_y_pred")
            if y_true is not None and y_pred is not None:
                labels = list(range(len(TARGET_CLASSES)))
                report = classification_report(y_true, y_pred, labels=labels, target_names=TARGET_CLASSES, output_dict=True, zero_division=0)
                st.markdown("### Classification Report")
                report_df = pd.DataFrame(report).transpose()
                st.dataframe(report_df.round(4), use_container_width=True)
                cm = confusion_matrix(y_true, y_pred, labels=labels)
                st.markdown("### Confusion Matrix")
                fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(cm, interpolation="nearest"); ax.set_title("Confusion Matrix"); ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_xticks(labels, TARGET_CLASSES); ax.set_yticks(labels, TARGET_CLASSES)
                for r in range(cm.shape[0]):
                    for c in range(cm.shape[1]): ax.text(c, r, int(cm[r, c]), ha="center", va="center")
                fig.colorbar(im, ax=ax); st.pyplot(fig); plt.close(fig)
                st.markdown("### Ringkasan Metric")
                m1, m2, m3 = st.columns(3)
                m1.metric("Macro Precision", f"{precision_score(y_true, y_pred, average='macro', zero_division=0):.3f}")
                m2.metric("Macro Recall", f"{recall_score(y_true, y_pred, average='macro', zero_division=0):.3f}")
                m3.metric("Macro F1-score", f"{f1_score(y_true, y_pred, average='macro', zero_division=0):.3f}")
                # CSV export of test predictions
                probs = st.session_state.get("cnn_probabilities")
                test_paths = st.session_state.get("cnn_test_paths", [])
                pred_df = pd.DataFrame({"image_path": test_paths, "true_label": [TARGET_CLASSES[i] for i in y_true], "predicted_label": [TARGET_CLASSES[i] for i in y_pred]})
                if probs is not None:
                    for i, cls in enumerate(TARGET_CLASSES): pred_df[f"prob_{cls}"] = probs[:, i]
                st.download_button("⬇️ Download Test Prediction CSV", pred_df.to_csv(index=False).encode("utf-8"), "dermacnn_test_predictions.csv", "text/csv")
        except ModuleNotFoundError:
            st.warning("Install scikit-learn untuk report evaluasi: `py -m pip install scikit-learn`.")
        if st.button("💾 Save Model (.keras)"):
            try:
                model = st.session_state["cnn_model"]
                model.save(str(APP_DIR / "dermacnn_model.keras"))
                st.success(f"Model tersimpan: {APP_DIR / 'dermacnn_model.keras'}")
            except Exception as e:
                st.error(f"Gagal menyimpan model: {e}")
