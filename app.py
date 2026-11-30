"""DermaCNN - preprocessing, CNN training, and evaluation without metadata/GT CSV."""
from pathlib import Path
import re
import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

try:
    import cv2
except ImportError:
    cv2 = None

st.set_page_config(page_title="DermaCNN", page_icon="🧬", layout="wide")

CLASS_ORDER = ["MEL", "NV", "BKL"]
CLASS_NAMES = {"MEL": "Melanoma", "NV": "Melanocytic Nevus", "BKL": "Benign Keratosis-like Lesion"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", "site-packages"}
ROOT = Path(__file__).resolve().parent

# --------------------------- Dataset discovery (no CSV/metadata) ---------------------------
def infer_label(path: Path):
    """Infer labels only from class folder names or explicit filename prefixes."""
    parts = [p.upper() for p in path.parts]
    for code in CLASS_ORDER:
        if code in parts:
            return code
    stem = path.stem.upper()
    m = re.match(r"^(MEL|NV|BKL)[_-]", stem)
    if m:
        return m.group(1)
    return None


@st.cache_data(show_spinner=False)
def scan_dataset():
    found = []
    roots = [ROOT, ROOT.parent]
    seen = set()
    for root in roots:
        if not root.exists():
            continue
        try:
            for p in root.rglob("*"):
                if any(part in SKIP_DIRS for part in p.parts):
                    continue
                if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                resolved = str(p.resolve())
                if resolved in seen:
                    continue
                seen.add(resolved)
                label = infer_label(p)
                found.append({"image_id": p.stem, "path": resolved, "label": label, "class_name": CLASS_NAMES.get(label, "Unlabeled")})
        except OSError:
            continue
    return pd.DataFrame(found, columns=["image_id", "path", "label", "class_name"])



def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def rgb(image):
    if isinstance(image, Image.Image):
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if arr.max(initial=0) <= 1:
            arr = arr * 255
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def odd(k):
    k = max(3, int(k))
    return k if k % 2 else k + 1


def filter_image(img, method, kernel=5):
    arr = rgb(img)
    if cv2 is None:
        return arr
    k = odd(kernel)
    if method == "Mean": return cv2.blur(arr, (k, k))
    if method == "Median": return cv2.medianBlur(arr, k)
    if method == "Gaussian": return cv2.GaussianBlur(arr, (k, k), 0)
    if method == "Bilateral": return cv2.bilateralFilter(arr, k, 60, 60)
    return arr


# --------------------------- Lesion segmentation ---------------------------
def segmentation(img, sensitivity=55, min_area_ratio=0.01):
    """Approximate lesion mask. Returns mask, RGB image with red contour, masked RGB."""
    arr = rgb(img)
    h, w = arr.shape[:2]
    if cv2 is None:
        return np.zeros((h, w), np.uint8), arr.copy(), arr.copy()
    scale = min(1.0, 520.0 / max(h, w))
    small = cv2.resize(arr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else arr.copy()
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    L, A, B = cv2.split(lab)
    # Smooth while retaining boundary
    Ls = cv2.GaussianBlur(L, (5, 5), 0)
    As = cv2.GaussianBlur(A, (5, 5), 0)
    Bs = cv2.GaussianBlur(B, (5, 5), 0)
    # Dark and chromatic cues. Hair suppression by excluding very thin elongated components later.
    dark_cut = np.percentile(Ls, max(30, min(70, sensitivity)))
    dark = Ls < dark_cut
    chroma_dist = np.sqrt((As.astype(np.float32)-np.median(As))**2 + (Bs.astype(np.float32)-np.median(Bs))**2)
    chroma = chroma_dist > np.percentile(chroma_dist, max(70, min(96, sensitivity + 25)))
    adaptive = cv2.adaptiveThreshold(Ls, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 3) > 0
    candidate = ((dark & (chroma | adaptive)) | (chroma & adaptive)).astype(np.uint8) * 255
    # Avoid edge/vignette, but do not force lesion to be centered.
    roi = np.zeros((sh, sw), np.uint8)
    mx, my = max(2, int(sw * .025)), max(2, int(sh * .025))
    roi[my:sh-my, mx:sw-mx] = 255
    candidate = cv2.bitwise_and(candidate, roi)
    # Morphology helps connect lesion region and suppress hair filaments.
    close_k = max(5, odd(min(sh, sw) * .045))
    open_k = max(3, odd(min(sh, sw) * .012))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)), iterations=2)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    candidate = cv2.medianBlur(candidate, 5)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(candidate, 8)
    center = np.array([sw/2, sh/2]); diagonal = max(1.0, float(np.hypot(sw, sh)))
    chosen, score_best = 0, -1
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < max(30, int(min_area_ratio * sh * sw)):
            continue
        elong = max(cw, ch) / max(1, min(cw, ch))
        # Reject hair-like narrow components
        if elong > 7 and area / max(cw, ch) < 4:
            continue
        dist = np.linalg.norm(centers[i] - center) / diagonal
        score = area * (1 - min(float(dist), .8)) / (1 + max(0, elong - 3) * .2)
        if score > score_best:
            chosen, score_best = i, score
    mask_s = np.zeros((sh, sw), np.uint8)
    if chosen:
        mask_s[labels == chosen] = 255
        mask_s = cv2.morphologyEx(mask_s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        mask_s = cv2.GaussianBlur(mask_s, (5, 5), 0)
        mask_s = cv2.threshold(mask_s, 127, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.resize(mask_s, (w, h), interpolation=cv2.INTER_NEAREST) if scale < 1 else mask_s
    overlay = arr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(overlay, contours, -1, (255, 0, 0), max(2, int(min(h, w)/250)))
    masked = cv2.bitwise_and(arr, arr, mask=mask)
    return mask, overlay, masked


def enhance(img, clip=2.0, grid=8):
    arr = rgb(img)
    if cv2 is None: return arr
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB); l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(grid), int(grid)))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2RGB)


def hair_removal(img, kernel_size=17, threshold=12):
    arr = rgb(img)
    if cv2 is None: return arr, np.zeros(arr.shape[:2], np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    k = odd(kernel_size)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    raw = cv2.threshold(bh, int(threshold), 255, cv2.THRESH_BINARY)[1]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    mask = np.zeros_like(raw)
    for i in range(1, n):
        cw, ch, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        length = max(cw, ch); ratio = length / max(1, min(cw, ch))
        if length >= max(15, int(.035 * max(arr.shape[:2]))) and ratio >= 2.5 and area / max(1, length) <= 8:
            mask[labels == i] = 255
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cv2.inpaint(arr, mask, 3, cv2.INPAINT_TELEA), mask



def gray(img):
    arr = rgb(img)
    if cv2 is None: return np.asarray(Image.fromarray(arr).convert("L"))
    return cv2.cvtColor(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)



# --------------------------- CNN Training/Evaluation ---------------------------
def build_cnn(image_size=160, num_classes=3):
    import tensorflow as tf
    from tensorflow.keras import layers, models
    inp = layers.Input(shape=(image_size, image_size, 3))
    x = layers.Rescaling(1./255)(inp)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(192, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(.4)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def make_tf_datasets(df, image_size, batch_size, val_fraction=.2):
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    data = df[df.label.isin(CLASS_ORDER)].copy()
    counts = data.label.value_counts()
    data = data[data.label.isin(counts[counts >= 5].index)]
    counts = data.label.value_counts()
    if data.label.nunique() < 2 or len(data) < 15 or counts.min() < 5:
        raise ValueError("Training membutuhkan minimal 2 kelas, dengan setidaknya 5 gambar per kelas agar train/validation split stabil. Label harus berasal dari folder kelas atau prefix MEL_/NV_/BKL_.")
    data["y"] = data.label.map({c:i for i,c in enumerate(CLASS_ORDER)}).astype(int)
    stratify = data.label if data.label.value_counts().min() >= 2 else None
    train_df, val_df = train_test_split(data, test_size=val_fraction, random_state=42, stratify=stratify)
    def make(frame, training=False):
        ds = tf.data.Dataset.from_tensor_slices((frame.path.tolist(), frame.y.tolist()))
        def load(path, y):
            b = tf.io.read_file(path); x = tf.io.decode_image(b, channels=3, expand_animations=False); x.set_shape([None, None, 3])
            x = tf.image.resize(x, (image_size, image_size)); return x, y
        ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
        if training: ds = ds.shuffle(len(frame), seed=42)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return make(train_df, True), make(val_df), val_df.reset_index(drop=True)



# --------------------------- App layout/navigation ---------------------------
pages = ["Home", "Dataset", "Filtering", "Segmentation & Masking", "Enhancement", "Hair Removal", "Grayscale", "Training (CNN)", "Evaluation"]
page = st.sidebar.radio("🧬 DermaCNN | Navigasi", pages)
st.sidebar.divider()
df = scan_dataset()
st.sidebar.caption(f"Gambar ditemukan: {len(df)}")
st.sidebar.caption(f"Gambar berlabel MEL/NV/BKL: {int(df.label.notna().sum())}")
if st.sidebar.button("Refresh dataset"):
    scan_dataset.clear(); st.rerun()
source = st.sidebar.radio("Input citra", ["Dataset", "Upload"], horizontal=True)
image, image_name = None, ""
if source == "Dataset":
    if not df.empty:
        pick = st.sidebar.selectbox("Pilih gambar", range(len(df)), format_func=lambda i: f"{df.iloc[i].image_id} | {df.iloc[i].label or 'Unlabeled'}")
        row = df.iloc[pick]; image = read_rgb(row.path); image_name = row.image_id
    else:
        st.sidebar.info("Tidak ada gambar dalam repository. Upload gambar untuk preprocessing.")
else:
    uploaded = st.sidebar.file_uploader("Upload citra", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is not None:
        image = rgb(Image.open(uploaded)); image_name = uploaded.name


if page == "Home":
    st.title("🧬 DermaCNN")
    st.subheader("Skin Lesion Image Preprocessing & CNN Classification")
    st.write("Preprocessing citra lesi kulit, pelatihan CNN, dan evaluasi model. Ground Truth CSV dan metadata tidak digunakan.")
    a, b, c = st.columns(3); a.metric("Total gambar", len(df)); b.metric("Gambar berlabel", int(df.label.notna().sum())); c.metric("Kelas target", 3)
    st.markdown("### Modul")
    st.markdown("Filtering · Segmentation & Masking · Enhancement · Hair Removal · Grayscale · Training CNN · Evaluation")
    if image is not None: st.image(image, caption=f"Gambar aktif: {image_name}", use_container_width=True)
    else: st.info("Pilih gambar dari Dataset atau upload gambar melalui sidebar.")

elif page == "Dataset":
    st.title("📁 Dataset")
    st.caption("Metadata dan Ground Truth CSV tidak digunakan. Label diambil dari nama folder atau prefix file.")
    if df.empty: st.warning("Belum ditemukan gambar dalam repository. Upload gambar untuk preprocessing.")
    else:
        st.metric("Total gambar", len(df)); st.metric("Gambar berlabel", int(df.label.notna().sum()))
        counts = df.label.value_counts(dropna=True).reindex(CLASS_ORDER, fill_value=0)
        st.bar_chart(counts)
        st.dataframe(df[["image_id", "label", "class_name"]], use_container_width=True)
        st.warning("Gambar tanpa label tetap dapat digunakan untuk preprocessing, tetapi tidak digunakan untuk Training/Evaluation supervised CNN.")

elif page == "Filtering":
    st.title("🧹 Filtering")
    if image is None: st.warning("Pilih gambar atau upload citra terlebih dahulu.")
    else:
        method = st.selectbox("Metode", ["Mean", "Median", "Gaussian", "Bilateral"]); kernel = st.slider("Kernel", 3, 15, 5, step=2)
        out = filter_image(image, method, kernel); c1,c2=st.columns(2); c1.image(image, caption="Original", use_container_width=True); c2.image(out, caption=method, use_container_width=True)

elif page == "Segmentation & Masking":
    st.title("✂️ Segmentation & Masking")
    st.caption("Kontur lesi ditampilkan merah pada RGB asli. Mask merupakan pendekatan klasik dan harus diperiksa secara visual.")
    if image is None: st.warning("Pilih gambar atau upload citra terlebih dahulu.")
    else:
        sens = st.slider("Sensitivitas", 35, 75, 55, 5); min_area = st.slider("Area minimum", 0.005, 0.05, 0.01, 0.005)
        mask, contour, masked = segmentation(image, sens, min_area)
        c1,c2,c3=st.columns(3); c1.image(image, caption="Original RGB", use_container_width=True); c2.image(mask, caption="Mask (putih=lesi)", use_container_width=True); c3.image(contour, caption="Kontur lesi merah", use_container_width=True)
        with st.expander("Tampilkan hasil masking RGB"): st.image(masked, caption="RGB di luar mask dihilangkan", use_container_width=True)

elif page == "Enhancement":
    st.title("✨ Enhancement")
    if image is None: st.warning("Pilih gambar atau upload citra terlebih dahulu.")
    else:
        clip=st.slider("CLAHE clip limit", 1.0, 5.0, 2.0, .5); grid=st.slider("Grid size", 2, 16, 8); out=enhance(image, clip, grid); c1,c2=st.columns(2); c1.image(image, caption="Original", use_container_width=True); c2.image(out, caption="Enhanced CLAHE", use_container_width=True)

elif page == "Hair Removal":
    st.title("🪒 Hair Removal")
    if image is None: st.warning("Pilih gambar atau upload citra terlebih dahulu.")
    else:
        k=st.slider("Black-hat kernel", 7, 31, 17, step=2); t=st.slider("Threshold", 1, 40, 12); out,mask=hair_removal(image,k,t); c1,c2,c3=st.columns(3); c1.image(image, caption="Original", use_container_width=True); c2.image(mask, caption="Hair mask", use_container_width=True); c3.image(out, caption="Hair removed", use_container_width=True)

elif page == "Grayscale":
    st.title("⚫ Grayscale")
    if image is None: st.warning("Pilih gambar atau upload citra terlebih dahulu.")
    else: c1,c2=st.columns(2); c1.image(image, caption="Original", use_container_width=True); c2.image(gray(image), caption="Grayscale", use_container_width=True)

elif page == "Training (CNN)":
    st.title("🧠 Training CNN")
    st.write("Training hanya menggunakan gambar yang labelnya terbaca dari folder MEL/NV/BKL atau prefix MEL_, NV_, BKL_. Ground Truth CSV tidak digunakan.")
    labeled = df[df.label.isin(CLASS_ORDER)].copy()
    class_counts = labeled.label.value_counts().reindex(CLASS_ORDER, fill_value=0)
    st.dataframe(class_counts.rename("Jumlah gambar"))
    with st.form("train_form"):
        epochs=st.slider("Epoch", 1, 30, 8); batch=st.selectbox("Batch size", [8,16,32], index=1); size=st.selectbox("Image size", [96,128,160,224], index=2); start=st.form_submit_button("Mulai Training")
    if start:
        try:
            import tensorflow as tf
            train_ds, val_ds, val_df = make_tf_datasets(labeled, size, batch)
            model = build_cnn(size, 3)
            prog=st.progress(0); status=st.empty()
            class StreamlitCallback(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    prog.progress(min(100, int((epoch+1)/epochs*100))); status.write(f"Epoch {epoch+1}/{epochs} — loss: {logs.get('loss',0):.4f}, val_loss: {logs.get('val_loss',0):.4f}")
            callbacks=[StreamlitCallback(), tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
            history=model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=0)
            out_dir=ROOT/"models"; out_dir.mkdir(parents=True, exist_ok=True); model.save(out_dir/"dermacnn.keras")
            st.session_state["model"] = model; st.session_state["val_df"] = val_df; st.session_state["model_image_size"] = size
            st.session_state["history"] = history.history
            st.success("Training selesai. Model dan data validasi tersimpan pada session.")
            h=pd.DataFrame(history.history); st.subheader("Accuracy curves"); st.line_chart(h[[c for c in ["accuracy", "val_accuracy"] if c in h.columns]]); st.subheader("Loss curves"); st.line_chart(h[[c for c in ["loss", "val_loss"] if c in h.columns]])
        except Exception as e: st.error(f"Training gagal: {e}")

elif page == "Evaluation":
    st.title("📊 Evaluation")
    if "model" not in st.session_state or "val_df" not in st.session_state:
        st.info("Jalankan Training terlebih dahulu. Evaluation menggunakan hold-out validation set dari proses training.")
    else:
        try:
            import tensorflow as tf
            from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
            model=st.session_state["model"]; val_df=st.session_state["val_df"]; size=st.session_state["model_image_size"]
            mapping={c:i for i,c in enumerate(CLASS_ORDER)}
            paths=val_df.path.tolist(); y_true=val_df.label.map(mapping).to_numpy()
            def load_one(path):
                x= tf.io.read_file(path); x=tf.io.decode_image(x, channels=3, expand_animations=False); x.set_shape([None,None,3]); return tf.image.resize(x,(size,size))
            xval=np.stack([load_one(p).numpy() for p in paths], axis=0)
            probs=model.predict(xval, verbose=0); y_pred=np.argmax(probs,axis=1)
            acc=accuracy_score(y_true,y_pred); st.metric("Validation accuracy", f"{acc*100:.2f}%")
            rep=pd.DataFrame(classification_report(y_true,y_pred,labels=[0,1,2],target_names=CLASS_ORDER,output_dict=True,zero_division=0)).T
            st.subheader("Classification report"); st.dataframe(rep,use_container_width=True)
            cm=confusion_matrix(y_true,y_pred,labels=[0,1,2]); fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm); ax.set_xticks(range(3),CLASS_ORDER); ax.set_yticks(range(3),CLASS_ORDER); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            for r in range(3):
                for c in range(3): ax.text(c,r,int(cm[r,c]),ha="center",va="center")
            st.pyplot(fig); st.download_button("Download report CSV", rep.to_csv().encode(), "evaluation_report.csv", "text/csv")
        except Exception as e: st.error(f"Evaluation gagal: {e}")
