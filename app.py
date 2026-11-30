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


def filter_image(img, method, kernel=5, sigma=1.0):
    arr = rgb(img)
    if cv2 is None:
        return arr
    k = odd(kernel)
    if method == "Mean":
        return cv2.blur(arr, (k, k))
    if method == "Median":
        return cv2.medianBlur(arr, k)
    if method == "Gaussian":
        return cv2.GaussianBlur(arr, (k, k), float(sigma))
    if method == "Bilateral":
        return cv2.bilateralFilter(arr, k, 60, 60)
    return arr


# --------------------------- Lesion segmentation ---------------------------
def _hair_mask_for_segmentation(arr, kernel_size=17, threshold=10):
    """Detect thin dark hair lines for exclusion from the lesion mask."""
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    k = odd(kernel_size)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    raw = cv2.threshold(blackhat, int(threshold), 255, cv2.THRESH_BINARY)[1]
    # Keep elongated components only; reject blobs/texture.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    keep = np.zeros_like(raw)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        length = max(cw, ch); width = max(1, min(cw, ch))
        ratio = length / width
        if length >= max(10, int(min(arr.shape[:2]) * 0.025)) and ratio >= 2.3 and area <= length * 7:
            keep[labels == i] = 255
    return cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), 1)


def segmentation(img, sensitivity=55, min_area_ratio=0.006, smooth=3):
    """Classical lesion mask. Returns binary mask, red-contour overlay, masked RGB."""
    arr = rgb(img)
    h, w = arr.shape[:2]
    if cv2 is None:
        return np.zeros((h, w), np.uint8), arr.copy(), arr.copy()
    scale = min(1.0, 600.0 / max(h, w))
    small = cv2.resize(arr, (max(1, int(w*scale)), max(1, int(h*scale))), interpolation=cv2.INTER_AREA) if scale < 1 else arr.copy()
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    # Local contrast + color contrast; sensitivity adjusts how much faint lesion is included.
    L_blur = cv2.GaussianBlur(L, (7, 7), 0)
    local_dark = cv2.subtract(L_blur, L)
    dark_cut = np.percentile(L, np.clip(78 - sensitivity * 0.35, 45, 75))
    dark_candidate = L < dark_cut
    chroma = np.sqrt((A.astype(np.float32)-np.median(A))**2 + (B.astype(np.float32)-np.median(B))**2)
    chroma_candidate = chroma > np.percentile(chroma, np.clip(82 - sensitivity * 0.2, 65, 85))
    local_candidate = local_dark > np.percentile(local_dark, np.clip(92 - sensitivity * 0.25, 70, 90))
    candidate = ((dark_candidate & (chroma_candidate | local_candidate)) | (chroma_candidate & local_candidate)).astype(np.uint8) * 255
    # Avoid camera border/vignette being mistaken as lesion.
    border = max(2, int(min(sh, sw) * 0.012))
    candidate[:border] = 0; candidate[-border:] = 0; candidate[:, :border] = 0; candidate[:, -border:] = 0
    hair = _hair_mask_for_segmentation(small, max(9, int(min(sh, sw)*0.045)), 9)
    candidate = cv2.bitwise_and(candidate, cv2.bitwise_not(hair))
    close_size = odd(min(sh, sw) * (0.025 + (sensitivity/100)*0.015), 5)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(close_size,close_size)), iterations=2)
    open_size = odd(max(3, min(sh,sw)*0.008),3)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(open_size,open_size)), iterations=1)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(candidate, 8)
    center=np.array([sw/2, sh/2]); diag=max(1.0,float(np.hypot(sw,sh)))
    candidates=[]
    for i in range(1,n):
        x,y,cw,ch,area=stats[i]
        if area < max(20,int(min_area_ratio*sh*sw)): continue
        elong=max(cw,ch)/max(1,min(cw,ch))
        if elong > 10 and area/max(1,max(cw,ch)) < 5: continue
        dist=np.linalg.norm(centers[i]-center)/diag
        # Favor lesion-sized regions without making center position mandatory.
        score=area*(1-min(float(dist),0.9)*0.25)/(1+max(0,elong-5)*0.04)
        candidates.append((i,score))
    mask_small=np.zeros((sh,sw),np.uint8)
    if candidates:
        candidates.sort(key=lambda z:z[1],reverse=True)
        mask_small[labels==candidates[0][0]]=255
        # Fill small gaps, gently expand to capture faint lesion margins.
        ref=max(3, odd(min(sh,sw)*0.012))
        mask_small=cv2.morphologyEx(mask_small,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(ref,ref)),iterations=2)
        if smooth > 0:
            sk=odd(2*smooth+1)
            mask_small=cv2.GaussianBlur(mask_small,(sk,sk),0)
            mask_small=cv2.threshold(mask_small,110,255,cv2.THRESH_BINARY)[1]
        mask_small=_fill_mask_holes(mask_small)
    mask=cv2.resize(mask_small,(w,h),interpolation=cv2.INTER_NEAREST) if scale<1 else mask_small
    overlay=arr.copy()
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if contours: cv2.drawContours(overlay,contours,-1,(255,0,0),max(2,int(min(h,w)/250)))
    masked=cv2.bitwise_and(arr,arr,mask=mask)
    return mask,overlay,masked


def _fill_mask_holes(mask):
    padded=cv2.copyMakeBorder(mask,1,1,1,1,cv2.BORDER_CONSTANT,value=0)
    inv=cv2.bitwise_not(padded); flood=np.zeros((inv.shape[0]+2,inv.shape[1]+2),np.uint8)
    cv2.floodFill(inv,flood,(0,0),0)
    return cv2.bitwise_or(padded,inv)[1:-1,1:-1]


def hair_removal(img, kernel_size=17, threshold=10, expansion=2, inpaint_radius=4):
    """Detect dark hair using multi-direction black-hat and reconstruct via inpainting."""
    arr=rgb(img)
    if cv2 is None: return arr,np.zeros(arr.shape[:2],np.uint8)
    gray=cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY)
    k=odd(kernel_size)
    blackhat=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_RECT,(k,k)))
    # Directional line kernels help detect thin hairs that are missed by a square black-hat.
    directional=np.zeros_like(gray)
    for angle in (0,30,45,60,90,120,135,150):
        line=np.zeros((k,k),np.uint8)
        cv2.line(line,(k//2,0),(k//2,k-1),1,1)
        M=cv2.getRotationMatrix2D((k//2,k//2),angle,1.0)
        line=cv2.warpAffine(line,M,(k,k),flags=cv2.INTER_NEAREST)
        response=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,line)
        directional=cv2.max(directional,response)
    response=cv2.max(blackhat,directional)
    threshold_value=max(1,int(threshold))
    raw=cv2.threshold(response,threshold_value,255,cv2.THRESH_BINARY)[1]
    # Clean isolated specks but keep elongated lines.
    n,labels,stats,_=cv2.connectedComponentsWithStats(raw,8)
    mask=np.zeros_like(raw)
    for i in range(1,n):
        x,y,cw,ch,area=stats[i]
        length=max(cw,ch); width=max(1,min(cw,ch)); ratio=length/width
        if length>=max(8,int(0.018*max(arr.shape[:2]))) and ratio>=1.8 and area<=length*12:
            mask[labels==i]=255
    ex=max(1,int(expansion))
    if ex>0: mask=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*ex+1,2*ex+1)),iterations=1)
    removed=cv2.inpaint(arr,mask,int(inpaint_radius),cv2.INPAINT_TELEA)
    return removed,mask


def enhance(img, clip=2.0, grid=8):
    arr = rgb(img)
    if cv2 is None: return arr
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB); l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(grid), int(grid)))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2RGB)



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
    st.caption("Pilih metode, lalu hasil citra akan dihitung ulang setiap kali parameter berubah.")
    if image is None: st.warning("Pilih gambar atau upload citra terlebih dahulu.")
    else:
        method = st.selectbox("Metode Filter", ["Mean", "Median", "Gaussian", "Bilateral"], key="filter_method")
        col_a, col_b = st.columns([2, 1])
        with col_a: kernel = st.slider("Kernel Size", 3, 15, 5, step=2, key="filter_kernel")
        with col_b: sigma = st.slider("Sigma (Gaussian)", 0.1, 3.0, 1.0, 0.1, key="filter_sigma")
        out = filter_image(image, method, kernel, sigma)
        diff = cv2.absdiff(rgb(image), rgb(out)) if cv2 is not None else np.abs(rgb(image).astype(np.int16)-rgb(out).astype(np.int16)).astype(np.uint8)
        c1,c2,c3=st.columns(3)
        c1.image(image, caption="Original", use_container_width=True)
        c2.image(out, caption=f"Filtered — {method}", use_container_width=True)
        c3.image(diff, caption="Difference", use_container_width=True)
        st.caption(f"Metode aktif: {method} | Kernel: {kernel} | Sigma: {sigma:.1f}")

elif page == "Segmentation & Masking":
    st.title("✂️ Segmentation & Masking")
    st.caption("Mask putih menunjukkan lesi, hitam menunjukkan background. Kontur merah ditampilkan pada RGB asli.")
    if image is None: st.warning("Pilih gambar atau upload citra terlebih dahulu.")
    else:
        col_a,col_b,col_c=st.columns(3)
        with col_a: sens=st.slider("Sensitivity", 35, 80, 60, 5, key="seg_sensitivity")
        with col_b: min_area=st.slider("Minimum lesion area", 0.002, 0.04, 0.006, 0.002, key="seg_area")
        with col_c: smooth=st.slider("Smoothing", 0, 5, 2, 1, key="seg_smooth")
        mask, contour, masked = segmentation(image, sens, min_area, smooth)
        c1,c2,c3=st.columns(3)
        c1.image(image, caption="Original RGB", use_container_width=True)
        c2.image(mask, caption="Mask (white = lesion)", use_container_width=True)
        c3.image(contour, caption="Segmented (red contour)", use_container_width=True)
        with st.expander("Tampilkan hasil masking RGB"):
            st.image(masked, caption="RGB di luar mask dihilangkan", use_container_width=True)

elif page == "Enhancement":
    st.title("✨ Enhancement")
    if image is None: st.warning("Pilih gambar atau upload citra terlebih dahulu.")
    else:
        clip=st.slider("CLAHE clip limit", 1.0, 5.0, 2.0, .5); grid=st.slider("Grid size", 2, 16, 8); out=enhance(image, clip, grid); c1,c2=st.columns(2); c1.image(image, caption="Original", use_container_width=True); c2.image(out, caption="Enhanced CLAHE", use_container_width=True)

elif page == "Hair Removal":
    st.title("🪒 Hair Removal")
    st.caption("Deteksi rambut tipis dan gelap, lalu rekonstruksi area menggunakan inpainting.")
    if image is None: st.warning("Pilih gambar atau upload citra terlebih dahulu.")
    else:
        col_a,col_b,col_c=st.columns(3)
        with col_a: k=st.slider("Black-hat kernel", 7, 31, 17, step=2, key="hair_kernel")
        with col_b: t=st.slider("Detection threshold", 1, 40, 10, key="hair_threshold")
        with col_c: expansion=st.slider("Mask expansion", 1, 5, 2, key="hair_expansion")
        out,mask=hair_removal(image,k,t,expansion,4)
        c1,c2,c3=st.columns(3)
        c1.image(image, caption="Original", use_container_width=True)
        c2.image(mask, caption="Hair mask", use_container_width=True)
        c3.image(out, caption="Hair removed", use_container_width=True)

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
