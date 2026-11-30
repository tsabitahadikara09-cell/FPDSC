from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image
import cv2

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(page_title="DermaCNN | ISIC 2018", page_icon="🧬", layout="wide")
st.markdown("""
<style>
.stApp {background:#111019;color:#f3efff}
[data-testid="stSidebar"] {background:#191521}
.block-container {padding-top:1.1rem}
h1,h2,h3 {color:#f4efff}
div[data-testid="stMetric"] {background:#211d2b;border:1px solid #393243;padding:12px;border-radius:12px}
</style>
""", unsafe_allow_html=True)


# ============================================================
# MODULE IMPORTS
# ============================================================
from modules.dataset import CLASS_CODES, CLASS_NAMES, load_dataset_index, class_summary
from modules.preprocessing import (
    to_rgb, apply_filter, segment_image, enhance_image,
    hair_removal_steps, grayscale_image, METHOD_DESCRIPTIONS
)

try:
    from modules.training import train_model, MODEL_PATH
    TRAIN_IMPORT_ERROR = None
except Exception as exc:
    train_model = None
    MODEL_PATH = Path("models/dermacnn.keras")
    TRAIN_IMPORT_ERROR = str(exc)

try:
    from modules.evaluation import evaluate_model
    EVAL_IMPORT_ERROR = None
except Exception as exc:
    evaluate_model = None
    EVAL_IMPORT_ERROR = str(exc)


# ============================================================
# DATASET
# ============================================================
@st.cache_data(show_spinner=False)
def get_dataset():
    try:
        data = load_dataset_index()
        if data is None:
            return pd.DataFrame(), "Dataset loader mengembalikan None."
        data = pd.DataFrame(data)
        if data.empty:
            return data, "Dataset kosong atau belum ditemukan."
        required = {"path", "label"}
        if not required.issubset(data.columns):
            return pd.DataFrame(), f"Kolom dataset harus memiliki: {', '.join(required)}"
        data = data[data["label"].isin(CLASS_CODES)].copy()
        if "image_id" not in data.columns:
            data["image_id"] = data["path"].apply(lambda p: Path(str(p)).stem)
        if "class_name" not in data.columns:
            data["class_name"] = data["label"].map(CLASS_NAMES)
        data.reset_index(drop=True, inplace=True)
        return data, None if not data.empty else "Tidak ditemukan gambar berlabel MEL/NV/BKL."
    except Exception as exc:
        return pd.DataFrame(), str(exc)

df, dataset_error = get_dataset()
counts = {c: int((df.label == c).sum()) if not df.empty else 0 for c in CLASS_CODES}


# ============================================================
# HELPERS
# ============================================================
def safe_image(path):
    try:
        return to_rgb(Image.open(path).convert("RGB"))
    except Exception:
        return None

def show_image(img, caption=None):
    if img is not None:
        st.image(img, caption=caption, use_container_width=True)

def draw_contour_rgb(image, mask, color=(255, 0, 0), thickness=2):
    rgb = to_rgb(image).copy()
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    m = (m > 0).astype(np.uint8)
    if m.shape[:2] != rgb.shape[:2]:
        m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, color, thickness)
    return rgb

def masked_rgb(image, mask):
    rgb = to_rgb(image)
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    m = (m > 0).astype(np.uint8)
    if m.shape[:2] != rgb.shape[:2]:
        m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = np.zeros_like(rgb)
    out[m == 1] = rgb[m == 1]
    return out

def plot_distribution(data):
    if data.empty:
        st.info("Dataset tidak tersedia untuk ditampilkan.")
        return
    values = [int((data.label == c).sum()) for c in CLASS_CODES]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(CLASS_CODES, values)
    ax.set_title("Distribusi Kelas Dataset")
    ax.set_ylabel("Jumlah citra")
    ax.grid(axis="y", alpha=0.2)
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

def selected_image(data):
    if data.empty:
        return None, None, None
    ids = data.image_id.astype(str).tolist()
    selected = st.sidebar.selectbox("Pilih gambar", ids)
    row = data[data.image_id.astype(str) == selected].iloc[0]
    image = safe_image(row.path)
    return image, str(row.get("label", "")), selected


# ============================================================
# SIDEBAR
# ============================================================
pages = ["Home", "Dataset", "Filtering", "Segmentation & Masking", "Enhancement", "Hair Removal", "Grayscale", "Training (CNN)", "Evaluation"]
page = st.sidebar.radio("🧬 DermaCNN | Navigasi", pages)
st.sidebar.divider()
st.sidebar.subheader("Dataset")
if dataset_error:
    st.sidebar.warning("Dataset belum terbaca")
    st.sidebar.caption(dataset_error)
else:
    st.sidebar.success(f"{len(df):,} gambar terbaca")
    for c in CLASS_CODES:
        st.sidebar.caption(f"{c}: {counts[c]:,}")
if st.sidebar.button("🔄 Refresh dataset", use_container_width=True):
    get_dataset.clear()
    st.rerun()
st.sidebar.divider()
st.sidebar.radio("Input citra", ["Dataset", "Upload"], key="input_mode")
if st.session_state.input_mode == "Upload":
    uploaded = st.sidebar.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])
    if uploaded:
        try:
            current_image = to_rgb(Image.open(uploaded).convert("RGB"))
            current_label, current_id = "Upload", uploaded.name
        except Exception:
            current_image, current_label, current_id = None, "Upload", uploaded.name
else:
    current_image, current_label, current_id = selected_image(df)

# ============================================================
# HOME
# ============================================================
if page == "Home":
    st.title("🧬 DermaCNN")
    st.subheader("Skin Lesion Image Processing & CNN Classification")
    st.write("Eksplorasi preprocessing citra dermatoskopi dan klasifikasi tiga kelas lesi kulit: MEL, NV, dan BKL.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total gambar", f"{len(df):,}")
    c2.metric("Jumlah kelas", f"{df.label.nunique() if not df.empty else 0}/3")
    c3.metric("Kelas target", "MEL • NV • BKL")
    if dataset_error:
        st.error(dataset_error)
    else:
        st.subheader("Distribusi dataset")
        plot_distribution(df)
        st.subheader("Sampel kelas")
        cols = st.columns(3)
        for col, code in zip(cols, CLASS_CODES):
            subset = df[df.label == code]
            with col:
                st.markdown(f"**{code} — {CLASS_NAMES.get(code, code)}**")
                if not subset.empty:
                    sample = safe_image(subset.iloc[0].path)
                    show_image(sample, subset.iloc[0].image_id)
    st.info("Aplikasi ini untuk eksperimen pengolahan citra dan pembelajaran, bukan diagnosis medis.")

# ============================================================
# DATASET PAGE
# ============================================================
elif page == "Dataset":
    st.title("📁 Dataset Explorer")
    st.caption("ISIC 2018 — kelas MEL, NV, dan BKL")
    if df.empty:
        st.error(dataset_error or "Dataset kosong.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", len(df)); c2.metric("MEL", counts["MEL"]); c3.metric("NV", counts["NV"]); c4.metric("BKL", counts["BKL"])
        plot_distribution(df)
        cols = [c for c in ["image_id", "label", "class_name", "path"] if c in df.columns]
        st.dataframe(df[cols], use_container_width=True, hide_index=True)

# ============================================================
# FILTERING
# ============================================================
elif page == "Filtering":
    st.title("🧹 Filtering")
    st.caption("Pilih jenis filter. Citra filtered dihitung ulang setiap parameter berubah.")
    if current_image is None:
        st.warning("Pilih gambar dari dataset atau upload gambar terlebih dahulu.")
    else:
        method = st.selectbox("Metode filter", ["Mean Filter", "Median Filter", "Gaussian Filter"])
        kernel = st.slider("Kernel size", 3, 15, 5, step=2)
        sigma = st.slider("Sigma Gaussian", 0.1, 3.0, 1.0, 0.1) if method == "Gaussian Filter" else 1.0
        filtered = apply_filter(current_image, filter_type=method, kernel_size=kernel, sigma=sigma)
        c1, c2 = st.columns(2)
        show_image(current_image, f"Original — {current_id}")
        with c2:
            show_image(filtered, f"{method} | Kernel {kernel}")
        st.caption(f"Kelas: {current_label}")

# ============================================================
# SEGMENTATION / MASKING
# ============================================================
elif page == "Segmentation & Masking":
    st.title("✂️ Segmentation & Masking")
    st.caption("Mask putih menunjukkan lesi dan hitam menunjukkan background. Kontur merah ditampilkan pada citra RGB asli.")
    if current_image is None:
        st.warning("Pilih gambar dari dataset atau upload gambar terlebih dahulu.")
    else:
        sensitivity = st.slider("Sensitivity", 35, 80, 60)
        min_area = st.slider("Minimum lesion area", 0.0, 0.04, 0.01, 0.005, format="%.3f")
        smoothing = st.slider("Smoothing", 0, 10, 2)
        # segment_image pada preprocessing terbaru menerima parameter ini sesuai revisi.
        mask, segmented = segment_image(current_image, sensitivity, min_area, smoothing)
        contour = draw_contour_rgb(current_image, mask)
        isolated = masked_rgb(current_image, mask)
        a, b, c = st.columns(3)
        with a: show_image(current_image, f"Original RGB — {current_id}")
        with b: show_image(mask, "Mask — Lesi putih, background hitam")
        with c: show_image(contour, "Kontur lesi merah")
        with st.expander("Tampilkan hasil masking RGB"):
            show_image(isolated, "RGB lesi dengan background hitam")

# ============================================================
# ENHANCEMENT
# ============================================================
elif page == "Enhancement":
    st.title("✨ Enhancement")
    if current_image is None:
        st.warning("Pilih gambar dari dataset atau upload gambar terlebih dahulu.")
    else:
        clip = st.slider("CLAHE clip limit", 0.5, 5.0, 2.0, 0.5)
        tile = st.slider("Tile size", 4, 16, 8, 2)
        enhanced = enhance_image(current_image, clip_limit=clip, tile_size=tile)
        a, b = st.columns(2)
        with a: show_image(current_image, "Original")
        with b: show_image(enhanced, "Enhanced — CLAHE")

# ============================================================
# HAIR REMOVAL
# ============================================================
elif page == "Hair Removal":
    st.title("🪒 Hair Removal")
    st.caption("Deteksi rambut gelap dan rekonstruksi area menggunakan inpainting.")
    if current_image is None:
        st.warning("Pilih gambar dari dataset atau upload gambar terlebih dahulu.")
    else:
        kernel = st.slider("Black-hat kernel", 9, 31, 17, step=2)
        threshold = st.slider("Detection threshold", 1, 40, 10)
        expansion = st.slider("Mask expansion", 0, 7, 2)
        result = hair_removal_steps(current_image, kernel_size=kernel, threshold=threshold, expansion=expansion)
        a, b, c = st.columns(3)
        with a: show_image(result.get("original", current_image), "Original")
        with b: show_image(result.get("mask"), "Hair mask")
        with c: show_image(result.get("hair_removed"), "Hair removed")
        if "hair_percent" in result:
            st.metric("Area mask rambut", f"{result['hair_percent']:.2f}%")

# ============================================================
# GRAYSCALE
# ============================================================
elif page == "Grayscale":
    st.title("⚫ Grayscale")
    if current_image is None:
        st.warning("Pilih gambar dari dataset atau upload gambar terlebih dahulu.")
    else:
        gray = grayscale_image(current_image)
        a, b = st.columns(2)
        with a: show_image(current_image, "Original RGB")
        with b: show_image(gray, "Grayscale")

# ============================================================
# TRAINING
# ============================================================
elif page == "Training (CNN)":
    st.title("🧠 Training CNN")
    if df.empty:
        st.warning(dataset_error or "Dataset belum tersedia.")
    elif train_model is None:
        st.error("Module training gagal di-import."); st.code(TRAIN_IMPORT_ERROR or "Unknown error")
    else:
        st.write("Training CNN untuk klasifikasi MEL, NV, dan BKL.")
        st.dataframe(pd.DataFrame({"Kelas": CLASS_CODES, "Jumlah gambar": [counts[c] for c in CLASS_CODES]}), hide_index=True)
        epochs = st.slider("Epoch", 1, 30, 10)
        batch_size = st.select_slider("Batch size", options=[8, 16, 32], value=16)
        if st.button("🚀 Train CNN", type="primary"):
            try:
                with st.spinner("Training sedang berjalan..."):
                    trained = train_model(df, epochs=epochs, batch_size=batch_size)
                if isinstance(trained, tuple):
                    model = trained[0]
                    history = trained[1] if len(trained) > 1 else None
                    class_order = trained[2] if len(trained) > 2 else CLASS_CODES
                else:
                    model, history, class_order = trained, None, CLASS_CODES
                st.session_state["trained_model"] = model
                st.session_state["class_order"] = class_order
                st.success(f"Training selesai. Model tersimpan di {MODEL_PATH}.")
                if history is not None and hasattr(history, "history"):
                    hist = pd.DataFrame(history.history)
                    ac = [c for c in ["accuracy", "val_accuracy"] if c in hist]
                    lc = [c for c in ["loss", "val_loss"] if c in hist]
                    if ac: st.subheader("Accuracy"); st.line_chart(hist[ac])
                    if lc: st.subheader("Loss"); st.line_chart(hist[lc])
            except Exception as exc:
                st.error(f"Training gagal: {exc}")

# ============================================================
# EVALUATION
# ============================================================
elif page == "Evaluation":
    st.title("📊 Evaluation")
    if evaluate_model is None:
        st.error("Module evaluation gagal di-import."); st.code(EVAL_IMPORT_ERROR or "Unknown error")
    elif not Path(MODEL_PATH).exists() and "trained_model" not in st.session_state:
        st.info("Jalankan Training CNN terlebih dahulu.")
    elif df.empty:
        st.warning(dataset_error or "Dataset belum tersedia.")
    else:
        st.caption("Gunakan test set terpisah untuk evaluasi performa generalisasi pada laporan final.")
        if st.button("📈 Evaluate model", type="primary"):
            try:
                if "trained_model" in st.session_state:
                    model = st.session_state["trained_model"]
                else:
                    import tensorflow as tf
                    model = tf.keras.models.load_model(MODEL_PATH)
                with st.spinner("Evaluasi model..."):
                    results = evaluate_model(model, df)
                if isinstance(results, dict):
                    acc = results.get("accuracy")
                    if acc is not None: st.metric("Accuracy", f"{float(acc):.2%}")
                    report = results.get("report")
                    if report is not None:
                        st.subheader("Classification Report")
                        st.dataframe(pd.DataFrame(report).T if isinstance(report, dict) else report, use_container_width=True)
                    cm = results.get("confusion_matrix")
                    if cm is not None:
                        cm = np.asarray(cm)
                        st.subheader("Confusion Matrix")
                        fig, ax = plt.subplots(figsize=(6, 5))
                        ax.imshow(cm)
                        ax.set_xticks(range(cm.shape[1]), CLASS_CODES[:cm.shape[1]])
                        ax.set_yticks(range(cm.shape[0]), CLASS_CODES[:cm.shape[0]])
                        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
                        for i in range(cm.shape[0]):
                            for j in range(cm.shape[1]):
                                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
                        st.pyplot(fig, clear_figure=True); plt.close(fig)
                    if "report" in results and results["report"] is not None:
                        report_obj = results["report"]
                        report_df = pd.DataFrame(report_obj).T if isinstance(report_obj, dict) else pd.DataFrame(report_obj)
                        st.download_button("Download report CSV", report_df.to_csv().encode("utf-8"), "classification_report.csv", "text/csv")
                else:
                    st.write(results)
            except Exception as exc:
                st.error(f"Evaluation gagal: {exc}")
