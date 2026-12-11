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
from modules.preprocessing.common import to_rgb
from modules.preprocessing.filtering import apply_filter
from modules.preprocessing.segmentation import segment_image
from modules.preprocessing.enhancement import enhance_image
from modules.preprocessing.hair_removal import hair_removal_steps
from modules.preprocessing.grayscale import grayscale_image
from modules.preprocessing import METHOD_DESCRIPTIONS

try:
    from modules.training import (
        train_model, MODEL_PATH, load_isic2018_training_dataset,
        training_class_summary, TRAIN_CLASSES
    )
    TRAIN_IMPORT_ERROR = None
except Exception as exc:
    train_model = None
    load_isic2018_training_dataset = None
    training_class_summary = None
    TRAIN_CLASSES = ["MEL", "NV", "BCC"]
    MODEL_PATH = Path("models/dermacnn_isic2018.keras")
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
        with c1:
            show_image(current_image, f"Original — {current_id}")
        with c2:
            show_image(filtered, f"{method} | Kernel {kernel}")
        st.caption(f"Kelas: {current_label}")

# ============================================================
# SEGMENTATION / MASKING
# ============================================================
elif page == "Segmentation & Masking":
    st.title("✂️ Segmentation & Masking")
    st.caption("Masking otomatis menggunakan Otsu Thresholding. Rambut dideteksi dan dikeluarkan dari mask sebelum hasil segmentasi ditampilkan.")
    if current_image is None:
        st.warning("Pilih gambar dari dataset atau upload gambar terlebih dahulu.")
    else:
        mask, segmented, threshold_value = segment_image(
            current_image, return_threshold=True
        )
        st.markdown(
            f"**Metode Masking:** Otsu Threshold  &nbsp; | &nbsp; "
            f"**Threshold:** {threshold_value}",
            unsafe_allow_html=True
        )
        a, b = st.columns(2, gap="large")
        with a:
            show_image(current_image, f"Original RGB — {current_id}")
        with b:
            show_image(mask, f"Mask Otsu — Threshold: {threshold_value}")
        st.subheader("Segmented Lesion")
        show_image(segmented, "Hasil segmentasi setelah masking")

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
    st.caption("Pelatihan CNN menggunakan ISIC 2018 Ground Truth untuk kelas MEL, NV, dan BCC. Dataset preprocessing MEL/NV/BKL tetap terpisah.")
    if load_isic2018_training_dataset is None or train_model is None:
        st.error("Backend training gagal di-import.")
        st.code(TRAIN_IMPORT_ERROR or "Unknown error")
    else:
        @st.cache_data(show_spinner=False)
        def get_training_dataset():
            return load_isic2018_training_dataset()
        train_df, train_dataset_error = get_training_dataset()
        train_counts = training_class_summary(train_df)
        if train_dataset_error:
            st.warning(train_dataset_error)
            st.info("Struktur folder yang diharapkan: data/ISIC2018/ISIC2018_Task3_Training_GroundTruth.csv dan data/ISIC2018/Training_Input/ berisi seluruh gambar training.")
        if not train_df.empty:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total citra valid", f"{len(train_df):,}")
            c2.metric("MEL", f"{train_counts['MEL']:,}")
            c3.metric("NV", f"{train_counts['NV']:,}")
            c4.metric("BCC", f"{train_counts['BCC']:,}")
            st.subheader("Distribusi kelas ISIC 2018 — Ground Truth")
            dist = pd.DataFrame({"Kelas": TRAIN_CLASSES, "Jumlah gambar": [train_counts[c] for c in TRAIN_CLASSES]})
            st.bar_chart(dist.set_index("Kelas"))
            st.dataframe(dist, use_container_width=True, hide_index=True)
            st.caption("Jumlah dihitung dari baris Ground Truth yang labelnya tepat satu kelas dan file gambarnya benar-benar ditemukan.")
            total = len(train_df)
            n_train = int(total * .70)
            n_val = int(total * .15)
            n_test = total - n_train - n_val
            s1, s2, s3 = st.columns(3)
            s1.metric("Training (70%)", f"{n_train:,}")
            s2.metric("Validation (15%)", f"{n_val:,}")
            s3.metric("Testing (15%)", f"{n_test:,}")
            st.divider()
            st.subheader("Konfigurasi Training")
            x1, x2, x3 = st.columns(3)
            with x1:
                epochs = st.slider("Epoch", 1, 50, 10)
            with x2:
                batch_size = st.select_slider("Batch size", options=[8, 16, 32], value=16)
            with x3:
                img_size = st.select_slider("Ukuran gambar", options=[96, 128, 160, 224], value=128)
            st.caption("Arsitektur CNN tetap mengikuti model pada project ZIP awal (Conv2D 32–64–128, Dense 128, Dropout 0.35). Class weighting digunakan untuk membantu ketidakseimbangan kelas.")
            progress_bar = st.progress(0)
            status_text = st.empty()
            if st.button("🚀 Mulai Training CNN", type="primary", use_container_width=True):
                def update_progress(stage, current, total_steps, logs=None):
                    if stage == "epoch":
                        progress_bar.progress(min(float(current) / max(total_steps, 1), 1.0))
                        suffix = ""
                        if logs:
                            suffix = f" | loss: {logs.get('loss', 0):.4f} | val_loss: {logs.get('val_loss', 0):.4f}"
                        status_text.write(f"Epoch {current}/{total_steps}{suffix}")
                try:
                    with st.spinner("Training berjalan. Proses dapat memerlukan waktu sesuai ukuran dataset dan resource server..."):
                        result = train_model(train_df, epochs=epochs, batch_size=batch_size, img_size=img_size, progress=update_progress)
                    st.session_state["training_result"] = result
                    st.session_state["training_class_order"] = result["class_codes"]
                    progress_bar.progress(1.0)
                    status_text.success("Training selesai.")
                    st.success(f"Model terbaik tersimpan: {result['model_path']}")
                    st.metric("Test accuracy (ringkasan awal)", f"{result['test_accuracy']:.2%}")
                    history_df = pd.DataFrame(result["history"])
                    if {"accuracy", "val_accuracy"}.issubset(history_df.columns):
                        st.subheader("Training & Validation Accuracy")
                        st.line_chart(history_df[["accuracy", "val_accuracy"]])
                    if {"loss", "val_loss"}.issubset(history_df.columns):
                        st.subheader("Training & Validation Loss")
                        st.line_chart(history_df[["loss", "val_loss"]])
                    st.info("Hasil test set disimpan pada sesi ini. Buka menu Evaluation untuk melihat confusion matrix dan metrik lengkap.")
                except Exception as exc:
                    st.error(f"Training gagal: {exc}")
        else:
            st.info("Dataset ISIC 2018 MEL/NV/BCC belum siap. Preprocessing tetap dapat digunakan dengan dataset contoh yang sudah ada.")

# ============================================================
# EVALUATION
# ============================================================
elif page == "Evaluation":
    st.title("📊 Evaluation")
    st.caption("Evaluasi model CNN pada test set terpisah (15%) dari dataset ISIC 2018 MEL, NV, dan BCC.")
    if evaluate_model is None:
        st.error("Module evaluation gagal di-import.")
        st.code(EVAL_IMPORT_ERROR or "Unknown error")
    elif "training_result" not in st.session_state:
        st.info("Belum ada hasil training pada sesi ini. Muat dataset ISIC 2018 dan jalankan Training CNN terlebih dahulu.")
    else:
        if st.button("📈 Tampilkan hasil evaluasi", type="primary"):
            try:
                with st.spinner("Menghitung metrik pada test set..."):
                    results = evaluate_model(st.session_state["training_result"])
                st.session_state["evaluation_result"] = results
            except Exception as exc:
                st.error(f"Evaluasi gagal: {exc}")
        results = st.session_state.get("evaluation_result")
        if results:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{results['accuracy']:.2%}")
            m2.metric("Macro Precision", f"{results['precision']:.2%}")
            m3.metric("Macro Recall", f"{results['recall']:.2%}")
            m4.metric("Macro F1-score", f"{results['f1']:.2%}")
            st.subheader("Confusion Matrix")
            cm = np.asarray(results["confusion_matrix"])
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(cm, cmap="Purples")
            ax.set_xticks(range(len(results["class_names"])), results["class_names"])
            ax.set_yticks(range(len(results["class_names"])), results["class_names"])
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center")
            fig.colorbar(im, ax=ax)
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
            st.subheader("Classification Report")
            report_df = results["report"]
            st.dataframe(report_df, use_container_width=True)
            st.download_button("Download classification report CSV", report_df.to_csv().encode("utf-8"), "dermacnn_classification_report.csv", "text/csv")
            if results.get("roc_auc_macro") is not None:
                st.metric("Macro ROC-AUC (One-vs-Rest)", f"{results['roc_auc_macro']:.4f}")
                curves = results.get("roc_curves", {})
                if curves:
                    st.subheader("ROC Curve — One-vs-Rest")
                    fig, ax = plt.subplots(figsize=(7, 5))
                    for class_name, curve in curves.items():
                        ax.plot(curve["fpr"], curve["tpr"], label=class_name)
                    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
                    ax.set_xlabel("False Positive Rate")
                    ax.set_ylabel("True Positive Rate")
                    ax.legend()
                    ax.grid(alpha=.2)
                    st.pyplot(fig, clear_figure=True)
                    plt.close(fig)
            split = st.session_state["training_result"].get("split", {})
            st.caption(f"Test set: {split.get('test', 0):,} citra | Model: {MODEL_PATH.name}")
