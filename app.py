from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


from modules.dataset import CLASSES, CLASS_NAMES, DATASET_DIR, load_dataset_index, class_summary, sample_image
from modules.preprocessing import (to_rgb, apply_filter, segment_image, draw_lesion_contour,
                                  enhance_image, hair_removal_steps, grayscale_image,
                                  METHOD_DESCRIPTIONS)
from modules.training import train_model, MODEL_PATH, CLASS_ORDER
from modules.evaluation import evaluate_model



st.set_page_config(page_title="DermaCNN | ISIC 2018", page_icon="🧬", layout="wide")
st.markdown("""<style>
.stApp {background:#111019;color:#f3efff}
[data-testid='stSidebar'] {background:#191521}
.block-container {padding-top:1.25rem}
.metric-card {background:#211d2b;border:1px solid #393243;padding:16px;border-radius:14px}
h1,h2,h3 {color:#f4efff}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_dataset():
    return load_dataset_index()


df, dataset_error = get_dataset()
counts = class_summary(df)



def show_img(image, caption=None):
    if image is not None:
        st.image(image, caption=caption, use_container_width=True)


def draw_distribution(data):
    summary = class_summary(data)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(list(summary.keys()), list(summary.values()))
    ax.set_ylabel("Jumlah gambar")
    ax.set_title("Distribusi kelas")
    ax.grid(axis="y", alpha=0.2)
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)



def sidebar():
    st.sidebar.markdown("# 🧬 DermaCNN")
    st.sidebar.caption("Skin Lesion Classification | ISIC 2018")
    pages = ["Home", "Dataset", "Filtering", "Segmentation & Masking", "Enhancement", "Hair Removal", "Grayscale", "Training (CNN)", "Evaluation"]
    page = st.sidebar.radio("Navigasi", pages)
    st.sidebar.divider()
    st.sidebar.markdown("### Dataset Status")
    if df.empty:
        st.sidebar.warning("Dataset belum terbaca")
        if dataset_error:
            st.sidebar.caption(dataset_error)
    else:
        st.sidebar.success(f"Dataset terbaca: {len(df):,} gambar")
        st.sidebar.caption(f"Kelas terdeteksi: {df.label.nunique()} / 3")
        for c in CLASSES:
            st.sidebar.caption(f"{c}: {counts[c]:,}")
    if st.sidebar.button("🔄 Refresh Dataset", use_container_width=True):
        get_dataset.clear()
        st.rerun()
    st.sidebar.divider()
    st.sidebar.caption("DermaCNN | Biomedical Deep Learning Project")
    st.sidebar.caption("ISIC 2018 • MEL • NV • BKL")
    return page


page = sidebar()

if not df.empty:
    selected_id = st.sidebar.selectbox("Pilih gambar", df.image_id.tolist(), key="image_select")
    row = df.loc[df.image_id == selected_id].iloc[0]
    selected_label = row.label
    selected_path = row.path
    try:
        original = to_rgb(Image.open(selected_path))
    except Exception:
        original = None
else:
    selected_id = selected_label = selected_path = original = None


# ---------------- HOME ----------------
if page == "Home":
    st.title("🧬 DermaCNN")
    st.subheader("Skin Lesion Classification — ISIC 2018")
    st.write("Eksplorasi preprocessing citra lesi kulit dan klasifikasi CNN untuk tiga kelas target: **MEL, NV, dan BKL**.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total gambar berlabel", f"{len(df):,}")
    c2.metric("Kelas terdeteksi", f"{df.label.nunique() if not df.empty else 0}/3")
    c3.metric("Kelas target", "MEL • NV • BKL")
    if not df.empty:
        st.markdown("### Distribusi Dataset")
        draw_distribution(df)
        st.markdown("### Sampel Citra")
        cols = st.columns(3)
        for col, cls in zip(cols, CLASSES):
            image, image_id = sample_image(df, cls)
            with col:
                st.markdown(f"**{cls} — {CLASS_NAMES[cls]}**")
                show_img(image, image_id)
    else:
        st.warning(dataset_error or "Dataset belum terbaca.")
    st.info("Catatan: hasil preprocessing dan klasifikasi pada aplikasi ini bersifat eksperimen, bukan diagnosis medis.")


# ---------------- DATASET ----------------
elif page == "Dataset":
    st.title("📁 Dataset Explorer")
    st.caption("Dataset dibaca otomatis dari folder dataset.")
    if df.empty:
        st.warning(dataset_error or "Dataset belum terbaca.")
        st.code(str(DATASET_DIR))
    else:
        st.success(f"{len(df):,} gambar valid dengan label target berhasil dibaca.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total", len(df))
        c2.metric("MEL", counts["MEL"])
        c3.metric("NV", counts["NV"])
        c4.metric("BKL", counts["BKL"])
        draw_distribution(df)
        st.dataframe(df[["image_id", "label"]], use_container_width=True, hide_index=True)
        st.markdown("### Sampel per kelas")
        cols = st.columns(3)
        for col, cls in zip(cols, CLASSES):
            image, iid = sample_image(df, cls)
            with col:
                st.markdown(f"**{cls}**")
                show_img(image, iid)

# ---------------- FILTERING ----------------
elif page == "Filtering":
    st.title("🧹 Filtering")
    if original is None:
        st.warning("Dataset belum terbaca atau gambar belum dapat dibuka.")
    else:
        st.caption(METHOD_DESCRIPTIONS["Filtering"])
        method = st.selectbox("Metode filter", ["Mean Filter", "Median Filter", "Gaussian Filter"])
        kernel = st.slider("Kernel size", min_value=3, max_value=15, value=5, step=2)
        filtered = apply_filter(original, method, kernel)
        c1, c2 = st.columns(2)
        c1.image(original, caption=f"Original • {selected_id}", use_container_width=True)
        c2.image(filtered, caption=f"{method} • kernel {kernel}", use_container_width=True)
        st.caption(f"Label: {selected_label}")

# ---------------- SEGMENTATION ----------------
elif page == "Segmentation & Masking":
    st.title("🔬 Segmentation & Masking")
    st.caption("Mask menggunakan Otsu. Segmentasi menampilkan citra RGB asli dengan kontur lesi merah.")
    if original is None:
        st.warning("Dataset belum terbaca atau gambar belum dapat dibuka.")
    else:
        exclude_hair = st.checkbox("Kurangi pengaruh rambut sebelum segmentasi", value=True)
        mask, segmented = segment_image(original, exclude_hair=exclude_hair)
        contour_view = draw_lesion_contour(original, mask, color=(255, 0, 0), thickness=2)
        c1, c2, c3 = st.columns(3)
        c1.image(original, caption=f"Original • {selected_id}", use_container_width=True)
        c2.image(mask, caption="Mask Otsu • Lesi putih, background hitam", use_container_width=True)
        c3.image(contour_view, caption="Segmentasi • RGB + kontur merah", use_container_width=True)
        st.markdown("### Lesi terisolasi")
        st.image(segmented, caption="Area lesi berdasarkan mask", use_container_width=True)
        st.caption("Hasil Otsu merupakan segmentasi berbasis intensitas dan perlu pemeriksaan visual; batas lesi tidak selalu terdeteksi sempurna.")

# ---------------- ENHANCEMENT ----------------
elif page == "Enhancement":
    st.title("✨ Enhancement")
    if original is None:
        st.warning("Dataset belum terbaca.")
    else:
        clip = st.slider("CLAHE clip limit", 0.5, 5.0, 2.0, 0.5)
        tile = st.slider("Tile size", 4, 16, 8, 2)
        result = enhance_image(original, clip_limit=clip, tile_size=tile)
        c1, c2 = st.columns(2)
        c1.image(original, caption="Original", use_container_width=True)
        c2.image(result, caption="CLAHE Enhanced", use_container_width=True)

# ---------------- HAIR REMOVAL ----------------
elif page == "Hair Removal":
    st.title("🪮 Hair Removal")
    if original is None:
        st.warning("Dataset belum terbaca.")
    else:
        kernel = st.slider("Black-Hat kernel", 9, 31, 17, 2)
        threshold = st.slider("Threshold rambut", 1, 40, 12)
        radius = st.slider("Inpainting radius", 1, 7, 3)
        result = hair_removal_steps(original, kernel, threshold, radius)
        c1, c2, c3 = st.columns(3)
        c1.image(result["original"], caption="Original", use_container_width=True)
        c2.image(result["blackhat"], caption="Black-Hat", use_container_width=True)
        c3.image(result["mask"], caption="Hair Mask", use_container_width=True)
        st.image(result["hair_removed"], caption="Hair Removed", use_container_width=True)
        st.metric("Area mask rambut", f"{result['hair_percent']:.2f}%")

# ---------------- GRAYSCALE ----------------
elif page == "Grayscale":
    st.title("⚫ Grayscale")
    if original is None:
        st.warning("Dataset belum terbaca.")
    else:
        gray = grayscale_image(original)
        c1, c2 = st.columns(2)
        c1.image(original, caption="Original RGB", use_container_width=True)
        c2.image(gray, caption="Grayscale", use_container_width=True)

# ---------------- TRAINING ----------------
elif page == "Training (CNN)":
    st.title("🧠 Training CNN")
    if df.empty:
        st.warning("Dataset belum terbaca.")
    else:
        st.write("Model CNN sederhana untuk eksperimen klasifikasi tiga kelas.")
        st.warning("Training/evaluasi tidak valid untuk generalisasi jika jumlah data masih sangat sedikit. Tambahkan dataset yang cukup dan seimbang terlebih dahulu.")
        st.write("Distribusi saat ini:")
        st.dataframe(pd.DataFrame({"Kelas": CLASSES, "Jumlah": [counts[c] for c in CLASSES]}), hide_index=True)
        epochs = st.slider("Epoch", 1, 30, 10)
        batch_size = st.select_slider("Batch size", options=[8, 16, 32], value=16)
        if st.button("🚀 Train CNN", type="primary"):
            try:
                with st.spinner("Training CNN berlangsung..."):
                    model, history, class_order = train_model(df, epochs=epochs, batch_size=batch_size)
                st.success(f"Training selesai. Model tersimpan di {MODEL_PATH}")
                hist = pd.DataFrame(history.history)
                st.line_chart(hist[[c for c in ["accuracy", "val_accuracy"] if c in hist.columns]])
                st.line_chart(hist[[c for c in ["loss", "val_loss"] if c in hist.columns]])
            except Exception as e:
                st.error(f"Training gagal: {e}")

# ---------------- EVALUATION ----------------
elif page == "Evaluation":
    st.title("📊 Evaluation")
    if not MODEL_PATH.exists():
        st.warning("Model belum tersedia. Jalankan Training CNN terlebih dahulu.")
    elif df.empty:
        st.warning("Dataset belum terbaca.")
    else:
        st.warning("Evaluasi pada data yang sama dengan training bukan evaluasi generalisasi. Gunakan test set terpisah untuk laporan final.")
        if st.button("📈 Evaluate Model"):
            try:
                import tensorflow as tf
                model = tf.keras.models.load_model(MODEL_PATH)
                with st.spinner("Evaluasi model..."):
                    results = evaluate_model(model, df)
                st.metric("Accuracy", f"{results['accuracy']:.2%}")
                cm = results["confusion_matrix"]
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.imshow(cm)
                ax.set_xticks(range(len(CLASSES)), CLASSES)
                ax.set_yticks(range(len(CLASSES)), CLASSES)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                ax.set_title("Confusion Matrix")
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
                st.pyplot(fig, clear_figure=True)
                plt.close(fig)
                st.dataframe(pd.DataFrame(results["report"]).T, use_container_width=True)
            except Exception as e:
                st.error(f"Evaluasi gagal: {e}")
