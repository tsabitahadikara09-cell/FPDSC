
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(
    page_title="DermaCNN | ISIC 2018",
    page_icon="🧬",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #111019;
    color: #f3efff;
}
[data-testid="stSidebar"] {
    background-color: #191521;
}
.block-container {
    padding-top: 1.2rem;
}
h1, h2, h3 {
    color: #f4efff;
}
div[data-testid="stMetric"] {
    background: #211d2b;
    border: 1px solid #393243;
    padding: 12px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# IMPORT MODULE - COMPATIBLE WITH CURRENT FILES
# ============================================================

try:
    from modules.dataset import (
        CLASS_CODES,
        CLASS_NAMES,
        load_dataset_index,
        class_summary,
        sample_for_class,
        sample_image,
    )
except ImportError:
    try:
        from modules.dataset import (
            CLASS_CODES,
            CLASS_NAMES,
            load_dataset_index,
            class_summary,
            sample_for_class,
        )
        sample_image = None
    except Exception as e:
        CLASS_CODES = ["MEL", "NV", "BKL"]
        CLASS_NAMES = {
            "MEL": "Melanoma",
            "NV": "Melanocytic Nevus",
            "BKL": "Benign Keratosis-like Lesion",
        }
        load_dataset_index = None
        class_summary = None
        sample_for_class = None
        sample_image = None
        DATASET_IMPORT_ERROR = str(e)
else:
    DATASET_IMPORT_ERROR = None


try:
    from modules.preprocessing import (
        to_rgb,
        apply_filter,
        segment_image,
        enhance_image,
        hair_removal_steps,
        grayscale_image,
        METHOD_DESCRIPTIONS,
        preprocess_image,
    )
except ImportError:
    from modules.preprocessing import (
        to_rgb,
        apply_filter,
        segment_image,
        enhance_image,
        hair_removal_steps,
        grayscale_image,
        METHOD_DESCRIPTIONS,
    )
    preprocess_image = None


try:
    from modules.training import train_model, MODEL_PATH, CLASS_ORDER
except Exception as e:
    train_model = None
    MODEL_PATH = Path("models/dermacnn.keras")
    CLASS_ORDER = CLASS_CODES
    TRAINING_IMPORT_ERROR = str(e)
else:
    TRAINING_IMPORT_ERROR = None


try:
    from modules.evaluation import evaluate_model
except Exception as e:
    evaluate_model = None
    EVALUATION_IMPORT_ERROR = str(e)
else:
    EVALUATION_IMPORT_ERROR = None


# ============================================================
# DATASET
# ============================================================

@st.cache_data(show_spinner=False)
def get_dataset():
    if load_dataset_index is None:
        return pd.DataFrame(), "Import module dataset gagal."

    try:
        data = load_dataset_index()

        if data is None:
            return pd.DataFrame(), "Dataset menghasilkan nilai kosong."

        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame(data)

        if data.empty:
            return data, "Dataset tidak berisi gambar."

        return data, None

    except Exception as e:
        return pd.DataFrame(), str(e)


df, dataset_error = get_dataset()


def get_counts(data):
    result = {}

    for code in CLASS_CODES:
        if data is None or data.empty or "label" not in data.columns:
            result[code] = 0
        else:
            result[code] = int((data["label"] == code).sum())

    return result


counts = get_counts(df)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def show_image(image, caption=None):
    if image is not None:
        st.image(
            image,
            caption=caption,
            use_container_width=True
        )


def safe_image(path):
    try:
        return to_rgb(Image.open(path))
    except Exception:
        return None


def get_sample(data, code):
    """
    Mengambil gambar sampel berdasarkan kelas.
    Menyesuaikan dengan fungsi sample_for_class pada dataset.py.
    """

    if data is None or data.empty:
        return None, None

    # Fungsi utama pada dataset.py terbaru
    if sample_for_class is not None:
        try:
            image, image_id = sample_for_class(data, code)
            if image is not None:
                return to_rgb(image), image_id
        except Exception:
            pass

    # Alternatif jika sample_image tersedia
    if sample_image is not None:
        try:
            subset = data[data["label"] == code]

            for _, row in subset.iterrows():
                image = sample_image(row["path"])

                if image is not None:
                    return to_rgb(image), row["image_id"]

        except Exception:
            pass

    # Fallback manual
    try:
        subset = data[data["label"] == code]

        for _, row in subset.iterrows():
            image = safe_image(row["path'])

            if image is not None:
                return image, row["image_id"]

    except Exception:
        pass

    return None, None


def draw_distribution(data):
    if data is None or data.empty:
        st.warning("Dataset tidak tersedia.")
        return

    counts_local = get_counts(data)

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        list(counts_local.keys()),
        list(counts_local.values())
    )

    ax.set_title("Distribusi Dataset")
    ax.set_ylabel("Jumlah gambar")
    ax.grid(axis="y", alpha=0.2)

    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def draw_contour_rgb(image, mask, color=(255, 0, 0), thickness=2):
    """
    Menampilkan kontur segmentasi pada citra RGB.
    Tidak mengubah citra menjadi grayscale.
    """

    image = to_rgb(image)
    mask = np.asarray(mask)

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    mask = (mask > 0).astype(np.uint8) * 255

    # Pastikan ukuran mask sama dengan gambar
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = image.copy()

    cv2.drawContours(
        result,
        contours,
        -1,
        color,
        thickness
    )

    return result


def create_black_background(image, mask):
    """
    Lesi ditampilkan dengan warna asli.
    Background dibuat hitam.
    """

    image = to_rgb(image)

    mask = np.asarray(mask)

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    mask = (mask > 0).astype(np.uint8)

    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    result = np.zeros_like(image)
    result[mask == 1] = image[mask == 1]

    return result


# ============================================================
# SIDEBAR
# ============================================================

def sidebar():

    st.sidebar.markdown("# 🧬 DermaCNN")
    st.sidebar.caption("Skin Lesion Classification | ISIC 2018")

    pages = [
        "Home",
        "Dataset",
        "Filtering",
        "Segmentation & Masking",
        "Enhancement",
        "Hair Removal",
        "Grayscale",
        "Training (CNN)",
        "Evaluation",
    ]

    page = st.sidebar.radio(
        "Navigasi",
        pages
    )

    st.sidebar.divider()

    st.sidebar.markdown("### Dataset Status")

    if df.empty:
        st.sidebar.warning("Dataset belum terbaca")

        if dataset_error:
            st.sidebar.caption(dataset_error)

    else:
        st.sidebar.success(
            f"Dataset terbaca: {len(df):,} gambar"
        )

        st.sidebar.caption(
            f"Kelas terdeteksi: {df['label'].nunique()} / 3"
        )

        for code in CLASS_CODES:
            st.sidebar.caption(
                f"{code}: {counts[code]:,}"
            )

    if st.sidebar.button(
        "🔄 Refresh Dataset",
        use_container_width=True
    ):
        get_dataset.clear()
        st.rerun()

    st.sidebar.divider()

    st.sidebar.caption("DermaCNN | Biomedical Deep Learning")
    st.sidebar.caption("ISIC 2018 • MEL • NV • BKL")

    return page


page = sidebar()


# ============================================================
# IMAGE SELECTION
# ============================================================

selected_id = None
selected_label = None
selected_path = None
original = None

if not df.empty:

    if "image_id" in df.columns:

        selected_id = st.sidebar.selectbox(
            "Pilih gambar",
            df["image_id"].astype(str).tolist()
        )

        selected_rows = df[
            df["image_id"].astype(str) == selected_id
        ]

        if not selected_rows.empty:

            row = selected_rows.iloc[0]

            selected_label = row.get("label", None)
            selected_path = row.get("path", None)

            if selected_path:
                original = safe_image(selected_path)


# ============================================================
# HOME
# ============================================================

if page == "Home":

    st.title("🧬 DermaCNN")
    st.subheader("Skin Lesion Classification — ISIC 2018")

    st.write(
        "Eksplorasi preprocessing citra lesi kulit dan "
        "klasifikasi CNN untuk tiga kelas target: "
        "**MEL, NV, dan BKL**."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total gambar berlabel",
        f"{len(df):,}"
    )

    c2.metric(
        "Kelas terdeteksi",
        f"{df.label.nunique() if not df.empty else 0}/3"
    )

    c3.metric(
        "Kelas target",
        "MEL • NV • BKL"
    )

    if not df.empty:

        st.markdown("### Distribusi Dataset")
        draw_distribution(df)

        st.markdown("### Sampel Citra")

        cols = st.columns(3)

        for col, cls in zip(cols, CLASS_CODES):

            image, image_id = get_sample(df, cls)

            with col:

                st.markdown(
                    f"**{cls} — {CLASS_NAMES.get(cls, cls)}**"
                )

                show_image(image, image_id)

    else:

        st.error(dataset_error or "Dataset belum terbaca.")

    st.info(
        "Aplikasi ini merupakan eksperimen pengolahan citra dan "
        "deep learning, bukan alat diagnosis medis."
    )


# ============================================================
# DATASET
# ============================================================

elif page == "Dataset":

    st.title("📁 Dataset Explorer")

    st.caption(
        "ISIC 2018 — MEL, NV, dan BKL"
    )

    if df.empty:

        st.warning("Dataset belum terbaca.")
        st.error(dataset_error or "Tidak ditemukan dataset.")

    else:

        st.success(
            f"{len(df):,} gambar valid berhasil dibaca."
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total", len(df))
        c2.metric("MEL", counts["MEL"])
        c3.metric("NV", counts["NV"])
        c4.metric("BKL", counts["BKL"])

        draw_distribution(df)

        st.markdown("### Data Gambar")

        display_columns = [
            c for c in ["image_id", "label", "class_name"]
            if c in df.columns
        ]

        st.dataframe(
            df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Sampel per kelas")

        cols = st.columns(3)

        for col, cls in zip(cols, CLASS_CODES):

            image, iid = get_sample(df, cls)

            with col:

                st.markdown(f"**{cls}**")
                show_image(image, iid)


# ============================================================
# FILTERING
# ============================================================

elif page == "Filtering":

    st.title("🧹 Filtering")

    if original is None:

        st.warning("Dataset belum terbaca atau gambar tidak tersedia.")

    else:

        st.caption(
            METHOD_DESCRIPTIONS.get(
                "Filtering",
                "Mengurangi noise pada citra."
            )
        )

        method = st.selectbox(
            "Metode filter",
            ["Mean Filter", "Median Filter", "Gaussian Filter"]
        )

        kernel = st.slider(
            "Kernel size",
            3, 15, 5, 2
        )

        filtered = apply_filter(
            original,
            method,
            kernel
        )

        c1, c2 = st.columns(2)

        c1.image(
            original,
            caption=f"Original • {selected_id}",
            use_container_width=True
        )

        c2.image(
            filtered,
            caption=f"{method} • Kernel {kernel}",
            use_container_width=True
        )

        st.caption(f"Label gambar: {selected_label}")


# ============================================================
# SEGMENTATION & MASKING
# ============================================================

elif page == "Segmentation & Masking":

    st.title("🔬 Segmentation & Masking")

    st.caption(
        "Mask menunjukkan area lesi putih dengan background hitam. "
        "Segmentasi ditampilkan menggunakan citra RGB asli dan kontur merah."
    )

    if original is None:

        st.warning("Dataset belum terbaca atau gambar tidak tersedia.")

    else:

        # Fungsi segmentasi dari preprocessing.py terbaru
        mask, segmented = segment_image(original)

        # Kontur pada RGB asli
        contour_view = draw_contour_rgb(
            original,
            mask,
            color=(255, 0, 0),
            thickness=2
        )

        # Lesi RGB di atas background hitam
        lesion_only = create_black_background(
            original,
            mask
        )

        c1, c2, c3 = st.columns(3)

        c1.image(
            original,
            caption=f"Original • {selected_id}",
            use_container_width=True
        )

        c2.image(
            mask,
            caption="Mask • Lesi putih, background hitam",
            use_container_width=True
        )

        c3.image(
            contour_view,
            caption="Segmentasi • RGB + kontur merah",
            use_container_width=True
        )

        st.markdown("### Lesi Terisolasi")

        st.image(
            lesion_only,
            caption="Area lesi RGB dengan background hitam",
            use_container_width=True
        )

        st.caption(
            "Segmentasi menggunakan thresholding dan operasi morfologi. "
            "Kontur merah merupakan batas dari mask yang dihasilkan."
        )


# ============================================================
# ENHANCEMENT
# ============================================================

elif page == "Enhancement":

    st.title("✨ Enhancement")

    if original is None:

        st.warning("Dataset belum terbaca.")

    else:

        clip = st.slider(
            "CLAHE clip limit",
            0.5, 5.0, 2.0, 0.5
        )

        tile = st.slider(
            "Tile size",
            4, 16, 8, 2
        )

        result = enhance_image(
            original,
            clip_limit=clip,
            tile_size=tile
        )

        c1, c2 = st.columns(2)

        c1.image(
            original,
            caption="Original",
            use_container_width=True
        )

        c2.image(
            result,
            caption="CLAHE Enhanced",
            use_container_width=True
        )


# ============================================================
# HAIR REMOVAL
# ============================================================

elif page == "Hair Removal":

    st.title("🪮 Hair Removal")

    if original is None:

        st.warning("Dataset belum terbaca.")

    else:

        kernel = st.slider(
            "Black-Hat kernel",
            9, 31, 17, 2
        )

        threshold = st.slider(
            "Threshold rambut",
            1, 40, 12
        )

        radius = st.slider(
            "Inpainting radius",
            1, 7, 3
        )

        result = hair_removal_steps(
            original,
            kernel,
            threshold,
            radius
        )

        c1, c2, c3 = st.columns(3)

        c1.image(
            result["original"],
            caption="Original",
            use_container_width=True
        )

        c2.image(
            result["blackhat"],
            caption="Black-Hat",
            use_container_width=True
        )

        c3.image(
            result["mask"],
            caption="Hair Mask",
            use_container_width=True
        )

        st.markdown("### Hasil Hair Removal")

        st.image(
            result["hair_removed"],
            caption="Hair Removed",
            use_container_width=True
        )

        st.metric(
            "Area mask rambut",
            f"{result['hair_percent']:.2f}%"
        )


# ============================================================
# GRAYSCALE
# ============================================================

elif page == "Grayscale":

    st.title("⚫ Grayscale")

    if original is None:

        st.warning("Dataset belum terbaca.")

    else:

        gray = grayscale_image(original)

        c1, c2 = st.columns(2)

        c1.image(
            original,
            caption="Original RGB",
            use_container_width=True
        )

        c2.image(
            gray,
            caption="Grayscale",
            use_container_width=True
        )


# ============================================================
# TRAINING
# ============================================================

elif page == "Training (CNN)":

    st.title("🧠 Training CNN")

    if df.empty:

        st.warning("Dataset belum terbaca.")

    elif train_model is None:

        st.error("Module training gagal di-import.")
        st.code(TRAINING_IMPORT_ERROR or "Unknown error")

    else:

        st.write(
            "Model CNN sederhana untuk eksperimen klasifikasi "
            "tiga kelas lesi kulit."
        )

        st.warning(
            "Training membutuhkan jumlah data yang cukup. "
            "Dataset yang terlalu sedikit tidak dapat menghasilkan "
            "evaluasi generalisasi yang valid."
        )

        st.dataframe(
            pd.DataFrame({
                "Kelas": CLASS_CODES,
                "Jumlah": [counts[c] for c in CLASS_CODES]
            }),
            hide_index=True
        )

        epochs = st.slider(
            "Epoch",
            1, 30, 10
        )

        batch_size = st.select_slider(
            "Batch size",
            options=[8, 16, 32],
            value=16
        )

        if st.button("🚀 Train CNN", type="primary"):

            try:

                with st.spinner("Training CNN berlangsung..."):

                    model, history, class_order = train_model(
                        df,
                        epochs=epochs,
                        batch_size=batch_size
                    )

                st.success(
                    f"Training selesai. Model tersimpan: {MODEL_PATH}"
                )

                hist = pd.DataFrame(history.history)

                acc_columns = [
                    c for c in ["accuracy", "val_accuracy"]
                    if c in hist.columns
                ]

                loss_columns = [
                    c for c in ["loss", "val_loss"]
                    if c in hist.columns
                ]

                if acc_columns:

                    st.markdown("### Accuracy")

                    st.line_chart(
                        hist[acc_columns]
                    )

                if loss_columns:

                    st.markdown("### Loss")

                    st.line_chart(
                        hist[loss_columns]
                    )

            except Exception as e:

                st.error(f"Training gagal: {e}")


# ============================================================
# EVALUATION
# ============================================================

elif page == "Evaluation":

    st.title("📊 Evaluation")

    if not Path(MODEL_PATH).exists():

        st.warning(
            "Model belum tersedia. Jalankan Training CNN terlebih dahulu."
        )

    elif df.empty:

        st.warning("Dataset belum terbaca.")

    elif evaluate_model is None:

        st.error("Module evaluation gagal di-import.")
        st.code(EVALUATION_IMPORT_ERROR or "Unknown error")

    else:

        st.warning(
            "Evaluasi pada data training bukan evaluasi generalisasi. "
            "Untuk laporan final, gunakan test set terpisah."
        )

        if st.button("📈 Evaluate Model"):

            try:

                import tensorflow as tf

                model = tf.keras.models.load_model(
                    MODEL_PATH
                )

                with st.spinner("Evaluasi model..."):

                    results = evaluate_model(
                        model,
                        df
                    )

                st.metric(
                    "Accuracy",
                    f"{results['accuracy']:.2%}"
                )

                cm = np.asarray(
                    results["confusion_matrix"]
                )

                fig, ax = plt.subplots(figsize=(6, 5))

                ax.imshow(cm)

                ax.set_xticks(
                    range(len(CLASS_CODES)),
                    CLASS_CODES
                )

                ax.set_yticks(
                    range(len(CLASS_CODES)),
                    CLASS_CODES
                )

                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                ax.set_title("Confusion Matrix")

                for i in range(cm.shape[0]):

                    for j in range(cm.shape[1]):

                        ax.text(
                            j,
                            i,
                            str(cm[i, j]),
                            ha="center",
                            va="center"
                        )

                st.pyplot(fig, clear_figure=True)
                plt.close(fig)

                report = results.get("report")

                if report is not None:

                    st.markdown("### Classification Report")

                    st.dataframe(
                        pd.DataFrame(report).T,
                        use_container_width=True
                    )

            except Exception as e:

                st.error(f"Evaluasi gagal: {e}")
