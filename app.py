import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from modules import dataset as ds
from modules.evaluation import evaluate_model
from modules.metadata import build_metadata
from modules.preprocessing import (
    FILTER_TYPES,
    METHOD_DESCRIPTIONS,
    PREPROCESS_PAGES,
    apply_filter,
    enhance_image,
    grayscale_image,
    hair_removal_steps,
    segment_image,
)
from modules.training import MODEL_PATH, train_model

st.set_page_config(page_title="DermaCNN | ISIC 2018", page_icon=":material/biotech:", layout="wide")

CLASS_CODES = ds.CLASS_CODES
PAGES = [
    "Home",
    "Dataset",
    "Segmentation & Masking",
    "Hair Removal",
    "Filtering",
    "Enhancement",
    "Grayscale",
    "Training (CNN)",
    "Evaluation",
    "Metadata Dataset",
]


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Membaca dataset...")
def get_dataset():
    try:
        return ds.load_dataset_index(), None
    except Exception as exc:
        return pd.DataFrame(columns=["image_id", "path", "label", "class_name"]), str(exc)


@st.cache_data(show_spinner="Menyusun metadata...")
def get_metadata():
    return build_metadata()


df, dataset_error = get_dataset()
counts = ds.class_summary(df)


# ------------------------------------------------------------- helpers
def show_image(image, caption):
    if image is not None:
        st.image(image, caption=caption, width="stretch", clamp=True)


def choose_image(key):
    """Pilih gambar dari dataset, atau upload sendiri. Return (PIL image, info dict)."""
    source = "Dataset"
    if df.empty:
        st.info(
            "Gambar dataset belum tersedia di server. Upload satu gambar lesi untuk mencoba."
        )
        source = "Upload"
    else:
        source = st.radio("Sumber gambar", ["Dataset", "Upload"], horizontal=True, key=f"{key}_src")

    if source == "Upload":
        file = st.file_uploader("Upload citra lesi (JPG/PNG)", type=["jpg", "jpeg", "png"], key=f"{key}_up")
        if file is None:
            return None, None
        try:
            return Image.open(file).convert("RGB"), {"image_id": file.name, "label": "-"}
        except Exception as exc:
            st.error(f"Gambar gagal dibuka: {exc}")
            return None, None

    label = st.selectbox("Pilih kelas", CLASS_CODES, key=f"{key}_cls")
    subset = df[df["label"] == label].reset_index(drop=True)
    if subset.empty:
        st.warning(f"Belum ada gambar untuk kelas {label}.")
        return None, None

    idx = st.selectbox(
        "Pilih gambar", range(len(subset)),
        format_func=lambda i: subset.loc[i, "image_id"], key=f"{key}_img",
    )
    row = subset.loc[idx]
    image = ds.sample_image(row["path"])
    if image is None:
        st.error("Gambar gagal dibuka.")
        return None, None
    return image, row


# ---------------------------------------------------------------- pages
def page_home():
    st.title("DermaCNN")
    st.subheader("Skin Lesion Classification | ISIC 2018")
    st.write(
        "Eksplorasi dataset, preprocessing citra, training CNN, dan evaluasi "
        "untuk tiga kelas: MEL (Melanoma), NV (Melanocytic Nevus), dan BKL (Benign Keratosis)."
    )

    meta, meta_error = get_metadata()
    if meta_error:
        st.warning(meta_error)
        return

    label_counts = meta["label"].value_counts()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total label", len(meta))
    c2.metric("MEL", int(label_counts.get("MEL", 0)))
    c3.metric("NV", int(label_counts.get("NV", 0)))
    c4.metric("BKL", int(label_counts.get("BKL", 0)))
    c5.metric("Gambar tersedia", int(meta["image_available"].sum()))

    st.subheader("Distribusi Kelas")
    st.bar_chart(pd.DataFrame({"Jumlah": {c: int(label_counts.get(c, 0)) for c in CLASS_CODES}}))

    if dataset_error:
        st.info(dataset_error)


def page_dataset():
    st.title("Dataset Explorer")

    if df.empty:
        st.warning(dataset_error or "Tidak ada gambar.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total gambar", len(df))
    c2.metric("MEL", counts["MEL"])
    c3.metric("NV", counts["NV"])
    c4.metric("BKL", counts["BKL"])

    st.subheader("Contoh Gambar")
    for col, code in zip(st.columns(3), CLASS_CODES):
        image, image_id = ds.sample_for_class(df, code)
        with col:
            st.markdown(f"**{code}** — {image_id or 'tidak tersedia'}")
            show_image(image, ds.CLASS_NAMES[code])

    st.subheader("Dataset Index")
    st.dataframe(df, width="stretch", hide_index=True)


def page_metadata():
    st.title("Metadata Dataset")

    metadata, error = get_metadata()
    if error:
        st.error(error)
        return

    st.caption("Label dari CSV Ground Truth (atau awalan nama file bila CSV tidak ada); ukuran dan format dibaca dari file gambar.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total metadata", len(metadata))
    for col, code in zip((c2, c3, c4), CLASS_CODES):
        col.metric(code, int((metadata["label"] == code).sum()))
    c5.metric("File gambar tersedia", int(metadata["image_available"].sum()))

    st.divider()
    query = st.text_input("Cari Image ID")
    selected = st.multiselect("Filter kelas", CLASS_CODES, default=CLASS_CODES)
    only_available = st.checkbox("Hanya yang gambarnya tersedia")

    filtered = metadata[metadata["label"].isin(selected)]
    if query:
        filtered = filtered[filtered["image_id"].str.contains(query, case=False, na=False, regex=False)]
    if only_available:
        filtered = filtered[filtered["image_available"]]

    st.write(f"Menampilkan {len(filtered)} dari {len(metadata)} data.")
    st.dataframe(filtered, width="stretch", hide_index=True)

    available = metadata[metadata["image_available"]]
    if not available.empty:
        st.subheader("Ringkasan Ukuran Gambar")
        st.dataframe(
            available.groupby("label")[["width", "height", "size_kb"]].agg(["min", "mean", "max"]).round(1),
            width="stretch",
        )

    st.download_button(
        "Download Metadata CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        "dermacnn_metadata.csv",
        "text/csv",
    )


def page_preprocessing(method):
    st.title(method)

    options = {}
    if method == "Filtering":
        filter_type = st.selectbox("Jenis filter", FILTER_TYPES, index=2)
        kernel = st.slider("Kernel size", 3, 25, 7, step=2)
        st.write(METHOD_DESCRIPTIONS[filter_type])
    else:
        st.write(METHOD_DESCRIPTIONS[method])

    if method == "Enhancement":
        options["clip_limit"] = st.slider("Contrast limit (CLAHE)", 1.0, 5.0, 2.0, 0.5)
    elif method == "Hair Removal":
        c1, c2, c3 = st.columns(3)
        options["kernel_size"] = c1.slider("Kernel Black Hat", 9, 31, 17, step=2)
        options["threshold"] = c2.slider("Threshold rambut", 10, 60, 25)
        options["inpaint_radius"] = c3.slider("Radius inpainting", 1, 7, 3)

    image, row = choose_image(method)
    if image is None:
        return
    st.caption(f"Image ID: {row['image_id']} | Kelas: {row['label']}")
    st.divider()

    try:
        if method == "Filtering":
            a, b = st.columns(2)
            with a:
                st.subheader("Original")
                show_image(image, None)
            with b:
                st.subheader("Filtered")
                show_image(apply_filter(image, filter_type, kernel), f"{filter_type} ({kernel}x{kernel})")

        elif method == "Segmentation & Masking":
            mask, segmented = segment_image(image)
            a, b, c = st.columns(3)
            with a:
                st.subheader("Original")
                show_image(image, None)
            with b:
                st.subheader("Mask")
                show_image(mask, "Lesi putih, background hitam")
            with c:
                st.subheader("Segmented")
                show_image(segmented, None)

        elif method == "Hair Removal":
            steps = hair_removal_steps(image, **options)
            a, b, c, d = st.columns(4)
            with a:
                st.subheader("Citra asli")
                show_image(steps["original"], None)
            with b:
                st.subheader("Black Hat")
                show_image(steps["blackhat"], None)
            with c:
                st.subheader("Mask rambut")
                show_image(steps["mask"], f"{steps['hair_percent']:.1f}% piksel")
            with d:
                st.subheader("Hair removed")
                show_image(steps["hair_removed"], None)

        else:
            result = enhance_image(image, **options) if method == "Enhancement" else grayscale_image(image)
            a, b = st.columns(2)
            with a:
                st.subheader("Original")
                show_image(image, None)
            with b:
                st.subheader(method)
                show_image(result, None)

    except Exception as exc:
        st.error(f"Terjadi kesalahan saat preprocessing: {exc}")


def page_training():
    st.title("Training CNN")
    st.write("Training memakai tiga kelas: MEL, NV, dan BKL.")

    if dataset_error or df.empty:
        st.error(dataset_error or "Dataset gambar kosong.")
        return

    with st.form("training_config"):
        method = st.selectbox("Preprocessing", ["Original", "Filtering", "Enhancement", "Grayscale", "Hair Removal"])
        epochs = st.slider("Epoch", 1, 30, 8)
        batch_size = st.selectbox("Batch size", [8, 16, 32], index=1)
        image_size = st.selectbox("Image size", [96, 128, 160, 224], index=1)
        limit = st.number_input("Maksimum gambar per kelas (0 = semua)", 0, 5000, 300, 50)
        start = st.form_submit_button("Mulai Training", type="primary")

    if not start:
        return

    bar = st.progress(0.0, text="Menyiapkan data...")

    def on_progress(stage, current, total):
        if stage == "load":
            bar.progress(min(current / total, 1.0) * 0.3, text=f"Memuat & preprocessing gambar ({current}/{total})")
        else:
            bar.progress(0.3 + 0.7 * current / total, text=f"Training epoch {current}/{total}")

    try:
        result = train_model(df, method, epochs, batch_size, image_size, int(limit), progress=on_progress)
    except Exception as exc:
        bar.empty()
        st.error(str(exc))
        return

    bar.empty()
    st.session_state["result"] = result
    split = result["split"]
    st.success(
        f"Training selesai. Data train/val/test: {split['train']}/{split['val']}/{split['test']}. "
        f"Akurasi test: {result['test_accuracy'] * 100:.2f}%"
    )
    if result["model_path"]:
        st.caption(f"Model disimpan di {MODEL_PATH.name}")

    hist = pd.DataFrame(result["history"])
    if {"accuracy", "val_accuracy"}.issubset(hist.columns):
        st.subheader("Accuracy")
        st.line_chart(hist[["accuracy", "val_accuracy"]])
    if {"loss", "val_loss"}.issubset(hist.columns):
        st.subheader("Loss")
        st.line_chart(hist[["loss", "val_loss"]])


def page_evaluation():
    st.title("Evaluation")

    if "result" not in st.session_state:
        st.info("Jalankan Training terlebih dahulu.")
        return

    result = evaluate_model(st.session_state["result"])
    names = result["class_names"]

    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{result['accuracy'] * 100:.2f}%")
    b.metric("Precision (macro)", f"{result['precision'] * 100:.2f}%")
    c.metric("Recall (macro)", f"{result['recall'] * 100:.2f}%")
    d.metric("F1-score (macro)", f"{result['f1'] * 100:.2f}%")

    st.subheader("Classification Report")
    st.dataframe(result["report"].round(3), width="stretch")

    st.subheader("Confusion Matrix")
    cm = result["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    st.pyplot(fig)
    plt.close(fig)

    st.download_button(
        "Download Report CSV",
        result["report"].to_csv().encode("utf-8"),
        "classification_report.csv",
        "text/csv",
    )


# -------------------------------------------------------------- sidebar
st.sidebar.markdown("### DermaCNN")
st.sidebar.caption("Skin Lesion Classification | ISIC 2018")
page = st.sidebar.radio("Navigasi", PAGES)
st.sidebar.divider()
st.sidebar.markdown("### Dataset Status")
if dataset_error:
    st.sidebar.warning("Gambar dataset belum lengkap")
    st.sidebar.caption(dataset_error)
else:
    st.sidebar.success(f"Dataset terbaca: {len(df):,} gambar")
    st.sidebar.caption(f"Kelas terdeteksi: {df['label'].nunique()} / 3")
if st.sidebar.button("Refresh Dataset"):
    get_dataset.clear()
    get_metadata.clear()
    st.rerun()
st.sidebar.divider()
st.sidebar.caption("DermaCNN | Biomedical Deep Learning Project")
st.sidebar.caption("ISIC 2018 · MEL · NV · BKL")
st.sidebar.caption("Versi: 29 Nov 2026 (v2)")

# -------------------------------------------------------------- routing
if page == "Home":
    page_home()
elif page == "Dataset":
    page_dataset()
elif page == "Metadata Dataset":
    page_metadata()
elif page in PREPROCESS_PAGES:
    page_preprocessing(page)
elif page == "Training (CNN)":
    page_training()
elif page == "Evaluation":
    page_evaluation()
