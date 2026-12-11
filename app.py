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
st.set_page_config(page_title="DermaCNN | ISIC 2018", page_icon=None, layout="wide")
st.markdown("""
<style>
:root {
    --bg: #111019;
    --panel: #211d2b;
    --panel-soft: #1b1724;
    --border: #594477;
    --accent: #a66af0;
    --accent-2: #c49af7;
    --text: #f5f0ff;
    --muted: #b8aecb;
}
.stApp {background:var(--bg); color:var(--text)}
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#191521 0%,#17131f 100%);
    border-right:1px solid #40334f;
}
[data-testid="stSidebar"] > div {padding-top:1.1rem}
.block-container {padding-top:1.35rem; padding-bottom:2rem; max-width:1600px}
h1,h2,h3,h4 {color:var(--text)!important; letter-spacing:-.02em}
p, label, .stMarkdown {color:var(--text)}
small, [data-testid="stCaptionContainer"] {color:var(--muted)!important}
div[data-testid="stMetric"] {
    background:linear-gradient(145deg,#252031,#1d1928);
    border:1px solid var(--border); padding:14px 16px; border-radius:15px;
}
div[data-testid="stMetric"] label {color:#d4c7e8!important}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {color:#fff!important}
[data-testid="stVerticalBlockBorderWrapper"] {
    border:1px solid var(--border)!important;
    border-radius:16px!important;
    background:linear-gradient(145deg,rgba(39,32,51,.92),rgba(27,23,36,.96));
}
.stButton > button, .stDownloadButton > button {
    border:1px solid #9c65e4;
    border-radius:10px;
    background:linear-gradient(100deg,#8750d0,#9b5de3);
    color:white; font-weight:650; min-height:2.65rem;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color:#d4b5ff; color:white; background:#a56ae9;
}
.stSelectbox div[data-baseweb="select"] > div,
.stTextInput input, .stNumberInput input {
    background:#211d2b; border-color:#77628f; color:#fff; border-radius:10px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > div {gap:.28rem}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding:7px 10px; border-radius:9px; margin:1px 0;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background:#30263d;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {
    font-weight:550; font-size:.94rem;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > label {display:none}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {display:none}
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    border:1px dashed #8c6ab1; border-radius:12px; padding:8px; background:#201b2a;
}
[data-testid="stImage"] img {border-radius:12px}
hr {border-color:#594477!important}
div[data-testid="stAlert"] {border-radius:12px}
.page-kicker {
    color:#c59cf7; font-size:.78rem; font-weight:700;
    text-transform:uppercase; letter-spacing:.12em; margin-bottom:.25rem;
}
.page-subtitle {color:#d2c9df; font-size:1rem; margin-top:-.55rem; margin-bottom:1.2rem}
.panel-heading {font-size:1.13rem; font-weight:700; margin-bottom:.7rem}
.info-chip {
    display:inline-block; padding:5px 10px; border-radius:999px;
    background:#352746; border:1px solid #73549a; color:#e3d0ff;
    font-size:.82rem; margin-right:5px;
}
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

def page_header(icon, title, subtitle, section="DERMACNN • SKIN LESION IMAGE PROCESSING"):
    st.markdown(f'<div class="page-kicker">{section}</div>', unsafe_allow_html=True)
    st.markdown(f"# {icon} &nbsp; {title}")
    st.markdown(f'<div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)

def panel_title(icon, title):
    st.markdown(f"### {icon} &nbsp; {title}")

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
NAV_ITEMS = {
    ":material/home:  Home": "Home",
    ":material/dataset:  Dataset": "Dataset",
    ":material/tune:  Filtering": "Filtering",
    ":material/crop_free:  Segmentation & Masking": "Segmentation & Masking",
    ":material/contrast:  Enhancement": "Enhancement",
    ":material/cleaning_services:  Hair Removal": "Hair Removal",
    ":material/tonality:  Grayscale": "Grayscale",
    ":material/hub:  Training (CNN)": "Training (CNN)",
    ":material/analytics:  Evaluation": "Evaluation",
}
st.sidebar.markdown(
    """
    <div style="padding:8px 4px 16px 4px">
      <div style="font-size:1.55rem;font-weight:800;color:#f6efff">DermaCNN</div>
      <div style="font-size:.78rem;color:#b9a9ce;margin-left:38px">Skin Lesion Image Processing</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown(":material/biotech: **DermaCNN**", help="DermaCNN skin lesion research prototype")
selected_nav = st.sidebar.radio(
    "Navigasi",
    list(NAV_ITEMS.keys()),
    label_visibility="collapsed",
)
page = NAV_ITEMS[selected_nav]

st.sidebar.markdown("---")
st.sidebar.markdown("### :material/database: Dataset")
if dataset_error:
    st.sidebar.warning("Dataset belum terbaca")
    st.sidebar.caption(dataset_error)
else:
    st.sidebar.success(f"{len(df):,} gambar terbaca")
    for code in ["MEL", "NV", "BKL"]:
        st.sidebar.markdown(
            f"<div style='display:flex;justify-content:space-between;padding:2px 4px;color:#e9e0f4'>"
            f"<span>{code}</span><b>{counts.get(code, 0):,}</b></div>",
            unsafe_allow_html=True,
        )
if st.sidebar.button(":material/refresh:  Refresh Dataset", use_container_width=True):
    get_dataset.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### :material/add_photo_alternate: Input Data")
st.sidebar.caption("Pilih citra dari dataset atau unggah citra baru.")
st.sidebar.radio(
    "Sumber citra",
    [":material/folder_open: Dataset", ":material/upload: Upload"],
    key="input_mode_label",
    label_visibility="collapsed",
)
input_mode = "Upload" if st.session_state.input_mode_label == ":material/upload: Upload" else "Dataset"
if input_mode == "Upload":
    uploaded = st.sidebar.file_uploader(
        "Upload Citra Lesi",
        type=["jpg", "jpeg", "png"],
        help="Format JPG atau PNG.",
    )
    if uploaded:
        try:
            current_image = to_rgb(Image.open(uploaded).convert("RGB"))
            current_label, current_id = "Upload", uploaded.name
        except Exception:
            current_image, current_label, current_id = None, "Upload", uploaded.name
    else:
        current_image, current_label, current_id = None, "Upload", None
else:
    current_image, current_label, current_id = selected_image(df)

st.sidebar.markdown(
    "<div style='font-size:.72rem;color:#a99bbd;padding-top:12px'>"
    "Research prototype • Bukan alat diagnosis klinis</div>",
    unsafe_allow_html=True,
)

# ============================================================
# HOME
# ============================================================
if page == "Home":
    page_header(":material/biotech:", "DermaCNN", "Skin Lesion Image Processing & CNN Classification — eksplorasi citra dermatoskopi untuk kelas MEL, NV, dan BKL.", "HOME • OVERVIEW")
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
    page_header(":material/dataset:", "Dataset Explorer", "Eksplorasi citra dermatoskopi, distribusi kelas, dan data gambar yang terbaca.", "DATA MANAGEMENT")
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
    page_header(
        ":material/tune:", "Filtering",
        "Penerapan filter citra untuk mereduksi noise dan mempertahankan detail penting pada citra lesi kulit.",
        "PREPROCESSING • FILTERING",
    )
    if current_image is None:
        st.warning("Pilih gambar dari panel Input Data di sebelah kiri atau unggah gambar terlebih dahulu.")
    else:
        image_height, image_width = current_image.shape[:2]
        meta1, meta2, meta3 = st.columns(3)
        with meta1:
            with st.container(border=True):
                st.markdown(":material/image: **Citra Terpilih**")
                st.markdown(f"**{current_id or 'Citra upload'}**")
        with meta2:
            with st.container(border=True):
                st.markdown(":material/open_in_full: **Ukuran Citra**")
                st.markdown(f"**{image_width} × {image_height} × 3**")
        with meta3:
            with st.container(border=True):
                st.markdown(":material/layers: **Tahap**")
                st.markdown("**Preprocessing – Filtering**")

        st.write("")
        settings_col, result_col = st.columns([0.82, 1.72], gap="large")
        with settings_col:
            with st.container(border=True):
                panel_title(":material/settings:", "Pengaturan Filtering")
                method = st.selectbox(
                    "Metode Filter",
                    ["Mean Filter", "Median Filter", "Gaussian Filter"],
                    key="filter_method",
                )
                kernel = st.selectbox(
                    "Ukuran Kernel",
                    [3, 5, 7, 9, 11],
                    index=0,
                    format_func=lambda value: f"({value}, {value})",
                    key="filter_kernel",
                )
                if method == "Gaussian Filter":
                    sigma = st.slider(
                        "Sigma (σ)", 0.1, 5.0, 1.0, 0.1, key="filter_sigma"
                    )
                else:
                    sigma = 1.0
                    st.caption("Sigma hanya digunakan pada Gaussian Filter.")
                st.markdown("")
                apply_clicked = st.button(
                    ":material/play_arrow:  Terapkan Filtering",
                    type="primary",
                    use_container_width=True,
                )

        filter_key = (str(current_id), method, int(kernel), float(sigma))
        if apply_clicked or st.session_state.get("filter_key") != filter_key:
            try:
                st.session_state["filter_result"] = apply_filter(
                    current_image,
                    filter_type=method,
                    kernel_size=int(kernel),
                    sigma=float(sigma),
                )
                st.session_state["filter_key"] = filter_key
            except Exception as exc:
                st.error(f"Filtering gagal dijalankan: {exc}")
                st.session_state.pop("filter_result", None)

        with result_col:
            with st.container(border=True):
                panel_title(":material/image:", "Hasil Filtering")
                original_col, filtered_col = st.columns(2, gap="medium")
                with original_col:
                    st.markdown("<div style='text-align:center;font-weight:650;margin-bottom:8px'>Citra Asli</div>", unsafe_allow_html=True)
                    show_image(current_image)
                with filtered_col:
                    st.markdown("<div style='text-align:center;font-weight:650;margin-bottom:8px'>Citra Hasil Filtering</div>", unsafe_allow_html=True)
                    filtered_image = st.session_state.get("filter_result")
                    if filtered_image is not None:
                        show_image(filtered_image)
                    else:
                        st.info("Hasil filtering akan tampil di sini.")
                st.caption(f"Metode: {method}  •  Kernel: ({kernel}, {kernel})  •  Kelas: {current_label}")

        with st.container(border=True):
            st.markdown(":material/info: **Struktur Aplikasi**")
            st.markdown(
                "Seluruh tampilan (UI) berada di `app.py`, sedangkan fungsi proses Filtering dijalankan "
                "dari backend terpisah di `modules/preprocessing/filtering.py`."
            )

# ============================================================
# SEGMENTATION / MASKING
# ============================================================
elif page == "Segmentation & Masking":
    page_header(":material/crop_free:", "Segmentation & Masking", "Segmentasi lesi menggunakan Otsu Thresholding dan operasi morfologi.", "PREPROCESSING • SEGMENTATION")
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
    page_header(
        ":material/contrast:",
        "Enhancement",
        "Peningkatan kontras citra untuk memperjelas karakteristik dan detail lesi kulit menggunakan CLAHE.",
        "PREPROCESSING • ENHANCEMENT",
    )
    if current_image is None:
        st.warning("Pilih gambar dari panel Input Data di sebelah kiri atau unggah gambar terlebih dahulu.")
    else:
        image_height, image_width = current_image.shape[:2]

        # Informasi citra dan tahap preprocessing
        meta1, meta2, meta3 = st.columns(3, gap="medium")
        with meta1:
            with st.container(border=True):
                st.markdown(":material/image: **Citra Terpilih**")
                st.markdown(f"**{current_id or 'Citra upload'}**")
        with meta2:
            with st.container(border=True):
                st.markdown(":material/open_in_full: **Ukuran Citra**")
                st.markdown(f"**{image_width} × {image_height} × 3**")
        with meta3:
            with st.container(border=True):
                st.markdown(":material/layers: **Tahap**")
                st.markdown("**Preprocessing – Enhancement**")

        st.write("")
        settings_col, result_col = st.columns([0.78, 1.72], gap="large")

        with settings_col:
            with st.container(border=True):
                panel_title(":material/settings:", "Pengaturan Enhancement")
                st.caption("Atur parameter CLAHE untuk meningkatkan kontras lokal.")
                clip = st.slider(
                    "CLAHE clip limit", min_value=0.5, max_value=5.0,
                    value=2.0, step=0.5, key="enhance_clip_limit"
                )
                tile = st.select_slider(
                    "Tile size", options=[4, 6, 8, 10, 12, 14, 16],
                    value=8, key="enhance_tile_size"
                )
                st.markdown(
                    "<div class='info-chip'>CLAHE</div>"
                    "<div class='info-chip'>Contrast enhancement</div>",
                    unsafe_allow_html=True,
                )
                apply_enhancement = st.button(
                    ":material/play_arrow:  Terapkan Enhancement",
                    type="primary", use_container_width=True,
                    key="apply_enhancement_button",
                )

        enhancement_key = (str(current_id), float(clip), int(tile))
        if apply_enhancement or st.session_state.get("enhancement_key") != enhancement_key:
            try:
                st.session_state["enhancement_result"] = enhance_image(
                    current_image, clip_limit=float(clip), tile_size=int(tile)
                )
                st.session_state["enhancement_key"] = enhancement_key
            except Exception as exc:
                st.error(f"Enhancement gagal dijalankan: {exc}")
                st.session_state.pop("enhancement_result", None)

        with result_col:
            with st.container(border=True):
                panel_title(":material/image:", "Hasil Enhancement")
                original_col, enhanced_col = st.columns(2, gap="medium")
                with original_col:
                    st.markdown(
                        "<div style='text-align:center;font-weight:650;margin-bottom:8px'>Citra Asli</div>",
                        unsafe_allow_html=True,
                    )
                    show_image(current_image)
                with enhanced_col:
                    st.markdown(
                        "<div style='text-align:center;font-weight:650;margin-bottom:8px'>Citra Hasil Enhancement</div>",
                        unsafe_allow_html=True,
                    )
                    enhanced_image = st.session_state.get("enhancement_result")
                    if enhanced_image is not None:
                        show_image(enhanced_image)
                    else:
                        st.info("Hasil enhancement akan tampil di sini.")
                st.caption(
                    f"Metode: CLAHE  •  Clip limit: {clip:.1f}  •  Tile size: {tile} × {tile}  •  Kelas: {current_label}"
                )

        with st.container(border=True):
            st.markdown(":material/info: **Tentang Enhancement**")
            st.markdown(
                "CLAHE meningkatkan kontras secara lokal agar variasi warna dan tekstur lesi lebih mudah diamati. "
                "Tahap ini berdiri sendiri dan tidak mengubah hasil Hair Removal atau Segmentasi."
            )

# ============================================================
# HAIR REMOVAL
# ============================================================
elif page == "Hair Removal":
    page_header(
        ":material/cleaning_services:",
        "Hair Removal",
        "Deteksi rambut pada citra dermatoskopi dan rekonstruksi area rambut menggunakan metode inpainting.",
        "PREPROCESSING • HAIR REMOVAL",
    )
    if current_image is None:
        st.warning("Pilih gambar dari panel Input Data di sebelah kiri atau unggah gambar terlebih dahulu.")
    else:
        image_height, image_width = current_image.shape[:2]
        meta1, meta2, meta3 = st.columns(3, gap="medium")
        with meta1:
            with st.container(border=True):
                st.markdown(":material/image: **Citra Terpilih**")
                st.markdown(f"**{current_id or 'Citra upload'}**")
        with meta2:
            with st.container(border=True):
                st.markdown(":material/open_in_full: **Ukuran Citra**")
                st.markdown(f"**{image_width} × {image_height} × 3**")
        with meta3:
            with st.container(border=True):
                st.markdown(":material/layers: **Tahap**")
                st.markdown("**Preprocessing – Hair Removal**")

        st.write("")
        with st.container(border=True):
            panel_title(":material/settings:", "Pengaturan Hair Removal")
            st.caption("Parameter deteksi rambut. Pengaturan ini hanya berlaku untuk proses Hair Removal.")
            control1, control2, control3 = st.columns(3, gap="large")
            with control1:
                kernel = st.slider(
                    "Black-hat kernel", min_value=9, max_value=31,
                    value=17, step=2, key="hair_kernel"
                )
            with control2:
                threshold = st.slider(
                    "Detection threshold", min_value=1, max_value=40,
                    value=10, step=1, key="hair_threshold"
                )
            with control3:
                expansion = st.slider(
                    "Mask expansion", min_value=0, max_value=7,
                    value=2, step=1, key="hair_expansion"
                )

        hair_key = (str(current_id), int(kernel), int(threshold), int(expansion))
        if st.session_state.get("hair_removal_key") != hair_key:
            try:
                st.session_state["hair_removal_result"] = hair_removal_steps(
                    current_image,
                    kernel_size=int(kernel),
                    threshold=int(threshold),
                    expansion=int(expansion),
                )
                st.session_state["hair_removal_key"] = hair_key
            except Exception as exc:
                st.error(f"Hair Removal gagal dijalankan: {exc}")
                st.session_state.pop("hair_removal_result", None)

        result = st.session_state.get("hair_removal_result")
        with st.container(border=True):
            panel_title(":material/image:", "Hasil Hair Removal")
            if result:
                original_col, mask_col, removed_col = st.columns(3, gap="medium")
                with original_col:
                    st.markdown(
                        "<div style='text-align:center;font-weight:650;margin-bottom:8px'>Citra Asli</div>",
                        unsafe_allow_html=True,
                    )
                    show_image(result.get("original", current_image))
                with mask_col:
                    st.markdown(
                        "<div style='text-align:center;font-weight:650;margin-bottom:8px'>Hair Mask</div>",
                        unsafe_allow_html=True,
                    )
                    show_image(result.get("mask"))
                with removed_col:
                    st.markdown(
                        "<div style='text-align:center;font-weight:650;margin-bottom:8px'>Citra Setelah Hair Removal</div>",
                        unsafe_allow_html=True,
                    )
                    show_image(result.get("hair_removed"))
                if "hair_percent" in result:
                    st.metric("Area mask rambut", f"{result['hair_percent']:.2f}%")
                st.caption(
                    f"Black-hat kernel: {kernel}  •  Detection threshold: {threshold}  •  Mask expansion: {expansion}  •  Kelas: {current_label}"
                )
            else:
                st.info("Hasil Hair Removal akan tampil di sini.")

        with st.container(border=True):
            st.markdown(":material/info: **Tentang Hair Removal**")
            st.markdown(
                "Hair mask menunjukkan area rambut yang terdeteksi, sedangkan citra hasil menampilkan rekonstruksi "
                "area tersebut. Proses ini terpisah dari Enhancement dan tidak mengubah citra sumber dataset."
            )

# ============================================================
# GRAYSCALE
# ============================================================
elif page == "Grayscale":
    page_header(":material/tonality:", "Grayscale", "Konversi citra RGB menjadi intensitas grayscale untuk analisis visual.", "PREPROCESSING • GRAYSCALE")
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
    page_header(":material/hub:", "Training CNN", "Pelatihan model menggunakan ISIC 2018 Ground Truth untuk kelas MEL, NV, dan BCC.", "MODEL DEVELOPMENT • CNN")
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
            if st.button(":material/play_arrow:  Mulai Training CNN", type="primary", use_container_width=True):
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
    page_header(":material/analytics:", "Evaluation", "Evaluasi performa model CNN pada test set ISIC 2018 untuk kelas MEL, NV, dan BCC.", "MODEL PERFORMANCE • EVALUATION")
    if evaluate_model is None:
        st.error("Module evaluation gagal di-import.")
        st.code(EVAL_IMPORT_ERROR or "Unknown error")
    elif "training_result" not in st.session_state:
        st.info("Belum ada hasil training pada sesi ini. Muat dataset ISIC 2018 dan jalankan Training CNN terlebih dahulu.")
    else:
        if st.button(":material/analytics:  Tampilkan hasil evaluasi", type="primary"):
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
