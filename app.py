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
/* Typography global bergaya iOS; tidak mengubah susunan layout halaman. */
html, body, [class*="css"], .stApp,
.stApp button, .stApp input, .stApp textarea, .stApp select,
[data-testid="stSidebar"] {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Helvetica Neue", Arial, sans-serif !important;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}
.stApp { font-size: 15px; }
.stApp p, .stApp label, .stApp li, .stApp [data-testid="stMarkdownContainer"] { font-size: 15px; }
.stApp h1 { font-size: 2.15rem !important; font-weight: 750 !important; }
.stApp h2 { font-size: 1.65rem !important; font-weight: 720 !important; }
.stApp h3 { font-size: 1.18rem !important; font-weight: 700 !important; }
.stApp small, .stApp [data-testid="stCaptionContainer"] { font-size: 12px !important; }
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

/* Dataset Explorer: komposisi panel mengikuti referensi desain. */
.dataset-stat-card {
    position:relative; min-height:126px; padding:16px 16px 13px 76px;
    border:1px solid #62418a; border-radius:20px;
    background:linear-gradient(120deg,#39215d 0%,#292039 72%,#241d32 100%);
    color:#f8f3ff; box-sizing:border-box;
}
.dataset-stat-icon {
    position:absolute; left:16px; top:16px; width:48px; height:48px;
    display:flex; align-items:center; justify-content:center;
    border-radius:13px; background:linear-gradient(145deg,#a13cff,#7024d7);
    color:white; font-size:0; box-shadow:0 5px 18px rgba(126,47,230,.25);
}
.dataset-stat-icon [data-testid="stMarkdownContainer"] {font-size:0}
.dataset-stat-label {font-size:14px; line-height:1.25; font-weight:600; min-height:34px; color:#f0e8fb}
.dataset-stat-value {font-size:32px; line-height:1.1; font-weight:760; margin:2px 0 5px; color:#fff; letter-spacing:-.03em}
.dataset-stat-note {font-size:12px; line-height:1.3; color:#e0d4ef}
.dataset-panel {border:1px solid #634684; border-radius:18px; overflow:hidden; background:linear-gradient(145deg,#241d32,#1c1728); padding:0 13px 9px;}
.dataset-panel-title {font-size:18px; font-weight:720; color:#f7f0ff; border:1px solid #634684; border-radius:17px 17px 0 0; background:linear-gradient(90deg,#302044,#241b33); padding:12px 16px; margin-bottom:0;}
.chart-panel-title {border-radius:17px 17px 0 0;}
.dataset-info-row {display:grid; grid-template-columns: 48% 52%; gap:8px; align-items:center; min-height:41px; padding:7px 8px; border-bottom:1px solid rgba(132,105,159,.24); color:#e8def4; font-size:13px;}
.dataset-info-row:last-child {border-bottom:0}
.dataset-info-row b {font-size:13px; color:#fff; font-weight:620;}
.dataset-info-row small {font-size:10px!important; color:#cbbbdc!important; font-weight:400;}
.dataset-highlight {background:linear-gradient(90deg,rgba(128,48,211,.5),rgba(86,43,132,.25)); border-radius:8px;}
.dataset-legend {display:flex; justify-content:flex-end; gap:18px; flex-wrap:wrap; color:#e9e0f3; font-size:12px; padding:4px 8px 8px;}
.legend-dot,.class-dot {display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:8px; vertical-align:middle;}
.legend-dot.used,.class-dot.mel,.class-dot.nv {background:#963cff}
.legend-dot.unused {background:#85818b}
.class-dot.bkl {background:#c76be8}
.dataset-table-wrap {border:1px solid #634684; border-top:0; border-radius:0 0 17px 17px; overflow:hidden; background:#211a2e;}
.dataset-table {width:100%; border-collapse:collapse; color:#f4edfc; font-size:13px; text-align:center;}
.dataset-table th {padding:10px 6px; background:#39274f; color:#e8dafa; font-weight:650; border-right:1px solid rgba(150,120,180,.2);}
.dataset-table td {padding:9px 6px; border-top:1px solid rgba(130,105,155,.22); border-right:1px solid rgba(130,105,155,.16);}
.dataset-table td:first-child {text-align:left; padding-left:20px;}
.dataset-table .total-row {background:linear-gradient(90deg,#57228f,#7132b6); font-weight:750; color:#fff;}
.sample-class-pill {width:max-content; min-width:72px; text-align:center; margin:-9px auto 0; position:relative; padding:5px 16px; border-radius:20px; background:linear-gradient(90deg,#9b39ef,#7025d5); color:#fff; font-weight:700; font-size:13px;}
.sample-placeholder {height:105px; display:flex; align-items:center; justify-content:center; border:1px dashed #76549b; border-radius:13px; color:#d9c6ef; font-weight:700;}
@media (max-width: 900px) {
  .dataset-stat-card {padding-left:14px; padding-top:72px;}
  .dataset-stat-icon {left:14px; top:12px;}
  .dataset-info-row {grid-template-columns:1fr; gap:2px;}
  .dataset-table {font-size:11px;}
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
# DATASET PAGE — Dataset Explorer
# ============================================================
elif page == "Dataset":
    page_header(":material/dataset:", "Dataset Explorer", "Eksplorasi citra dermatoskopi, distribusi kelas, dan data gambar yang terbaca.", "DATA MANAGEMENT")

    # Statistik Ground Truth ISIC 2018 Task 3 dari CSV Training (10.015)
    # dan Validation (193) yang disediakan.
    all_class_counts = {
        "MEL": 1134, "NV": 6828, "BKL": 1121,
        "BCC": 529, "AKIEC": 335, "DF": 116, "VASC": 145,
    }
    train_counts = {"MEL": 1113, "NV": 6705, "BKL": 1099}
    val_counts = {"MEL": 21, "NV": 123, "BKL": 22}
    target_total = sum(all_class_counts[c] for c in ["MEL", "NV", "BKL"])
    total_dataset = sum(all_class_counts.values())
    target_train = sum(train_counts.values())
    target_val = sum(val_counts.values())

    # Empat kartu ringkasan sesuai referensi desain.
    card_cols = st.columns(4, gap="medium")
    card_data = [
        (":material/layers:", "Total Data Dataset", f"{total_dataset:,}".replace(",", "."), "Training (10.015) + Validation (193)"),
        (":material/check_circle:", "Data Kelas Target (3 Kelas)", f"{target_total:,}".replace(",", "."), "MEL, NV, BKL"),
        (":material/image:", "Gambar Validation", "193", "Dari ZIP Validation Input"),
        (":material/science:", "Gambar untuk Preprocessing", "3", "(1 MEL, 1 NV, 1 BKL)"),
    ]
    for col, (icon, label, value, note) in zip(card_cols, card_data):
        with col:
            st.markdown(
                f'''<div class="dataset-stat-card">
                    <div class="dataset-stat-icon">{icon}</div>
                    <div class="dataset-stat-label">{label}</div>
                    <div class="dataset-stat-value">{value}</div>
                    <div class="dataset-stat-note">{note}</div>
                </div>''',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="dataset-main-grid">', unsafe_allow_html=True)
    info_col, chart_col = st.columns([0.95, 1.45], gap="medium")
    with info_col:
        st.markdown(
            '''<div class="dataset-panel">
                <div class="dataset-panel-title">:material/info: &nbsp; Informasi Dataset</div>
                <div class="dataset-info-row"><span>Nama Dataset</span><b>ISIC 2018 – Task 3</b></div>
                <div class="dataset-info-row"><span>Jenis Dataset</span><b>Skin Lesion /<br>Dermoscopic Images</b></div>
                <div class="dataset-info-row"><span>Total Kelas (Dataset Asli)</span><b>7 Kelas</b></div>
                <div class="dataset-info-row dataset-highlight"><span>☑ &nbsp; Kelas yang Digunakan</span><b>3 Kelas (MEL, NV, BKL)</b></div>
                <div class="dataset-info-row"><span>Kelas Tidak Digunakan</span><b>BCC, AKIEC, DF, VASC</b></div>
                <div class="dataset-info-row"><span>Jumlah Gambar Target</span><b>9.083</b></div>
                <div class="dataset-info-row"><span>Sumber</span><b>ISIC 2018 Challenge<br><small>(International Skin Imaging Collaboration)</small></b></div>
            </div>''',
            unsafe_allow_html=True,
        )
    with chart_col:
        st.markdown('<div class="dataset-panel-title chart-panel-title">:material/bar_chart: &nbsp; Distribusi Kelas</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8.2, 3.25))
        fig.patch.set_facecolor("#211a30")
        ax.set_facecolor("#211a30")
        labels = ["MEL", "NV", "BKL", "BCC", "AKIEC", "DF", "VASC"]
        values = [all_class_counts[x] for x in labels]
        colors = ["#8b35f5", "#8b35f5", "#c76be8", "#77727f", "#77727f", "#77727f", "#77727f"]
        bars = ax.bar(labels, values, color=colors, width=0.62, zorder=3)
        ax.set_ylabel("Jumlah Gambar", color="#eee7fa", fontsize=10, labelpad=8)
        ax.set_ylim(0, 7800)
        ax.set_yticks(range(0, 8001, 1000))
        ax.set_yticklabels([f"{v:,}".replace(",", ".") for v in range(0, 8001, 1000)], color="#d8cde8", fontsize=9)
        ax.tick_params(axis="x", colors="#f3edf9", labelsize=10, length=0, pad=8)
        ax.grid(axis="y", color="#51445f", alpha=0.42, linewidth=0.8, zorder=0)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#806c98")
        ax.spines["bottom"].set_color("#806c98")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 120,
                    f"{value:,}".replace(",", "."), ha="center", va="bottom",
                    color="#f8f2ff", fontsize=10, fontweight="bold")
        fig.tight_layout(pad=1.4)
        st.pyplot(fig, use_container_width=True, clear_figure=True)
        plt.close(fig)
        st.markdown(
            '<div class="dataset-legend"><span><i class="legend-dot used"></i>Kelas yang Digunakan (3 Kelas)</span>'
            '<span><i class="legend-dot unused"></i>Kelas Lainnya (4 Kelas)</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="dataset-bottom-grid">', unsafe_allow_html=True)
    table_col, sample_col = st.columns([1.2, 1.0], gap="medium")
    with table_col:
        st.markdown('<div class="dataset-panel-title">:material/table: &nbsp; Rincian Distribusi Data</div>', unsafe_allow_html=True)
        table_html = f'''<div class="dataset-table-wrap"><table class="dataset-table">
            <thead><tr><th>Kelas</th><th>Training (10.015)</th><th>Validation (193)</th><th>Total</th></tr></thead>
            <tbody>
            <tr><td><i class="class-dot mel"></i>MEL</td><td>1.113</td><td>21</td><td>1.134</td></tr>
            <tr><td><i class="class-dot nv"></i>NV</td><td>6.705</td><td>123</td><td>6.828</td></tr>
            <tr><td><i class="class-dot bkl"></i>BKL</td><td>1.099</td><td>22</td><td>1.121</td></tr>
            <tr class="total-row"><td>Total (3 Kelas)</td><td>{target_train:,}</td><td>{target_val}</td><td>{target_total:,}</td></tr>
            </tbody></table></div>'''.replace(",", ".")
        st.markdown(table_html, unsafe_allow_html=True)
    with sample_col:
        st.markdown('<div class="dataset-panel-title">:material/image: &nbsp; Contoh Citra per Kelas</div>', unsafe_allow_html=True)
        sample_cols = st.columns(3, gap="small")
        for col, code in zip(sample_cols, ["MEL", "NV", "BKL"]):
            subset = df[df.label == code] if not df.empty else pd.DataFrame()
            with col:
                if not subset.empty:
                    sample = safe_image(subset.iloc[0].path)
                    if sample is not None:
                        st.image(sample, use_container_width=True)
                    st.markdown(f'<div class="sample-class-pill">{code}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="sample-placeholder">{code}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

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
    page_header(":material/contrast:", "Enhancement", "Peningkatan kontras citra untuk memperjelas karakteristik lesi kulit.", "PREPROCESSING • ENHANCEMENT")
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
    page_header(":material/cleaning_services:", "Hair Removal", "Deteksi rambut dan rekonstruksi area menggunakan metode inpainting.", "PREPROCESSING • HAIR REMOVAL")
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
