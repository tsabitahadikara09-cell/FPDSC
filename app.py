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
    --ios-font: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
                "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-family: var(--ios-font);
    font-size: 16px;
    --bg: #111019;
    --panel: #211d2b;
    --panel-soft: #1b1724;
    --border: #594477;
    --accent: #a66af0;
    --accent-2: #c49af7;
    --text: #f5f0ff;
    --muted: #b8aecb;
}
.stApp {background:var(--bg); color:var(--text); font-family:var(--ios-font)}
html, body, [class*="css"], [data-testid], button, input, textarea, select,
.stMarkdown, .stText, .stCaption, label, p, li, td, th {
    font-family: var(--ios-font) !important;
}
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

.home-hero {
    padding: 4px 4px 18px 4px;
    background:
      radial-gradient(ellipse at 88% 15%, rgba(157,91,232,.24), transparent 34%),
      linear-gradient(105deg, rgba(24,18,39,.98), rgba(31,22,48,.72));
    border-radius: 18px;
    margin-bottom: 10px;
}
.home-hero-title {
    font-size: clamp(2.5rem, 4vw, 3.55rem);
    font-weight: 850;
    letter-spacing: -.045em;
    line-height: 1.05;
    color: #fff;
    margin: 0;
}
.home-hero-title span { color: #a66af0; }
.home-hero-subtitle {
    color: #e6ddf4;
    font-size: 1.02rem;
    margin-top: 5px;
}
.home-hero-desc {
    border-left: 4px solid #a66af0;
    padding: 5px 0 5px 14px;
    margin-top: 14px;
    color: #d9cce9;
    max-width: 760px;
}
.home-metric {
    min-height: 122px;
    padding: 16px 18px;
    border-radius: 16px;
    border: 1px solid #594477;
    background: linear-gradient(145deg,#302747,#211b31);
    box-shadow: 0 8px 22px rgba(0,0,0,.12);
}
.home-metric-label { color:#e5d9f4; font-size:.94rem; font-weight:650; }
.home-metric-value { color:#fff; font-size:2.05rem; font-weight:800; line-height:1.25; margin:5px 0 2px; }
.home-metric-note { color:#c9bbda; font-size:.82rem; }
.home-panel {
    border:1px solid #594477;
    border-radius:16px;
    background:linear-gradient(145deg,rgba(42,33,57,.96),rgba(27,23,36,.98));
    overflow:hidden;
    margin: 8px 0 14px 0;
}
.home-panel-title {
    font-size:1.12rem;
    font-weight:750;
    padding:13px 17px;
    border-bottom:1px solid rgba(130,100,160,.25);
    color:#fff;
}
.home-panel-body { padding:12px 17px 15px 17px; }
.home-info-row {
    display:grid;
    grid-template-columns: 42% 58%;
    padding:9px 4px;
    border-bottom:1px solid rgba(130,100,160,.22);
    color:#f3ecfb;
}
.home-info-row:last-child { border-bottom:0; }
.home-info-label { color:#d6c8e7; }
.home-info-value { color:#fff; font-weight:550; }
.home-table-wrap {
    border:1px solid #594477;
    border-radius:16px;
    overflow:hidden;
    background:linear-gradient(145deg,#282139,#1c1828);
    padding:0 14px 12px 14px;
}
.home-table-wrap h3 { padding:10px 4px 2px 4px; }
@media (max-width: 900px) {
    .home-metric { min-height: 108px; }
}


/* HOME OVERVIEW + DATASET EXPLORER */
.overview-hero {
  padding: 26px 28px 24px; border:1px solid #594477; border-radius:20px;
  background: radial-gradient(ellipse at 88% 8%,rgba(159,91,235,.30),transparent 34%),
              linear-gradient(115deg,#21172f 0%,#191522 58%,#302044 100%);
  margin: 4px 0 20px; position:relative; overflow:hidden;
}
.overview-kicker {color:#c49af7;text-transform:uppercase;letter-spacing:.14em;font-size:.76rem;font-weight:750}
.overview-title {font-size:clamp(2.35rem,4vw,3.5rem);font-weight:850;line-height:1.05;letter-spacing:-.045em;color:#fff;margin:7px 0 5px}
.overview-title span {color:#a66af0}
.overview-subtitle {font-size:1.05rem;color:#e6ddf4;font-weight:600}
.overview-copy {border-left:4px solid #a66af0;padding:5px 0 5px 14px;margin-top:14px;color:#d9cce9;max-width:850px}
.overview-chip {display:inline-block;margin-top:15px;padding:6px 11px;border-radius:999px;background:#39264f;border:1px solid #76529c;color:#e7d7fb;font-size:.78rem;font-weight:650}
.overview-section-title {font-size:1.2rem;font-weight:760;color:#fff;margin:20px 0 10px}
.overview-step {height:100%;min-height:145px;padding:17px;border:1px solid #594477;border-radius:16px;background:linear-gradient(145deg,#2d2440,#1d1929);}
.overview-step-num {color:#bd91f4;font-size:.76rem;font-weight:800;letter-spacing:.12em}
.overview-step-title {color:#fff;font-size:1.04rem;font-weight:750;margin:7px 0}
.overview-step-copy {color:#cfc2df;font-size:.86rem;line-height:1.45}
.overview-method {padding:13px 15px;border-radius:13px;border:1px solid rgba(137,101,174,.55);background:#211b2e;height:100%}
.overview-method strong {color:#fff;display:block;margin-bottom:4px}
.overview-method span {color:#cbbddd;font-size:.82rem}
.dataset-panel {border:1px solid #594477;border-radius:17px;background:linear-gradient(145deg,rgba(42,33,57,.96),rgba(27,23,36,.98));overflow:hidden;margin:5px 0 16px}
.dataset-panel-head {padding:13px 17px;border-bottom:1px solid rgba(130,100,160,.25);font-size:1.08rem;font-weight:750;color:#fff}
.dataset-panel-body {padding:15px 17px}
.dataset-info-row {display:grid;grid-template-columns:42% 58%;gap:8px;padding:10px 3px;border-bottom:1px solid rgba(130,100,160,.22);color:#f3ecfb}
.dataset-info-row:last-child {border-bottom:0}
.dataset-info-label {color:#d6c8e7}.dataset-info-value {color:#fff;font-weight:600}
.dataset-sample-caption {color:#d8c9eb;font-size:.85rem;margin-top:5px}
.dataset-table-wrap {border:1px solid #594477;border-radius:16px;background:linear-gradient(145deg,#282139,#1c1828);padding:5px 14px 12px;overflow:hidden}
.dataset-table-wrap [data-testid="stDataFrame"] {border:0}
@media(max-width:850px){.overview-hero{padding:20px}.dataset-info-row{grid-template-columns:1fr}.overview-step{min-height:unset}}


/* ===== Dataset Explorer: reference-matched UI only ===== */
.dsx-hero {
  position:relative; overflow:visible; margin:12px 0 20px; padding:18px 16px 18px;
  min-height:112px; box-sizing:border-box;
  background:
    radial-gradient(ellipse at 91% 18%,rgba(169,88,239,.22),transparent 29%),
    linear-gradient(105deg,rgba(25,18,40,.98),rgba(35,22,54,.62));
  border:1px solid rgba(116,82,151,.24);
  border-radius:17px;
}
.dsx-title {
  display:block; padding-top:2px; margin:0;
  font-size:clamp(2.15rem,3.6vw,3.15rem); font-weight:850;
  letter-spacing:-.045em; line-height:1.2; color:#fff;
  overflow:visible;
}
.dsx-title span {color:#a65cf0}
.dsx-subtitle {font-size:.98rem;color:#e2d7ef;margin-top:8px;line-height:1.45}
.dsx-metric {
  min-height:132px;height:100%;padding:15px 17px;border:1px solid #604782;border-radius:17px;
  background:linear-gradient(120deg,#39235d 0%,#2b2140 46%,#241d35 100%);
  box-shadow:0 7px 20px rgba(0,0,0,.16);display:flex;flex-direction:column;justify-content:center
}
.dsx-metric-label {font-size:.9rem;font-weight:650;color:#e9ddf6}
.dsx-metric-value {font-size:2.12rem;font-weight:850;line-height:1.15;color:#fff;margin:6px 0 4px}
.dsx-metric-note {font-size:.78rem;color:#d2c3e4;line-height:1.35}
.dsx-panel {height:100%;border:1px solid #604782;border-radius:17px;overflow:hidden;background:linear-gradient(145deg,#2b223c,#1c1829)}
.dsx-panel-head {padding:12px 17px;border-bottom:1px solid rgba(160,124,196,.27);font-size:1.08rem;font-weight:780;color:#fff}
.dsx-panel-body {padding:10px 15px 13px}
.dsx-info-row {display:grid;grid-template-columns:42% 58%;gap:8px;padding:8px 3px;border-bottom:1px solid rgba(160,124,196,.22);font-size:.92rem}
.dsx-info-row:last-child {border-bottom:0}
.dsx-info-label {color:#d9cbe9}.dsx-info-value {color:#fff;font-weight:600}
.dsx-table-panel {border:1px solid #604782;border-radius:17px;overflow:hidden;background:linear-gradient(145deg,#2b223c,#1c1829);height:100%}
.dsx-table-panel .dsx-panel-head {background:rgba(116,75,159,.12)}
.dsx-table-panel .dsx-table-body {padding:7px 12px 12px}
.dsx-table-panel [data-testid="stDataFrame"] {border:0}
.dsx-samples {border:1px solid #604782;border-radius:17px;overflow:hidden;background:linear-gradient(145deg,#2b223c,#1c1829);height:100%}
.dsx-samples-body {padding:12px 12px 14px}
.dsx-sample-img img {border-radius:14px;border:1px solid rgba(190,151,224,.35)}
.dsx-class-pill {display:inline-block;margin-top:-10px;position:relative;padding:4px 18px;border-radius:999px;background:linear-gradient(100deg,#9a45e8,#7e39d5);color:#fff;font-weight:800;font-size:.86rem}
@media(max-width:900px){.dsx-metric{min-height:112px}.dsx-info-row{grid-template-columns:1fr;gap:2px}}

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
# ISIC 2018 GROUND TRUTH SUMMARY (independent from image files)
# ============================================================
@st.cache_data(show_spinner=False)
def load_ground_truth_summary():
    """Membaca CSV Ground Truth ISIC 2018 Task 3 untuk 7 kelas asli.
    Mendukung folder Training_GroundTruth dan Validation_GroundTruth.
    """
    all_classes = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
    roots = [Path("data/ISIC2018"), Path("data"), Path("dataset"), Path(".")]
    csv_files, seen = [], set()
    for root in roots:
        if root.exists():
            for csv_path in root.rglob("*.csv"):
                resolved = str(csv_path.resolve())
                if resolved not in seen and "groundtruth" in str(csv_path).lower():
                    seen.add(resolved)
                    csv_files.append(csv_path)

    training_frames, validation_frames = [], []
    for csv_path in csv_files:
        path_text = str(csv_path).lower()
        try:
            frame = pd.read_csv(csv_path)
        except Exception:
            continue
        normalized = {str(col).strip().upper(): col for col in frame.columns}
        if not all(label in normalized for label in all_classes):
            continue
        frame = frame.copy()
        for label in all_classes:
            frame[normalized[label]] = pd.to_numeric(
                frame[normalized[label]], errors="coerce"
            ).fillna(0)
        if "training" in path_text:
            training_frames.append(frame)
        elif "validation" in path_text:
            validation_frames.append(frame)

    def class_counts(frames):
        if not frames:
            return {label: 0 for label in all_classes}, 0
        combined = pd.concat(frames, ignore_index=True)
        normalized = {str(col).strip().upper(): col for col in combined.columns}
        counts_out = {label: int(combined[normalized[label]].sum()) for label in all_classes}
        return counts_out, int(len(combined))

    train_all, train_rows = class_counts(training_frames)
    val_all, val_rows = class_counts(validation_frames)
    if train_rows == 0 and val_rows == 0:
        return None

    target_classes = ["MEL", "NV", "BKL"]
    train_target = {c: train_all[c] for c in target_classes}
    val_target = {c: val_all[c] for c in target_classes}
    return {
        "all_classes": all_classes,
        "training_all_counts": train_all,
        "validation_all_counts": val_all,
        "all_class_counts": {c: train_all[c] + val_all[c] for c in all_classes},
        "training_counts": train_target,
        "validation_counts": val_target,
        "training_rows": train_rows,
        "validation_rows": val_rows,
        "total_rows": train_rows + val_rows,
        "target_training": sum(train_target.values()),
        "target_validation": sum(val_target.values()),
        "target_total": sum(train_target.values()) + sum(val_target.values()),
    }


@st.cache_data(show_spinner=False)
def count_images_in_folder(folder):
    folder = Path(folder)
    if not folder.exists():
        return 0
    extensions = {".jpg", ".jpeg", ".png"}
    return sum(1 for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in extensions)


ground_truth = load_ground_truth_summary()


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
    st.markdown("""
    <div class="overview-hero">
      <div class="overview-kicker">Deep Learning for Biomedical</div>
      <div class="overview-title">Derma<span>CNN</span></div>
      <div class="overview-subtitle">Skin Lesion Image Processing &amp; CNN Classification</div>
      <div class="overview-copy">
        Platform eksplorasi citra dermatoskopi untuk pemrosesan citra dan klasifikasi
        lesi kulit pada kelas MEL, NV, dan BKL menggunakan pendekatan Convolutional Neural Network.
      </div>
      <div class="overview-chip">ISIC 2018 • Task 3 &nbsp; | &nbsp; MEL · NV · BKL</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="overview-section-title">Alur Sistem DermaCNN</div>', unsafe_allow_html=True)
    workflow = st.columns(4, gap="medium")
    steps = [
        ("01", "▤", "Dataset", "Eksplorasi citra dermatoskopi, informasi dataset, distribusi kelas, dan sampel gambar."),
        ("02", "☷", "Preprocessing", "Pengolahan citra melalui filtering, segmentasi, enhancement, hair removal, dan grayscale."),
        ("03", "✣", "Training CNN", "Persiapan data dan proses pelatihan model untuk mengenali pola lesi kulit."),
        ("04", "▥", "Evaluation", "Pengukuran performa model melalui metrik evaluasi dan visualisasi hasil klasifikasi."),
    ]
    for col, (number, icon, title, desc) in zip(workflow, steps):
        with col:
            st.markdown(
                f'<div class="overview-step"><div class="overview-step-num">{number}</div>'
                f'<div style="font-size:1.45rem;color:#b98af1;margin-top:7px">{icon}</div>'
                f'<div class="overview-step-title">{title}</div>'
                f'<div class="overview-step-copy">{desc}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="overview-section-title">Metode Preprocessing</div>', unsafe_allow_html=True)
    methods = st.columns(5, gap="small")
    method_items = [
        ("◈", "Filtering", "Mean · Median · Gaussian"),
        ("▧", "Segmentation & Masking", "Otsu threshold & morfologi"),
        ("✧", "Enhancement", "Peningkatan kualitas citra"),
        ("✂", "Hair Removal", "Pengurangan artefak rambut"),
        ("◐", "Grayscale", "Konversi citra ke intensitas abu-abu"),
    ]
    for col, (icon, title, desc) in zip(methods, method_items):
        with col:
            st.markdown(
                f'<div class="overview-method"><div style="font-size:1.25rem;color:#b98af1">{icon}</div>'
                f'<strong>{title}</strong><span>{desc}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="overview-section-title">Informasi Penelitian</div>', unsafe_allow_html=True)
    info_cols = st.columns(3, gap="medium")
    research_info = [
        ("Dataset", "ISIC 2018 – Task 3", "Skin lesion / dermoscopic images"),
        ("Kelas Klasifikasi", "MEL · NV · BKL", "Tiga kelas lesi kulit target"),
        ("Pendekatan", "Convolutional Neural Network", "Eksperimen klasifikasi citra medis"),
    ]
    for col, (label, value, note) in zip(info_cols, research_info):
        with col:
            with st.container(border=True):
                st.caption(label)
                st.markdown(f"### {value}")
                st.caption(note)
    st.caption("DermaCNN merupakan prototype penelitian untuk eksperimen pengolahan citra, bukan alat diagnosis medis.")


# ============================================================
# DATASET PAGE
# ============================================================
elif page == "Dataset":
    st.markdown("""
    <div class="dsx-hero">
      <div class="dsx-title">▤ &nbsp; Dataset <span>Explorer</span></div>
      <div class="dsx-subtitle">Eksplorasi citra dermatoskopi, distribusi kelas, dan data gambar yang terbaca.</div>
    </div>
    """, unsafe_allow_html=True)

    all_classes = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
    target_classes = ["MEL", "NV", "BKL"]
    unused_classes = ["BCC", "AKIEC", "DF", "VASC"]

    train_rows = ground_truth["training_rows"] if ground_truth else 0
    val_rows = ground_truth["validation_rows"] if ground_truth else 0
    train_counts = ground_truth["training_counts"] if ground_truth else {c: 0 for c in target_classes}
    val_counts = ground_truth["validation_counts"] if ground_truth else {c: 0 for c in target_classes}
    all_class_counts = ground_truth["all_class_counts"] if ground_truth else {c: 0 for c in all_classes}
    gt_total = ground_truth["total_rows"] if ground_truth else len(df)
    target_total = ground_truth["target_total"] if ground_truth else sum(counts.get(c, 0) for c in target_classes)

    validation_image_count = count_images_in_folder("data/ISIC2018/Validation_Input")
    if validation_image_count == 0:
        validation_image_count = count_images_in_folder("data/ISIC2018/ISIC2018_Task3_Validation_Input")
    if validation_image_count == 0:
        validation_image_count = count_images_in_folder("data/ISIC2018/Validation")

    sample_rows = {}
    for class_code in target_classes:
        class_data = df[df["label"] == class_code] if not df.empty else pd.DataFrame()
        sample_rows[class_code] = class_data.iloc[0] if not class_data.empty else None
    sample_count = sum(row is not None for row in sample_rows.values())

    metric_items = [
        ("Total Data Dataset", f"{gt_total:,}".replace(",", "."),
         f"Training ({train_rows:,}) + Validation ({val_rows:,})".replace(",", ".")
         if ground_truth else "Label yang berhasil dibaca"),
        ("Data Kelas Target (3 Kelas)", f"{target_total:,}".replace(",", "."), "MEL, NV, BKL"),
        ("Gambar Validation", f"{validation_image_count:,}".replace(",", "."), "Dari ZIP Validation Input"),
        ("Gambar untuk Preprocessing", str(sample_count), "(1 MEL, 1 NV, 1 BKL)" if sample_count == 3 else "Sampel citra yang tersedia"),
    ]
    metric_cols = st.columns(4, gap="medium")
    for col, (label, value, note) in zip(metric_cols, metric_items):
        with col:
            st.markdown(
                f'<div class="dsx-metric"><div class="dsx-metric-label">{label}</div>'
                f'<div class="dsx-metric-value">{value}</div>'
                f'<div class="dsx-metric-note">{note}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    info_col, chart_col = st.columns([0.9, 1.35], gap="medium")
    with info_col:
        info_rows = [
            ("▧", "Nama Dataset", "ISIC 2018 – Task 3"),
            ("▱", "Jenis Dataset", "Skin Lesion /<br>Dermoscopic Images"),
            ("♧", "Total Kelas (Dataset Asli)", "7 Kelas"),
            ("✓", "Kelas yang Digunakan", "3 Kelas (MEL, NV, BKL)"),
            ("⊗", "Kelas Tidak Digunakan", "BCC, AKIEC, DF, VASC"),
            ("♙", "Arsitektur Model", "EfficientNet (CNN)"),
            ("▤", "Sumber", "ISIC 2018 Challenge<br><small>(International Skin Imaging Collaboration)</small>"),
        ]
        info_html = "".join(
            f'<div class="dsx-info-row"><div class="dsx-info-label">{icon} &nbsp; {label}</div>'
            f'<div class="dsx-info-value">{value}</div></div>'
            for icon, label, value in info_rows
        )
        st.markdown(
            f'<div class="dsx-panel"><div class="dsx-panel-head">ⓘ &nbsp; Informasi Dataset</div>'
            f'<div class="dsx-panel-body">{info_html}</div></div>',
            unsafe_allow_html=True,
        )

    with chart_col:
        st.markdown(
            '<div class="dsx-panel"><div class="dsx-panel-head">▥ &nbsp; Distribusi Kelas</div>'
            '<div class="dsx-panel-body">',
            unsafe_allow_html=True,
        )
        chart_values = [all_class_counts.get(c, 0) for c in all_classes]
        chart_colors = ["#963df0" if c in target_classes else "#77727f" for c in all_classes]
        fig, ax = plt.subplots(figsize=(8.4, 3.45))
        fig.patch.set_facecolor("#211b30")
        ax.set_facecolor("#211b30")
        bars = ax.bar(all_classes, chart_values, color=chart_colors, width=0.68)
        ax.set_ylabel("Jumlah Gambar", color="#f3eaff")
        ax.tick_params(colors="#eee5fa", labelsize=9)
        ax.spines["bottom"].set_color("#8975a2")
        ax.spines["left"].set_color("#8975a2")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#76658c", alpha=0.22)
        ax.set_axisbelow(True)
        max_value = max(chart_values, default=0)
        ax.set_ylim(0, max_value * 1.2 if max_value else 1)
        for bar, value in zip(bars, chart_values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{value:,}".replace(",", "."), ha="center", va="bottom",
                    color="white", fontweight="bold", fontsize=10)
        from matplotlib.patches import Patch
        ax.legend(handles=[
            Patch(facecolor="#963df0", label="Kelas yang Digunakan (3 Kelas)"),
            Patch(facecolor="#77727f", label="Kelas Lainnya (4 Kelas)"),
        ], loc="upper right", frameon=False, labelcolor="#f3eaff", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True, clear_figure=True)
        plt.close(fig)
        st.markdown('</div></div>', unsafe_allow_html=True)

    st.write("")
    table_col, samples_col = st.columns([1.55, 1], gap="medium")
    with table_col:
        st.markdown(
            '<div class="dsx-table-panel"><div class="dsx-panel-head">▦ &nbsp; Rincian Distribusi Data</div>'
            '<div class="dsx-table-body">',
            unsafe_allow_html=True,
        )
        if ground_truth:
            table_rows = []
            for class_code in target_classes:
                tr, va = train_counts.get(class_code, 0), val_counts.get(class_code, 0)
                table_rows.append({
                    "Kelas": class_code,
                    f"Training ({train_rows:,})".replace(",", "."): f"{tr:,}".replace(",", "."),
                    f"Validation ({val_rows:,})".replace(",", "."): f"{va:,}".replace(",", "."),
                    "Total": f"{tr + va:,}".replace(",", "."),
                })
            table_rows.append({
                "Kelas": "Total (3 Kelas)",
                f"Training ({train_rows:,})".replace(",", "."): f"{ground_truth['target_training']:,}".replace(",", "."),
                f"Validation ({val_rows:,})".replace(",", "."): f"{ground_truth['target_validation']:,}".replace(",", "."),
                "Total": f"{ground_truth['target_total']:,}".replace(",", "."),
            })
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
        else:
            st.warning("CSV Ground Truth belum ditemukan. Tabel menampilkan gambar yang berhasil dibaca.")
            fallback = [{"Kelas": c, "Gambar terbaca": counts.get(c, 0)} for c in target_classes]
            fallback.append({"Kelas": "Total (3 Kelas)", "Gambar terbaca": sum(counts.get(c, 0) for c in target_classes)})
            st.dataframe(pd.DataFrame(fallback), use_container_width=True, hide_index=True)
        st.markdown('</div></div>', unsafe_allow_html=True)

    with samples_col:
        st.markdown(
            '<div class="dsx-samples"><div class="dsx-panel-head">▧ &nbsp; Contoh Citra per Kelas</div>'
            '<div class="dsx-samples-body">',
            unsafe_allow_html=True,
        )
        image_cols = st.columns(3, gap="small")
        for image_col, class_code in zip(image_cols, target_classes):
            with image_col:
                row = sample_rows[class_code]
                if row is not None:
                    sample_img = safe_image(row["path"])
                    if sample_img is not None:
                        st.image(sample_img, use_container_width=True)
                    else:
                        st.caption("Gambar tidak dapat dibuka")
                else:
                    st.caption("Belum tersedia")
                st.markdown(
                    f'<div style="text-align:center"><span class="dsx-class-pill">{class_code}</span></div>',
                    unsafe_allow_html=True,
                )
        st.markdown('</div></div>', unsafe_allow_html=True)

    if ground_truth:
        st.caption(
            f"Ground Truth: {gt_total:,} baris label (Training {train_rows:,} + Validation {val_rows:,}); "
            f"7 kelas asli, dengan kelas target MEL, NV, dan BKL berjumlah {target_total:,}. "
            f"Jumlah citra yang tersedia untuk preprocessing saat ini: {sample_count} sampel."
            .replace(",", ".")
        )
    elif df.empty:
        st.info("Belum ada data gambar yang terbaca. Periksa lokasi folder dataset dan CSV Ground Truth.")
    with st.expander("Lihat indeks gambar yang terbaca"):
        if not df.empty:
            display_cols = [c for c in ["image_id", "label", "class_name", "path"] if c in df.columns]
            st.dataframe(df[display_cols], use_container_width=True, hide_index=True)
        else:
            st.info("Belum ada indeks gambar yang dapat ditampilkan.")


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
    page_header("▧", "Segmentation & Masking", "Segmentasi lesi menggunakan Otsu Thresholding dan operasi morfologi.", "PREPROCESSING • SEGMENTATION")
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
    page_header("◐", "Grayscale", "Konversi citra RGB menjadi intensitas grayscale untuk analisis visual.", "PREPROCESSING • GRAYSCALE")
    if current_image is None:
        st.warning("Pilih gambar dari dataset atau upload gambar terlebih dahulu.")
    else:
        gray = grayscale_image(current_image)
        a, b = st.columns(2)
        with a: show_image(current_image, "Original RGB")
        with b: show_image(gray, "Grayscale")

# ============================================================
# TRAINING — UI ONLY (backend will be connected later)
# ============================================================
elif page == "Training (CNN)":
    page_header(
        ":material/hub:", "Training Model CNN",
        "Konfigurasi pelatihan EfficientNet untuk klasifikasi lesi kulit MEL, NV, dan BKL.",
        "MODEL DEVELOPMENT • CNN",
    )

    # These values are intentionally placeholders. They will be populated from
    # the CSV + image files by the training backend in the next development step.
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    c1.metric("Total data berlabel", "—")
    c2.metric("Kelas target", "3/3")
    c3.metric("Data training digunakan", "—")
    c4.metric("Data validation digunakan", "—")

    left, right = st.columns([1.08, .92], gap="medium")
    with left:
        with st.container(border=True):
            panel_title(":material/bar_chart:", "Distribusi Dataset Target")
            st.caption("Jumlah citra per kelas berdasarkan CSV Ground Truth (training + validation).")
            dist_placeholder = pd.DataFrame({"Jumlah citra": [0, 0, 0]}, index=["MEL", "NV", "BKL"])
            st.bar_chart(dist_placeholder, height=250)
            st.caption("Grafik akan terisi otomatis setelah backend pembacaan CSV dihubungkan.")
    with right:
        with st.container(border=True):
            panel_title(":material/table:", "Ringkasan Pembagian Data")
            s1, s2, s3 = st.columns(3)
            s1.metric("Training CSV", "— rows")
            s2.metric("Validation CSV", "— rows")
            s3.metric("Target data dipilih", "— rows")
            split_preview = pd.DataFrame({
                "Kelas": ["MEL", "NV", "BKL"],
                "Training": ["—", "—", "—"],
                "Validation": ["—", "—", "—"],
                "Total": ["—", "—", "—"],
            })
            st.dataframe(split_preview, use_container_width=True, hide_index=True)
            st.caption("CSV hanya digunakan untuk menghitung label dan pembagian data; daftar seluruh gambar tidak ditampilkan.")

    with st.container(border=True):
        panel_title(":material/settings:", "Konfigurasi Training")
        a1, a2, a3, a4, a5, a6 = st.columns([1.05, 1.05, .8, .8, 1, 1])
        with a1:
            architecture = st.selectbox("Arsitektur", ["EfficientNet"], key="ui_train_arch")
        with a2:
            image_size = st.selectbox("Ukuran citra", ["224 × 224"], key="ui_train_size")
        with a3:
            batch_size = st.selectbox("Batch size", [8, 16, 32], index=2, key="ui_train_batch")
        with a4:
            epochs = st.selectbox("Epochs", [10, 20, 30, 40, 50], index=2, key="ui_train_epochs")
        with a5:
            optimizer = st.selectbox("Optimizer", ["Adam", "SGD", "RMSprop"], key="ui_train_optimizer")
        with a6:
            learning_rate = st.selectbox("Learning rate", ["0.001", "0.0001", "0.00001"], index=1, key="ui_train_lr")
        st.caption(
            f"Arsitektur: {architecture}  •  Input: {image_size}  •  Batch: {batch_size}  •  "
            f"Epochs: {epochs}  •  Optimizer: {optimizer}  •  Learning rate: {learning_rate}"
        )
        if st.button(":material/play_arrow:  Mulai Training", type="primary", use_container_width=True, key="ui_start_training"):
            st.info("UI Training sudah siap. Backend pembacaan CSV, preprocessing batch, training EfficientNet, dan penyimpanan model akan dihubungkan pada tahap berikutnya.")

    with st.container(border=True):
        row_status, row_badge = st.columns([1, 3])
        with row_status:
            panel_title(":material/monitor:", "Status Training")
        with row_badge:
            st.markdown("<div style='padding-top:7px'><span class='info-chip'>Belum dimulai</span></div>", unsafe_allow_html=True)
        st.progress(0, text="Menunggu backend training dihubungkan")

    st.warning(
        "Backend training belum dihubungkan. Angka dataset dan distribusi kelas akan dihitung dari file CSV Ground Truth "
        "serta diverifikasi terhadap file citra yang tersedia — bukan diisi dengan angka contoh."
    )

# ============================================================
# EVALUATION — UI ONLY (backend will be connected later)
# ============================================================
elif page == "Evaluation":
    page_header(
        ":material/analytics:", "Evaluation Model",
        "Evaluasi performa model EfficientNet pada data test untuk kelas MEL, NV, dan BKL.",
        "MODEL PERFORMANCE • EVALUATION",
    )

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    m1.metric("Accuracy", "—")
    m2.metric("Macro Precision", "—")
    m3.metric("Macro Recall", "—")
    m4.metric("Macro F1-score", "—")

    left, right = st.columns([1, 1], gap="medium")
    with left:
        with st.container(border=True):
            panel_title(":material/grid_on:", "Confusion Matrix")
            st.caption("Perbandingan label aktual dan label prediksi pada data test.")
            cm_placeholder = pd.DataFrame(
                [["—", "—", "—"], ["—", "—", "—"], ["—", "—", "—"]],
                index=["Aktual MEL", "Aktual NV", "Aktual BKL"],
                columns=["Prediksi MEL", "Prediksi NV", "Prediksi BKL"],
            )
            st.dataframe(cm_placeholder, use_container_width=True)
    with right:
        with st.container(border=True):
            panel_title(":material/description:", "Classification Report")
            report_placeholder = pd.DataFrame({
                "Kelas": ["MEL", "NV", "BKL", "Macro avg", "Weighted avg"],
                "Precision": ["—"] * 5,
                "Recall": ["—"] * 5,
                "F1-score": ["—"] * 5,
                "Support": ["—"] * 5,
            })
            st.dataframe(report_placeholder, use_container_width=True, hide_index=True)

    with st.container(border=True):
        panel_title(":material/show_chart:", "Kurva Training & Validation")
        chart1, chart2 = st.columns(2, gap="medium")
        with chart1:
            st.markdown("**Accuracy**")
            st.info("Kurva accuracy akan tampil setelah proses training selesai.")
        with chart2:
            st.markdown("**Loss**")
            st.info("Kurva loss akan tampil setelah proses training selesai.")

    with st.container(border=True):
        panel_title(":material/ssid_chart:", "ROC Curve — One-vs-Rest")
        st.info("Kurva ROC dan nilai AUC per kelas akan ditampilkan setelah backend evaluasi dihubungkan.")

    st.warning(
        "Belum ada hasil evaluasi karena backend training dan evaluasi belum dihubungkan. "
        "Halaman ini sudah menyiapkan komponen UI untuk menampilkan metrik, confusion matrix, classification report, dan ROC-AUC."
    )