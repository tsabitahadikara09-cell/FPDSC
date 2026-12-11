"""Loader khusus dataset eksperimen ISIC 2018 Task 3 (MEL, NV, BCC).

Tidak mengubah loader dataset preprocessing yang tetap menggunakan kelas MEL/NV/BKL.
Hanya gambar yang benar-benar ditemukan yang dihitung sebagai data tersedia.
"""
from pathlib import Path
import os
import pandas as pd

TRAIN_CLASSES = ["MEL", "NV", "BCC"]
TRAIN_CLASS_NAMES = {"MEL": "Melanoma", "NV": "Melanocytic Nevus", "BCC": "Basal Cell Carcinoma"}
ROOT = Path(__file__).resolve().parents[2]
CSV_NAME = "ISIC2018_Task3_Training_GroundTruth.csv"
IMAGE_DIR_CANDIDATES = [
    ROOT / "data" / "ISIC2018" / "Training_Input",
    ROOT / "data" / "ISIC2018" / "ISIC2018_Task3_Training_Input",
    ROOT / "data" / "ISIC2018" / "ISIC2018_Task3_Training_Images",
    ROOT / "data" / "ISIC2018",
    ROOT / "ISIC2018_Task3_Training_Input",
    ROOT / "dataset" / "ISIC2018" / "Training_Input",
    ROOT / "dataset" / "ISIC2018_Task3_Training_Input",
]
CSV_CANDIDATES = [
    ROOT / "data" / "ISIC2018" / CSV_NAME,
    ROOT / "data" / CSV_NAME,
    ROOT / "dataset" / CSV_NAME,
    ROOT / CSV_NAME,
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def find_ground_truth_csv():
    for path in CSV_CANDIDATES:
        if path.is_file():
            return path
    # bounded recursive search under data/ISIC2018 only
    search_root = ROOT / "data" / "ISIC2018"
    if search_root.exists():
        for path in search_root.rglob("*.csv"):
            if path.name.lower() == CSV_NAME.lower():
                return path
    return None

def find_image_roots():
    roots = [p for p in IMAGE_DIR_CANDIDATES if p.is_dir()]
    # If the canonical Training_Input directory exists, prefer it exclusively.
    canonical = [p for p in roots if p.name.lower() in {"training_input", "isic2018_task3_training_input", "isic2018_task3_training_images"}]
    return canonical[:1] if canonical else roots

def _image_map():
    mapping = {}
    for root in find_image_roots():
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                mapping.setdefault(path.stem, path)
    return mapping

def load_isic2018_training_dataset():
    """Return (DataFrame, error). Kolom: image_id,path,label,class_name."""
    csv_path = find_ground_truth_csv()
    if csv_path is None:
        return pd.DataFrame(), f"Ground Truth CSV belum ditemukan. Letakkan {CSV_NAME} di data/ISIC2018/."
    roots = find_image_roots()
    if not roots:
        return pd.DataFrame(), "Folder gambar training ISIC 2018 belum ditemukan. Letakkan seluruh gambar di data/ISIC2018/Training_Input/."
    try:
        labels = pd.read_csv(csv_path)
    except Exception as exc:
        return pd.DataFrame(), f"CSV Ground Truth tidak dapat dibaca: {exc}"
    labels.columns = labels.columns.astype(str).str.strip()
    id_col = next((c for c in ["image", "image_id", "image_name", "filename"] if c in labels.columns), None)
    missing = [c for c in TRAIN_CLASSES if c not in labels.columns]
    if id_col is None or missing:
        return pd.DataFrame(), f"Format CSV tidak sesuai. Kolom ID dan kolom {TRAIN_CLASSES} harus tersedia. Kolom yang kurang: {missing}."
    onehot = labels[TRAIN_CLASSES].apply(pd.to_numeric, errors="coerce").fillna(0).eq(1)
    valid = onehot.sum(axis=1).eq(1)
    selected = pd.DataFrame({
        "image_id": labels.loc[valid, id_col].astype(str).str.strip().map(lambda x: Path(x).stem),
        "label": onehot.loc[valid].idxmax(axis=1).values,
    })
    selected = selected[selected.label.isin(TRAIN_CLASSES)].drop_duplicates("image_id")
    images = _image_map()
    selected["path"] = selected.image_id.map(lambda image_id: str(images[image_id]) if image_id in images else None)
    total_labeled = len(selected)
    selected = selected[selected.path.notna()].copy()
    selected["class_name"] = selected.label.map(TRAIN_CLASS_NAMES)
    selected = selected[["image_id", "path", "label", "class_name"]].reset_index(drop=True)
    if selected.empty:
        return selected, f"Label MEL/NV/BCC ditemukan ({total_labeled} baris), tetapi tidak ada file gambar yang cocok. Periksa nama file dan folder Training_Input."
    return selected, None

def training_class_summary(df):
    if df is None or df.empty:
        return {c: 0 for c in TRAIN_CLASSES}
    counts = df.label.value_counts().to_dict()
    return {c: int(counts.get(c, 0)) for c in TRAIN_CLASSES}
