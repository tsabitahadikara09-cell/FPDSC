
"""Dataset loader DermaCNN - ISIC 2018.

Mendukung:
- Ground Truth CSV ISIC
- 3 kelas: MEL, NV, BKL
- Pencarian gambar otomatis
- Pencocokan image ID
- Label dari CSV
- Fallback label dari nama file
- Compatibility alias untuk app.py
"""

import os
import re
from pathlib import Path

import pandas as pd
from PIL import Image


# ============================================================
# KONFIGURASI KELAS
# ============================================================

CLASS_CODES = ["MEL", "NV", "BKL"]

# Alias yang mungkin digunakan app.py
CLASSES = CLASS_CODES

CLASS_NAMES = {
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevus",
    "BKL": "Benign Keratosis-like Lesion",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

ID_COLUMNS = [
    "image",
    "image_id",
    "image_name",
    "filename",
    "file_name",
]

SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "venv",
    ".venv",
    ".pytest_cache",
    ".mypy_cache",
}


# ============================================================
# DIREKTORI
# ============================================================

REPO_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = REPO_ROOT / "dataset"

CSV_FILENAME = "ISIC2018_Task3_Training_GroundTruth.csv"

PREFIX_RE = re.compile(
    r"^(MEL|NV|BKL)_",
    re.IGNORECASE,
)


# ============================================================
# NORMALISASI IMAGE ID
# ============================================================

def normalize_image_id(value):
    """Normalisasi ID agar CSV dan nama file dapat dicocokkan."""

    if value is None:
        return ""

    value = str(value).strip()

    if value.lower() in {"", "nan", "none"}:
        return ""

    value = Path(value).stem

    value = PREFIX_RE.sub("", value)

    return value.strip()


# ============================================================
# ROOT PENCARIAN
# ============================================================

def search_roots():
    """Mencari direktori yang mungkin berisi dataset."""

    candidates = [
        REPO_ROOT,
        REPO_ROOT / "dataset",
        REPO_ROOT / "data",
        REPO_ROOT / "images",
        REPO_ROOT / "ISIC2018_Task3_Training_Input",
        REPO_ROOT / "dataset" / "ISIC2018_Task3_Training_Input",
        REPO_ROOT / "data" / "ISIC2018_Task3_Training_Input",
        REPO_ROOT.parent / "ISIC2018_Task3_Training_Input",
    ]

    roots = []
    seen = set()

    for folder in candidates:

        folder = Path(folder)

        if not folder.is_dir():
            continue

        try:
            resolved = folder.resolve()
        except Exception:
            resolved = folder

        if resolved in seen:
            continue

        seen.add(resolved)
        roots.append(folder)

    return roots


# ============================================================
# WALK DIRECTORY
# ============================================================

def _walk(root):
    """Iterasi direktori secara aman."""

    root = Path(root)

    if not root.exists() or not root.is_dir():
        return

    for current_root, dirs, files in os.walk(root):

        # Jangan masuk folder yang tidak diperlukan
        dirs[:] = [
            directory
            for directory in dirs
            if directory not in SKIP_DIRS
        ]

        current_root = Path(current_root)

        for filename in files:
            yield current_root / filename


# ============================================================
# SCAN GAMBAR
# ============================================================

def scan_images(roots=None):
    """Mencari seluruh gambar yang tersedia."""

    paths = []
    visited = set()

    selected_roots = roots if roots is not None else search_roots()

    for root in selected_roots:

        root = Path(root)

        if not root.is_dir():
            continue

        for path in _walk(root):

            if not path.is_file():
                continue

            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                resolved = path.resolve()
            except Exception:
                resolved = path

            if resolved in visited:
                continue

            visited.add(resolved)
            paths.append(path)

    return sorted(paths, key=lambda p: p.name.lower())


# ============================================================
# IMAGE MAP
# ============================================================

def build_image_map(roots=None):
    """Mapping image ID -> path gambar."""

    image_map = {}

    for path in scan_images(roots):

        original_id = path.stem
        normalized_id = normalize_image_id(original_id)

        # ID asli
        image_map.setdefault(original_id, path)

        # ID tanpa prefix kelas
        if normalized_id:
            image_map.setdefault(normalized_id, path)

    return image_map


# ============================================================
# PENCARIAN CSV
# ============================================================

def find_ground_truth_csvs():
    """Mencari CSV Ground Truth ISIC."""

    found = []
    visited = set()

    # Kandidat utama
    candidates = [
        REPO_ROOT / CSV_FILENAME,
        REPO_ROOT / "dataset" / CSV_FILENAME,
        REPO_ROOT / "data" / CSV_FILENAME,
        REPO_ROOT / "ISIC2018_Task3_Training_GroundTruth.csv",
    ]

    # CSV kandidat tambahan dari folder repository
    for root in search_roots():

        for path in _walk(root):

            if not path.is_file():
                continue

            if path.suffix.lower() != ".csv":
                continue

            candidates.append(path)

    for path in candidates:

        path = Path(path)

        if not path.is_file():
            continue

        try:
            resolved = path.resolve()
        except Exception:
            resolved = path

        if resolved in visited:
            continue

        visited.add(resolved)

        try:
            columns = set(
                pd.read_csv(path, nrows=0)
                .columns
                .astype(str)
                .str.strip()
            )
        except Exception:
            continue

        # CSV harus memiliki kolom kelas dan ID gambar
        if (
            set(CLASS_CODES).issubset(columns)
            and any(column in columns for column in ID_COLUMNS)
        ):
            found.append(path)

    # Prioritas Ground Truth ISIC Training
    found.sort(
        key=lambda path: (
            "training" not in path.name.lower(),
            path.name.lower(),
        )
    )

    return found


# ============================================================
# LABEL DARI NAMA FILE
# ============================================================

def labels_from_filenames(paths):
    """Membaca label dari prefix nama file."""

    rows = []

    for path in paths:

        match = PREFIX_RE.match(path.stem)

        if not match:
            continue

        label = match.group(1).upper()

        image_id = normalize_image_id(path.stem)

        if not image_id:
            continue

        rows.append({
            "image_id": image_id,
            "label": label,
            "source": "filename",
        })

    return pd.DataFrame(
        rows,
        columns=["image_id", "label", "source"],
    )


# ============================================================
# LOAD LABEL CSV
# ============================================================

def load_labels(csv_paths=None):
    """Mengambil label dari Ground Truth ISIC.

    Output:
        image_id
        label
        source
    """

    if csv_paths is None:
        csv_paths = find_ground_truth_csvs()

    frames = []

    # --------------------------------------------------------
    # CSV Ground Truth
    # --------------------------------------------------------

    for csv_path in csv_paths:

        try:
            source = pd.read_csv(csv_path)
        except Exception:
            continue

        source.columns = (
            source.columns
            .astype(str)
            .str.strip()
            )

        id_column = next(
            (
                column
                for column in ID_COLUMNS
                if column in source.columns
            ),
            None,
        )

        if id_column is None:
            continue

        if not set(CLASS_CODES).issubset(source.columns):
            continue

        # Konversi kolom kelas menjadi numeric
        onehot = (
            source[CLASS_CODES]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0)
        )

        # Satu kelas harus bernilai 1
        onehot = onehot.eq(1)

        # Hindari label ambigu
        valid = onehot.sum(axis=1) == 1

        if not valid.any():
            continue

        valid_ids = (
            source.loc[valid, id_column]
            .astype(str)
            .map(normalize_image_id)
        )

        valid_labels = (
            onehot.loc[valid]
            .idxmax(axis=1)
        )

        frame = pd.DataFrame({
            "image_id": valid_ids,
            "label": valid_labels,
            "source": Path(csv_path).name,
        })

        frame = frame[
            frame["image_id"].astype(str).str.len() > 0
        ]

        if not frame.empty:
            frames.append(frame)

    # --------------------------------------------------------
    # Fallback dari nama file
    # --------------------------------------------------------

    filename_labels = labels_from_filenames(
        scan_images()
    )

    if not filename_labels.empty:

        known_ids = set()

        if frames:

            existing = pd.concat(
                frames,
                ignore_index=True,
            )

            known_ids = set(
                existing["image_id"]
            )

        filename_labels = filename_labels[
            ~filename_labels["image_id"].isin(known_ids)
        ]

        if not filename_labels.empty:
            frames.append(filename_labels)

    # --------------------------------------------------------
    # Gabungkan hasil
    # --------------------------------------------------------

    if not frames:

        raise FileNotFoundError(
            "Ground Truth tidak ditemukan.\n"
            "Pastikan CSV ISIC 2018 Training Ground Truth "
            "berada di repository."
        )

    labels = pd.concat(
        frames,
        ignore_index=True,
    )

    labels["image_id"] = (
        labels["image_id"]
        .astype(str)
        .map(normalize_image_id)
    )

    labels["label"] = (
        labels["label"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Hanya kelas yang digunakan
    labels = labels[
        labels["label"].isin(CLASS_CODES)
    ]

    labels = labels[
        labels["image_id"].astype(str).str.len() > 0
    ]

    # Hapus ID duplikat
    labels = labels.drop_duplicates(
        subset=["image_id"],
        keep="first",
    )

    return labels.reset_index(drop=True)


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset_index():
    """Membuat dataset index gambar valid."""

    labels = load_labels()

    image_map = build_image_map()

    if not image_map:

        raise FileNotFoundError(
            "Tidak ditemukan gambar ISIC.\n"
            "Pastikan file JPG, JPEG, atau PNG berada "
            "di dalam repository atau folder dataset."
        )

    # --------------------------------------------------------
    # Cocokkan ID gambar dengan file yang tersedia
    # --------------------------------------------------------

    labels = labels[
        labels["image_id"].isin(image_map)
    ].copy()

    if labels.empty:

        raise ValueError(
            "Gambar ditemukan tetapi ID tidak cocok dengan "
            "Ground Truth CSV.\n"
            "Periksa nama file gambar dan kolom image "
            "di CSV."
        )

    # --------------------------------------------------------
    # Mapping path
    # --------------------------------------------------------

    labels["path"] = labels["image_id"].map(
        lambda image_id: str(image_map[image_id])
    )

    # --------------------------------------------------------
    # Mapping nama kelas
    # --------------------------------------------------------

    labels["class_name"] = labels["label"].map(
        CLASS_NAMES
    )

    # --------------------------------------------------------
    # Validasi file
    # --------------------------------------------------------

    labels = labels[
        labels["path"].map(
            lambda path: Path(path).is_file()
        )
    ]

    # --------------------------------------------------------
    # Dataset final
    # --------------------------------------------------------

    return labels[
        [
            "image_id",
            "path",
            "label",
            "class_name",
        ]
    ].reset_index(drop=True)


# ============================================================
# SUMMARY KELAS
# ============================================================

def class_summary(df):
    """Menghitung jumlah gambar setiap kelas."""

    if df is None or df.empty:
        return {
            code: 0
            for code in CLASS_CODES
        }

    if "label" not in df.columns:
        return {
            code: 0
            for code in CLASS_CODES
        }

    counts = df["label"].value_counts()

    return {
        code: int(counts.get(code, 0))
        for code in CLASS_CODES
    }


# ============================================================
# IMAGE LOADER
# ============================================================

def sample_image(path):
    """Membaca gambar dan mengubahnya menjadi RGB."""

    try:

        path = Path(path)

        if not path.exists():
            return None

        with Image.open(path) as image:
            return image.convert("RGB")

    except Exception:
        return None


# ============================================================
# SAMPLE PER KELAS
# ============================================================

def sample_for_class(df, code):
    """Mengambil satu gambar valid dari kelas."""

    if df is None or df.empty:
        return None, None

    if "label" not in df.columns:
        return None, None

    subset = df[
        df["label"] == code
    ]

    if subset.empty:
        return None, None

    for _, row in subset.iterrows():

        image = sample_image(
            row["path"]
        )

        if image is not None:
            return image, row["image_id"]

    return None, None


# ============================================================
# FILTER KELAS
# ============================================================

def filter_class(df, code):
    """Mengambil gambar berdasarkan kelas."""

    if df is None or df.empty:
        return pd.DataFrame()

    if "label" not in df.columns:
        return pd.DataFrame()

    return df[
        df["label"] == code
    ].reset_index(drop=True)


# ============================================================
# KELAS YANG TERSEDIA
# ============================================================

def get_available_classes(df):
    """Mengembalikan kelas yang memiliki gambar."""

    counts = class_summary(df)

    return [
        code
        for code in CLASS_CODES
        if counts.get(code, 0) > 0
    ]


# ============================================================
# STATUS DATASET
# ============================================================

def dataset_status(df):
    """Ringkasan status dataset."""

    counts = class_summary(df)

    available_classes = [
        code
        for code in CLASS_CODES
        if counts.get(code, 0) > 0
    ]

    total_images = (
        int(len(df))
        if df is not None
        else 0
    )

    return {
        "total_images": total_images,
        "total_classes": len(available_classes),
        "classes": counts,
    }


# ============================================================
# COMPATIBILITY ALIASES
# ============================================================
# Alias untuk app.py yang menggunakan nama berbeda.

CLASSES = CLASS_CODES

load_dataset = load_dataset_index
load_data = load_dataset_index
get_dataset = load_dataset_index
