
"""Dataset loader untuk DermaCNN - ISIC 2018.

Mendukung:
- CSV Ground Truth ISIC
- Klasifikasi 3 kelas: MEL, NV, BKL
- Pencarian gambar otomatis dalam folder repository
- Pencocokan image ID dengan berbagai ekstensi
- Fallback label dari nama file
"""

import re
from pathlib import Path

import pandas as pd
from PIL import Image


# ============================================================
# KONFIGURASI KELAS
# ============================================================

CLASS_CODES = ["MEL", "NV", "BKL"]

CLASS_NAMES = {
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevus",
    "BKL": "Benign Keratosis-like Lesion",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}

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
    ".streamlit",
    ".pytest_cache",
}


# ============================================================
# DIREKTORI
# ============================================================

# Root repository
REPO_ROOT = Path(__file__).resolve().parent.parent

# Direktori dataset utama
DATASET_DIR = REPO_ROOT / "dataset"

# Kandidat lokasi folder gambar ISIC
IMAGE_DIR_CANDIDATES = [
    REPO_ROOT / "ISIC2018_Task3_Training_Input",
    REPO_ROOT / "dataset" / "ISIC2018_Task3_Training_Input",
    REPO_ROOT / "data" / "ISIC2018_Task3_Training_Input",
    REPO_ROOT / "dataset" / "images",
    REPO_ROOT / "data" / "images",
    REPO_ROOT,
]

# Kandidat CSV Ground Truth
CSV_CANDIDATES = [
    REPO_ROOT / "ISIC2018_Task3_Training_GroundTruth.csv",
    REPO_ROOT / "dataset" / "ISIC2018_Task3_Training_GroundTruth.csv",
    REPO_ROOT / "data" / "ISIC2018_Task3_Training_GroundTruth.csv",
]


# Nama file boleh memiliki prefix kelas
# Contoh:
# MEL_ISIC_0024310.jpg
# NV_ISIC_0024310.jpg
# BKL_ISIC_0024310.jpg
_PREFIX_RE = re.compile(
    r"^(MEL|NV|BKL)_",
    re.IGNORECASE,
)


# ============================================================
# HELPER DIREKTORI
# ============================================================

def search_roots():
    """Mengembalikan direktori pencarian dataset tanpa duplikasi."""

    roots = []

    candidates = [
        REPO_ROOT,
        REPO_ROOT / "dataset",
        REPO_ROOT / "data",
        REPO_ROOT / "ISIC2018_Task3_Training_Input",
        REPO_ROOT / "dataset" / "ISIC2018_Task3_Training_Input",
        REPO_ROOT / "data" / "ISIC2018_Task3_Training_Input",
        REPO_ROOT.parent / "ISIC2018_Task3_Training_Input",
    ]

    for folder in candidates:
        folder = Path(folder)

        if folder.exists() and folder.is_dir():
            if folder not in roots:
                roots.append(folder)

    return roots


def get_dataset_directory():
    """Mengambil folder dataset gambar yang tersedia."""

    for folder in IMAGE_DIR_CANDIDATES:
        if folder.exists() and folder.is_dir():
            return folder

    return REPO_ROOT


# ============================================================
# SCAN FILE
# ============================================================

def _walk(root):
    """Iterasi file secara rekursif dengan menghindari folder yang tidak perlu."""

    root = Path(root)

    if not root.exists() or not root.is_dir():
        return

    for current_root, dirs, files in __import__("os").walk(root):

        # Hilangkan folder yang tidak perlu dipindai
        dirs[:] = [
            directory
            for directory in dirs
            if directory not in SKIP_DIRS
        ]

        current_root = Path(current_root)

        for filename in files:
            yield current_root / filename


def scan_images(roots=None):
    """Mengambil seluruh file gambar dari direktori dataset."""

    paths = []

    selected_roots = roots if roots is not None else search_roots()

    visited = set()

    for root in selected_roots:

        root = Path(root)

        if not root.exists():
            continue

        for path in _walk(root):

            if not path.is_file():
                continue

            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            resolved = path.resolve()

            if resolved in visited:
                continue

            visited.add(resolved)
            paths.append(path)

    return sorted(paths)


# ============================================================
# IMAGE MAP
# ============================================================

def build_image_map(roots=None):
    """Membuat mapping image ID ke lokasi file.

    Contoh:
    ISIC_0024310.jpg

    akan memiliki mapping:
    ISIC_0024310 -> path gambar

    Jika nama gambar:
    MEL_ISIC_0024310.jpg

    maka mapping:
    MEL_ISIC_0024310 -> path
    ISIC_0024310 -> path
    """

    image_map = {}

    for path in scan_images(roots):

        image_id = path.stem

        # Mapping nama asli
        image_map.setdefault(image_id, path)

        # Mapping nama tanpa prefix kelas
        short_id = _PREFIX_RE.sub("", image_id)

        if short_id != image_id:
            image_map.setdefault(short_id, path)

    return image_map


# ============================================================
# LABEL DARI NAMA FILE
# ============================================================

def labels_from_filenames(paths):
    """Mengambil label dari prefix nama file.

    Contoh:
    MEL_ISIC_001.jpg -> MEL
    NV_ISIC_002.jpg   -> NV
    BKL_ISIC_003.jpg  -> BKL
    """

    rows = []

    for path in paths:

        match = _PREFIX_RE.match(path.stem)

        if not match:
            continue

        class_code = match.group(1).upper()

        image_id = path.stem[match.end():]

        rows.append({
            "image_id": image_id,
            "label": class_code,
            "source": "nama file",
        })

    return pd.DataFrame(
        rows,
        columns=["image_id", "label", "source"],
    )


# ============================================================
# GROUND TRUTH CSV
# ============================================================

def find_ground_truth_csvs():
    """Mencari CSV Ground Truth yang berisi MEL, NV, dan BKL."""

    found = []

    # Prioritaskan kandidat CSV yang diketahui
    for path in CSV_CANDIDATES:

        if not path.exists() or not path.is_file():
            continue

        try:
            columns = set(
                pd.read_csv(path, nrows=0)
                .columns
                .astype(str)
                .str.strip()
            )

        except Exception:
            continue

        if (
            set(CLASS_CODES).issubset(columns)
            and columns.intersection(ID_COLUMNS)
        ):
            found.append(path)

    # Cari CSV lainnya jika belum ditemukan
    if not found:

        for root in search_roots():

            for path in _walk(root):

                if not path.is_file():
                    continue

                if path.suffix.lower() != ".csv":
                    continue

                if path in found:
                    continue

                try:
                    columns = set(
                        pd.read_csv(path, nrows=0)
                        .columns
                        .astype(str)
                        .str.strip()
                    )

                except Exception:
                    continue

                if (
                    set(CLASS_CODES).issubset(columns)
                    and columns.intersection(ID_COLUMNS)
                ):
                    found.append(path)

    # CSV training diprioritaskan
    found = sorted(
        set(found),
        key=lambda path: (
            "training" not in path.name.lower(),
            path.name.lower(),
        ),
    )

    return found


# ============================================================
# LOAD LABEL
# ============================================================

def load_labels(csv_paths=None):
    """Menghasilkan DataFrame:

    image_id | label | source

    Label utama diperoleh dari Ground Truth CSV.
    Label fallback berasal dari prefix nama file.
    """

    csv_paths = (
        csv_paths
        if csv_paths is not None
        else find_ground_truth_csvs()
    )

    frames = []

    # --------------------------------------------------------
    # Baca CSV Ground Truth
    # --------------------------------------------------------

    for path in csv_paths:

        try:
            source = pd.read_csv(path)

        except Exception:
            continue

        source.columns = (
            source.columns
            .astype(str)
            .str.strip()
        )

        # Cari kolom ID gambar
        id_column = next(
            (
                column
                for column in ID_COLUMNS
                if column in source.columns
            ),
            None,
        )

        # Pastikan CSV memiliki kolom yang dibutuhkan
        if id_column is None:
            continue

        if not set(CLASS_CODES).issubset(source.columns):
            continue

        # Konversi label menjadi angka
        onehot = (
            source[CLASS_CODES]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0)
            .eq(1)
        )

        # Hanya ambil baris dengan tepat satu kelas
        valid = onehot.sum(axis=1) == 1

        if not valid.any():
            continue

        image_ids = (
            source.loc[valid, id_column]
            .astype(str)
            .str.strip()
            .map(lambda value: Path(value).stem)
        )

        labels = onehot.loc[valid].idxmax(axis=1)

        frame = pd.DataFrame({
            "image_id": image_ids,
            "label": labels,
            "source": Path(path).name,
        })

        frames.append(frame)

    # --------------------------------------------------------
    # Fallback label dari nama file
    # --------------------------------------------------------

    filename_labels = labels_from_filenames(
        scan_images()
    )

    if not filename_labels.empty:

        known_ids = set()

        if frames:
            known_ids = set(
                pd.concat(
                    frames,
                    ignore_index=True,
                )["image_id"]
            )

        filename_labels = filename_labels[
            ~filename_labels["image_id"].isin(known_ids)
        ]

        if not filename_labels.empty:
            frames.append(filename_labels)

    # --------------------------------------------------------
    # Gabungkan
    # --------------------------------------------------------

    frames = [
        frame
        for frame in frames
        if not frame.empty
    ]

    if not frames:

        raise FileNotFoundError(
            "Label dataset tidak ditemukan.\n\n"
            "Pastikan CSV Ground Truth ISIC 2018 tersedia "
            "atau gambar memiliki prefix MEL_, NV_, atau BKL_."
        )

    labels = pd.concat(
        frames,
        ignore_index=True,
    )

    # Hapus ID kosong
    labels = labels[
        labels["image_id"].notna()
    ]

    labels = labels[
        labels["image_id"].astype(str).str.lower() != "nan"
    ]

    # Normalisasi label
    labels["label"] = (
        labels["label"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Hanya 3 kelas yang digunakan
    labels = labels[
        labels["label"].isin(CLASS_CODES)
    ]

    # Hindari duplikasi image ID
    labels = labels.drop_duplicates(
        subset="image_id",
        keep="first",
    )

    return labels.reset_index(drop=True)


# ============================================================
# LOAD DATASET INDEX
# ============================================================

def load_dataset_index():
    """Menghasilkan index gambar yang benar-benar tersedia.

    Output:
    image_id | path | label | class_name
    """

    labels = load_labels()

    image_map = build_image_map()

    if not image_map:

        raise FileNotFoundError(
            "Tidak ada file gambar yang ditemukan.\n\n"
            "Pastikan gambar ISIC berada di repository "
            "atau folder dataset."
        )

    # --------------------------------------------------------
    # Cocokkan ID CSV dengan gambar
    # --------------------------------------------------------

    labels = labels[
        labels["image_id"].isin(image_map)
    ].copy()

    if labels.empty:

        raise ValueError(
            "Gambar berhasil ditemukan, tetapi ID gambar "
            "tidak cocok dengan CSV Ground Truth.\n\n"
            "Contoh ID CSV harus cocok dengan nama file "
            "ISIC tanpa ekstensi."
        )

    # --------------------------------------------------------
    # Path gambar
    # --------------------------------------------------------

    labels["path"] = labels["image_id"].map(
        lambda image_id: str(image_map[image_id])
    )

    # --------------------------------------------------------
    # Nama kelas
    # --------------------------------------------------------

    labels["class_name"] = labels["label"].map(
        CLASS_NAMES
    )

    # --------------------------------------------------------
    # Validasi path
    # --------------------------------------------------------

    labels = labels[
        labels["path"].map(
            lambda path: Path(path).exists()
        )
    ]

    # Output final
    return labels[
        [
            "image_id",
            "path",
            "label",
            "class_name",
        ]
    ].reset_index(drop=True)


# ============================================================
# CLASS SUMMARY
# ============================================================

def class_summary(df):
    """Menghitung jumlah gambar per kelas."""

    if (
        df is None
        or df.empty
        or "label" not in df.columns
    ):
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
    """Membuka gambar dengan aman sebagai RGB."""

    try:

        path = Path(path)

        if not path.exists():
            return None

        with Image.open(path) as image:
            return image.convert("RGB")

    except Exception:
        return None


# ============================================================
# SAMPLE PER CLASS
# ============================================================

def sample_for_class(df, code):
    """Mengambil satu gambar valid dari kelas tertentu.

    Return:
        (PIL image, image_id)

    Jika gambar tidak ditemukan:
        (None, None)
    """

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
# FILTER DATASET
# ============================================================

def filter_class(df, code):
    """Mengambil seluruh gambar dari kelas tertentu."""

    if df is None or df.empty:
        return pd.DataFrame()

    if "label" not in df.columns:
        return pd.DataFrame()

    return df[
        df["label"] == code
    ].reset_index(drop=True)


def get_available_classes(df):
    """Mengembalikan kelas yang memiliki gambar."""

    if df is None or df.empty:
        return []

    counts = class_summary(df)

    return [
        code
        for code in CLASS_CODES
        if counts[code] > 0
    ]


# ============================================================
# DATASET STATUS
# ============================================================

def dataset_status(df):
    """Ringkasan kondisi dataset."""

    if df is None or df.empty:

        return {
            "total_images": 0,
            "total_classes": 0,
            "classes": class_summary(df),
        }

    counts = class_summary(df)

    available = [
        code
        for code, count in counts.items()
        if count > 0
    ]

    return {
        "total_images": int(len(df)),
        "total_classes": int(len(available)),
        "classes": counts,
    }
