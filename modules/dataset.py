"""Pencarian CSV ground truth + gambar, dan pembuatan indeks dataset."""

import re
from pathlib import Path

import pandas as pd
from PIL import Image

CLASS_CODES = ["MEL", "NV", "BKL"]

CLASS_NAMES = {
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevus",
    "BKL": "Benign Keratosis-like Lesion",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ID_COLUMNS = ["image", "image_id", "image_name", "filename", "file_name"]
SKIP_DIRS = {".git", "__pycache__", "node_modules", "venv", ".venv"}

# Folder repo (modules/ -> root repo). Di Streamlit Cloud: /mount/src/<nama-repo>
REPO_ROOT = Path(__file__).resolve().parent.parent

# Nama file gambar boleh berawalan kelas, mis. "MEL_ISIC_0024310.jpg"
_PREFIX_RE = re.compile(r"^(MEL|NV|BKL)_", re.IGNORECASE)


def search_roots():
    roots = [REPO_ROOT]
    local = REPO_ROOT.parent / "ISIC2018_Task3_Training_Input"
    if local.is_dir():
        roots.append(local)
    return roots


def _walk(root):
    for path in Path(root).rglob("*"):
        if SKIP_DIRS.intersection(path.parts):
            continue
        yield path


def find_ground_truth_csvs():
    """Semua CSV yang punya kolom ID gambar + MEL, NV, BKL (training dulu)."""
    found = []
    for root in search_roots():
        for path in _walk(root):
            if not (path.is_file() and path.suffix.lower() == ".csv"):
                continue
            try:
                cols = set(pd.read_csv(path, nrows=0).columns.astype(str).str.strip())
            except Exception:
                continue
            if set(CLASS_CODES).issubset(cols) and cols.intersection(ID_COLUMNS):
                found.append(path)
    found = sorted(set(found), key=lambda p: ("training" not in p.name.lower(), p.name))
    return found


def scan_images(roots=None):
    """Semua file gambar (.jpg/.jpeg/.png) di dalam repo."""
    paths = []
    for root in roots or search_roots():
        if Path(root).exists():
            paths.extend(p for p in _walk(root) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    return paths


def build_image_map(roots=None):
    """{image_id: path}. 'MEL_ISIC_001' juga didaftarkan sebagai 'ISIC_001'."""
    image_map = {}
    for path in scan_images(roots):
        image_map.setdefault(path.stem, path)
        short = _PREFIX_RE.sub("", path.stem)
        if short != path.stem:
            image_map.setdefault(short, path)
    return image_map


def labels_from_filenames(paths):
    """Cadangan bila CSV tidak ada: label dibaca dari awalan nama file (MEL_ / NV_ / BKL_)."""
    rows = []
    for path in paths:
        match = _PREFIX_RE.match(path.stem)
        if match:
            rows.append({
                "image_id": path.stem[match.end():],
                "label": match.group(1).upper(),
                "source": "nama file",
            })
    return pd.DataFrame(rows, columns=["image_id", "label", "source"])


def load_labels(csv_paths=None):
    """DataFrame[image_id, label, source].

    Utama: CSV Ground Truth (baris dengan tepat satu kelas aktif di MEL/NV/BKL).
    Cadangan: awalan nama file gambar, untuk gambar yang tidak ada di CSV.
    """
    csv_paths = csv_paths if csv_paths is not None else find_ground_truth_csvs()

    frames = []
    for path in csv_paths:
        source = pd.read_csv(path)
        source.columns = source.columns.astype(str).str.strip()
        id_col = next((c for c in ID_COLUMNS if c in source.columns), None)
        if id_col is None or not set(CLASS_CODES).issubset(source.columns):
            continue

        onehot = source[CLASS_CODES].apply(pd.to_numeric, errors="coerce").fillna(0).eq(1)
        valid = onehot.sum(axis=1) == 1

        frames.append(pd.DataFrame({
            "image_id": source.loc[valid, id_col].astype(str).str.strip().map(lambda v: Path(v).stem),
            "label": onehot.loc[valid].idxmax(axis=1),
            "source": Path(path).name,
        }))

    from_files = labels_from_filenames(scan_images())
    if not from_files.empty:
        known = set(pd.concat(frames)["image_id"]) if frames else set()
        frames.append(from_files[~from_files["image_id"].isin(known)])

    frames = [f for f in frames if not f.empty]
    if not frames:
        raise FileNotFoundError(
            "Label tidak ditemukan. Taruh CSV Ground Truth ISIC Task 3 di repo, "
            "atau beri nama gambar berawalan MEL_ / NV_ / BKL_ (mis. MEL_ISIC_0024310.jpg)."
        )

    labels = pd.concat(frames, ignore_index=True)
    labels = labels[labels["image_id"].str.lower() != "nan"]
    return labels.drop_duplicates("image_id").reset_index(drop=True)


def load_dataset_index():
    """Gambar yang benar-benar ada di disk dan punya label MEL/NV/BKL."""
    labels = load_labels()
    image_map = build_image_map()

    if not image_map:
        raise FileNotFoundError(
            "Belum ada file gambar (.jpg/.png) di repo. Upload contoh gambar ke repo "
            "atau gunakan opsi Upload di halaman preprocessing."
        )

    labels = labels[labels["image_id"].isin(image_map)].copy()
    if labels.empty:
        raise ValueError(
            "Ada file gambar, tetapi tidak ada yang namanya cocok dengan CSV "
            "(mis. ISIC_0024310.jpg)."
        )

    labels["path"] = labels["image_id"].map(lambda i: str(image_map[i]))
    labels["class_name"] = labels["label"].map(CLASS_NAMES)
    return labels[["image_id", "path", "label", "class_name"]].reset_index(drop=True)


def class_summary(df):
    counts = df["label"].value_counts() if "label" in df.columns and len(df) else {}
    return {code: int(counts.get(code, 0)) for code in CLASS_CODES}


def sample_image(path):
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def sample_for_class(df, code):
    """(PIL image, image_id) pertama untuk satu kelas, atau (None, None)."""
    subset = df[df["label"] == code] if len(df) else df
    for _, row in subset.iterrows():
        image = sample_image(row["path"])
        if image is not None:
            return image, row["image_id"]
    return None, None
