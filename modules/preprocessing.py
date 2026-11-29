import cv2
import numpy as np

PREPROCESS_PAGES = [
    "Filtering",
    "Segmentation & Masking",
    "Enhancement",
    "Hair Removal",
    "Grayscale",
]

FILTER_TYPES = ["Mean Filter", "Median Filter", "Gaussian Filter"]

METHOD_DESCRIPTIONS = {
    "Original": "Citra RGB asli sebagai pembanding.",
    "Filtering": "Mengurangi noise dengan Mean, Median, atau Gaussian Filter.",
    "Mean Filter": "Mengganti tiap piksel dengan rata-rata piksel di sekitarnya. Hasilnya halus tetapi tepi ikut mengabur.",
    "Median Filter": "Mengganti tiap piksel dengan nilai tengah piksel tetangga. Bagus untuk noise salt-and-pepper dan menjaga tepi.",
    "Gaussian Filter": "Smoothing dengan bobot Gaussian: piksel yang dekat pusat kernel berpengaruh lebih besar.",
    "Segmentation & Masking": "Memisahkan lesi dari kulit dengan Otsu thresholding dan operasi morfologi. Lesi menjadi blok putih, sekitarnya hitam.",
    "Enhancement": "Meningkatkan kontras lokal dengan CLAHE pada kanal luminance (LAB).",
    "Hair Removal": "Mendeteksi rambut dengan Black Hat morphology, membuat mask rambut, lalu mengisinya dengan inpainting. Hanya piksel rambut yang diubah.",
    "Grayscale": "Mengubah citra RGB menjadi grayscale.",
}


def _odd(n, minimum=3):
    n = max(int(round(n)), minimum)
    return n if n % 2 == 1 else n + 1


def _ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def to_rgb(image):
    """PIL / NumPy -> RGB uint8 contiguous."""
    if hasattr(image, "convert"):
        image = image.convert("RGB")
    arr = np.asarray(image)

    if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
        arr = cv2.cvtColor(arr.reshape(arr.shape[:2]), cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)

    if arr.dtype != np.uint8:
        if arr.max() <= 1:
            arr = arr * 255
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


# ---------------------------------------------------------------- Filtering
def apply_filter(image, filter_type="Gaussian Filter", kernel_size=5):
    arr = to_rgb(image)
    k = _odd(kernel_size)

    if filter_type == "Mean Filter":
        return cv2.blur(arr, (k, k))
    if filter_type == "Median Filter":
        return cv2.medianBlur(arr, k)
    if filter_type == "Gaussian Filter":
        return cv2.GaussianBlur(arr, (k, k), 0)
    raise ValueError(f"Filter tidak dikenal: {filter_type}")


# ------------------------------------------------- Segmentation & Masking
def _fill_holes(mask):
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inverse = cv2.bitwise_not(padded)
    flood = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(inverse, flood, (0, 0), 0)  # sisa putih = lubang di dalam lesi
    return cv2.bitwise_or(padded, inverse)[1:-1, 1:-1]


def segment_image(image):
    """Return (mask, segmented). Mask: lesi 255 (putih), sekitar 0 (hitam)."""
    arr = to_rgb(image)
    h, w = arr.shape[:2]

    # Bekerja di resolusi kecil supaya mask halus dan cepat
    scale = min(1.0, 400 / max(h, w))
    small = cv2.resize(arr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else arr
    sh, sw = small.shape[:2]
    side = min(sh, sw)

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(cv2.medianBlur(gray, 7), (_odd(side * 0.03),) * 2, 0)

    # Vignette hitam di tepi foto dermoskopi jangan ikut dihitung sebagai lesi
    dark = (smooth < 30).astype(np.uint8)
    _, comp = cv2.connectedComponents(dark, connectivity=8)
    edge_ids = np.unique(np.concatenate([comp[0, :], comp[-1, :], comp[:, 0], comp[:, -1]]))
    edge_ids = edge_ids[edge_ids != 0]
    vignette = np.isin(comp, edge_ids).astype(np.uint8)
    vignette = cv2.dilate(vignette, _ellipse(_odd(side * 0.04)))
    valid = vignette == 0
    if valid.mean() < 0.1:
        valid = np.ones_like(valid)

    # Otsu hanya pada piksel valid; area gelap (lesi) -> putih
    thr, _ = cv2.threshold(smooth[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (((smooth <= thr) & valid).astype(np.uint8)) * 255

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(_odd(side * 0.04)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse(_odd(side * 0.02)))
    mask = _fill_holes(mask)

    # Ambil satu komponen: besar, dekat pusat, dan tidak menempel tepi
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best, best_score, fallback, fallback_score = None, 0.0, None, 0.0
    center = np.array([sw / 2, sh / 2])
    half_diag = np.hypot(sw, sh) / 2
    for i in range(1, count):
        x, y, cw, ch, area = stats[i]
        if area < 0.003 * sh * sw:
            continue
        score = area * (1 - 0.6 * np.linalg.norm(centroids[i] - center) / half_diag)
        touches = x == 0 or y == 0 or x + cw >= sw or y + ch >= sh
        if not touches and score > best_score:
            best, best_score = i, score
        if score > fallback_score:
            fallback, fallback_score = i, score
    chosen = best if best is not None else fallback

    clean = np.zeros_like(mask)
    if chosen is not None:
        clean[labels == chosen] = 255

    # Haluskan kontur, lalu kembalikan ke ukuran asli
    k = _odd(side * 0.04)
    clean = cv2.threshold(cv2.GaussianBlur(clean, (k, k), 0), 127, 255, cv2.THRESH_BINARY)[1]
    if scale < 1:
        clean = cv2.resize(clean, (w, h), interpolation=cv2.INTER_LINEAR)
        clean = cv2.threshold(clean, 127, 255, cv2.THRESH_BINARY)[1]

    segmented = cv2.bitwise_and(arr, arr, mask=clean)
    return clean, segmented


# ------------------------------------------------------------ Hair Removal
def hair_removal_steps(image, kernel_size=17, threshold=25, inpaint_radius=3):
    """Return dict: original, blackhat, mask, hair_removed, hair_percent.

    Mask hanya berisi struktur gelap yang TIPIS dan PANJANG (rambut), sehingga
    tekstur kulit dan pigmen lesi tidak ikut di-inpaint (itu penyebab hasil blur).
    """
    arr = to_rgb(image)
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (_odd(kernel_size), _odd(kernel_size)))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    blackhat_display = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)

    raw = (blackhat > threshold).astype(np.uint8) * 255

    # Buang bagian tebal (bercak pigmen / tekstur), sisakan garis tipis
    thick = cv2.morphologyEx(raw, cv2.MORPH_OPEN, _ellipse(5))
    thin = cv2.subtract(raw, thick)

    # Rambut itu panjang dan ramping: simpan sebagai "seed"
    min_len = max(20, int(0.06 * max(h, w)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
    seeds = np.zeros_like(raw)
    for i in range(1, count):
        cw, ch, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        length = np.hypot(cw, ch)
        if length >= min_len and area / length <= 5:
            seeds[labels == i] = 255

    # Sambung bagian rambut yang melewati lesi gelap (tepat di sekitar seed saja)
    near_seed = cv2.dilate(seeds, _ellipse(5))
    mask = cv2.bitwise_or(seeds, cv2.bitwise_and(raw, near_seed))
    mask = cv2.dilate(mask, _ellipse(3))

    # Inpainting hanya mengubah piksel di dalam mask
    hair_removed = cv2.inpaint(arr, mask, int(inpaint_radius), cv2.INPAINT_TELEA)

    return {
        "original": arr,
        "blackhat": blackhat_display,
        "mask": mask,
        "hair_removed": hair_removed,
        "hair_percent": float((mask > 0).mean() * 100),
    }


# ------------------------------------------------------------- Enhancement
def enhance_image(image, clip_limit=2.0, tile_size=8):
    arr = to_rgb(image)
    l, a, b = cv2.split(cv2.cvtColor(arr, cv2.COLOR_RGB2LAB))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile_size, tile_size))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2RGB)


# --------------------------------------------------------------- Grayscale
def grayscale_image(image):
    gray = cv2.cvtColor(to_rgb(image), cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


# -------------------------------------------------------------- Dispatcher
def preprocess_image(image, method, **options):
    """Satu citra RGB hasil preprocessing (dipakai juga oleh training)."""
    arr = to_rgb(image)

    if method == "Original":
        return arr
    if method == "Filtering":
        return apply_filter(arr, options.get("filter_type", "Gaussian Filter"), options.get("kernel_size", 5))
    if method in FILTER_TYPES:
        return apply_filter(arr, method, options.get("kernel_size", 5))
    if method == "Segmentation & Masking":
        return segment_image(arr)[1]
    if method == "Enhancement":
        return enhance_image(arr, options.get("clip_limit", 2.0))
    if method == "Hair Removal":
        return hair_removal_steps(
            arr,
            options.get("kernel_size", 17),
            options.get("threshold", 25),
            options.get("inpaint_radius", 3),
        )["hair_removed"]
    if method == "Grayscale":
        return grayscale_image(arr)
    raise ValueError(f"Metode tidak dikenal: {method}")
