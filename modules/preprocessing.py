import cv2
import numpy as np

PREPROCESS_PAGES = ["Filtering", "Segmentation & Masking", "Enhancement", "Hair Removal", "Grayscale"]
FILTER_TYPES = ["Mean Filter", "Median Filter", "Gaussian Filter"]
METHOD_DESCRIPTIONS = {
    "Original": "Citra RGB asli sebagai pembanding.",
    "Filtering": "Mengurangi noise menggunakan Mean, Median, atau Gaussian Filter.",
    "Mean Filter": "Menghaluskan citra dengan rata-rata piksel tetangga.",
    "Median Filter": "Mengurangi noise impulsif dan relatif mempertahankan tepi.",
    "Gaussian Filter": "Smoothing dengan pembobotan Gaussian.",
    "Segmentation & Masking": "Mask lesi menggunakan Otsu dan pembersihan morfologi; segmentasi ditampilkan pada RGB dengan kontur merah.",
    "Enhancement": "Peningkatan kontras lokal menggunakan CLAHE pada kanal luminance.",
    "Hair Removal": "Deteksi rambut gelap dengan Black-Hat dan inpainting.",
    "Grayscale": "Konversi citra RGB menjadi grayscale.",
}



def to_rgb(image):
    if hasattr(image, "convert"):
        image = image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = cv2.cvtColor(arr[..., 0], cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1:
            arr = arr * 255
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _odd(value, minimum=3):
    n = max(minimum, int(round(value)))
    return n if n % 2 else n + 1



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


def _hair_mask_rgb(arr, kernel_size=17, threshold=12):
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    k = _odd(kernel_size, 9)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, int(threshold), 255, cv2.THRESH_BINARY)
    # Prefer thin elongated structures, reduce small texture noise.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1), blackhat


def hair_removal_steps(image, kernel_size=17, threshold=12, inpaint_radius=3):
    arr = to_rgb(image)
    mask, blackhat = _hair_mask_rgb(arr, kernel_size, threshold)
    removed = cv2.inpaint(arr, mask, int(inpaint_radius), cv2.INPAINT_TELEA)
    return {
        "original": arr,
        "blackhat": cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX),
        "mask": mask,
        "hair_removed": removed,
        "hair_percent": float((mask > 0).mean() * 100),
    }


def _fill_holes(mask):
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inv = cv2.bitwise_not(padded)
    flood = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(inv, flood, (0, 0), 0)
    return cv2.bitwise_or(padded, inv)[1:-1, 1:-1]


def segment_image(image, exclude_hair=True):
    """Return binary lesion mask and RGB masked lesion image. This is an exploratory Otsu segmentation."""
    arr = to_rgb(image)
    h, w = arr.shape[:2]
    scale = min(1.0, 512 / max(h, w))
    small = cv2.resize(arr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else arr.copy()
    sh, sw = small.shape[:2]
    if exclude_hair:
        hmask, _ = _hair_mask_rgb(small, kernel_size=max(9, int(min(sh, sw) * 0.04)), threshold=12)
        working = cv2.inpaint(small, hmask, 3, cv2.INPAINT_TELEA)
    else:
        working = small
    gray = cv2.cvtColor(working, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # Darker pigment is the foreground candidate for dermoscopic images.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Suppress image border artifacts and small specks.
    border = max(2, int(min(sh, sw) * 0.015))
    binary[:border, :] = 0
    binary[-border:, :] = 0
    binary[:, :border] = 0
    binary[:, -border:] = 0
    close_k = _odd(min(sh, sw) * 0.025, 5)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    binary = _fill_holes(binary)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    min_area = max(1, int(sh * sw * 0.004))
    max_area = int(sh * sw * 0.65)
    cx, cy = sw / 2, sh / 2
    diag = max(1, np.hypot(sw, sh) / 2)
    candidate = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x, y, cw, ch = (int(stats[i, j]) for j in range(4))
        aspect = max(cw, ch) / max(1, min(cw, ch))
        if aspect > 9:  # hair-like component
            continue
        distance = np.linalg.norm(centroids[i] - np.array([cx, cy])) / diag
        score = (area / (sh * sw)) * (1.0 - min(distance, 1.0) * 0.35)
        candidate.append((i, score))
    clean = np.zeros_like(binary)
    if candidate:
        # The largest reasonable lesion-like component, with a center-distance tie-break.
        candidate.sort(key=lambda item: item[1], reverse=True)
        clean[labels == candidate[0][0]] = 255
    # Gentle contour smoothing; avoid excessive closing that can absorb hair.
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    clean = _fill_holes(clean)
    if scale < 1:
        clean = cv2.resize(clean, (w, h), interpolation=cv2.INTER_NEAREST)
    segmented = cv2.bitwise_and(arr, arr, mask=clean)
    return clean, segmented


def draw_lesion_contour(image, mask, color=(255, 0, 0), thickness=2):
    arr = to_rgb(image).copy()
    m = np.asarray(mask, dtype=np.uint8)
    if m.max() <= 1:
        m = m * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(arr, contours, -1, color, int(thickness))
    return arr


def enhance_image(image, clip_limit=2.0, tile_size=8):
    arr = to_rgb(image)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_size), int(tile_size)))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2RGB)


def grayscale_image(image):
    return cv2.cvtColor(to_rgb(image), cv2.COLOR_RGB2GRAY)


def preprocess_image(image, method, **options):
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
        return enhance_image(arr, options.get("clip_limit", 2.0), options.get("tile_size", 8))
    if method == "Hair Removal":
        return hair_removal_steps(arr, options.get("kernel_size", 17), options.get("threshold", 12), options.get("inpaint_radius", 3))["hair_removed"]
    if method == "Grayscale":
        gray = grayscale_image(arr)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    raise ValueError(f"Metode tidak dikenal: {method}")
