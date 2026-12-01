# ============================================================
# PREPROCESSING MODULE - DERMACNN
# Filtering, Segmentation, Enhancement, Hair Removal, Grayscale
# ============================================================

import cv2
import numpy as np

from PIL import Image, ImageEnhance


# ============================================================
# CONSTANTS
# ============================================================

PREPROCESS_PAGES = [
    "Filtering",
    "Segmentation & Masking",
    "Enhancement",
    "Hair Removal",
    "Grayscale",
]

FILTER_TYPES = [
    "Mean Filter",
    "Median Filter",
    "Gaussian Filter",
]

METHOD_DESCRIPTIONS = {
    "Original": "Citra asli tanpa preprocessing.",
    "Mean Filter": "Mengurangi noise menggunakan rata-rata lokal.",
    "Median Filter": "Mengurangi noise impulsif dengan median lokal.",
    "Gaussian Filter": "Menghaluskan citra dengan Gaussian kernel.",
    "Segmentation & Masking": "Memisahkan lesi dari background.",
    "Enhancement": "Meningkatkan kontras menggunakan CLAHE.",
    "Hair Removal": "Mendeteksi rambut gelap dan merekonstruksi area rambut.",
    "Grayscale": "Mengubah citra RGB menjadi grayscale.",
}


# ============================================================
# BASIC HELPERS
# ============================================================

def _odd(value, minimum=3):
    value = int(value)

    if value < minimum:
        value = minimum

    if value % 2 == 0:
        value += 1

    return value


def to_rgb(image):
    """
    Mengubah input PIL / numpy menjadi RGB uint8.
    """

    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        return np.asarray(image, dtype=np.uint8)

    image = np.asarray(image)

    if image.ndim == 2:
        image = cv2.cvtColor(
            image.astype(np.uint8),
            cv2.COLOR_GRAY2RGB
        )

    elif image.ndim == 3:

        if image.shape[2] == 4:
            image = image[:, :, :3]

        elif image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)

    image = np.clip(image, 0, 255).astype(np.uint8)

    return image


def _resize_if_needed(image, max_side=700):
    """
    Resize untuk mempercepat proses.
    """

    h, w = image.shape[:2]

    largest = max(h, w)

    if largest <= max_side:
        return image, 1.0

    scale = max_side / largest

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    return resized, scale


def _restore_size(image, original_shape):
    """
    Mengembalikan ukuran citra ke ukuran asli.
    """

    h, w = original_shape[:2]

    if image.shape[:2] != (h, w):

        image = cv2.resize(
            image,
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )

    return image


# ============================================================
# FILTERING
# ============================================================

def apply_filter(
    image,
    filter_type="Gaussian Filter",
    kernel_size=5,
    sigma=1.0
):
    """
    Mean, Median, Gaussian filtering.
    """

    rgb = to_rgb(image)

    kernel_size = _odd(kernel_size)

    if filter_type in ["Mean Filter", "Mean"]:

        filtered = cv2.blur(
            rgb,
            (kernel_size, kernel_size)
        )

    elif filter_type in ['Median Filter', 'Median']:

        filtered = cv2.medianBlur(
            rgb,
            kernel_size
        )

    elif filter_type in ['Gaussian Filter', 'Gaussian']:

        filtered = cv2.GaussianBlur(
            rgb,
            (kernel_size, kernel_size),
            sigmaX=float(sigma),
            sigmaY=float(sigma)
        )

    else:

        filtered = rgb.copy()

    return filtered


def difference_image(original, processed):
    """
    Menghasilkan visualisasi perbedaan antara original dan hasil filter.
    """

    original = to_rgb(original)
    processed = to_rgb(processed)

    diff = cv2.absdiff(
        original,
        processed
    )

    return diff


# ============================================================
# HAIR DETECTION
# ============================================================

def detect_hair(image, kernel_size=17, threshold=10, expansion=1):
    """Detect long, thin dark hairs using edge-based Hough lines and black-hat support."""
    rgb = to_rgb(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel_size = _odd(kernel_size, 5)
    blackhat = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    )
    # Black-hat is used as a supporting response, not directly as a mask (it
    # otherwise captures skin texture and lesion detail excessively).
    edges = cv2.Canny(gray, 35, 100)
    h, w = gray.shape
    min_length = max(28, int(min(h, w) * 0.075))
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=25,
        minLineLength=min_length, maxLineGap=max(6, min_length // 5)
    )
    mask = np.zeros((h, w), dtype=np.uint8)
    if lines is not None:
        # OpenCV versions may return Hough lines as (N, 1, 4) or (N, 4).
        # Flatten both layouts safely to avoid IndexError.
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = map(int, line)
            length = float(np.hypot(x2 - x1, y2 - y1))
            if length >= min_length:
                cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=3, lineType=cv2.LINE_AA)
    # Keep detected line pixels that have some dark-hair response, but don't
    # require it everywhere because thin hairs can be low contrast.
    support = cv2.dilate(blackhat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    _, support = cv2.threshold(support, max(2, int(threshold)//2), 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(mask, support)
    exp = max(0, min(3, int(expansion)))
    if exp:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=exp)
    return mask, blackhat




# ============================================================
# HAIR REMOVAL
# ============================================================

def hair_removal_steps(
    image,
    kernel_size=17,
    threshold=10,
    expansion=1,
    inpaint_radius=3
):
    """
    Hair Removal pipeline.

    Returns:
        dictionary:
            original
            blackhat
            mask
            hair_removed
            hair_percent
    """

    rgb = to_rgb(image)

    mask, blackhat = detect_hair(
        rgb,
        kernel_size=kernel_size,
        threshold=threshold,
        expansion=expansion
    )

    # ========================================================
    # INPAINTING
    # ========================================================

    removed = cv2.inpaint(
        rgb,
        mask,
        inpaintRadius=int(inpaint_radius),
        flags=cv2.INPAINT_TELEA
    )

    hair_pixels = np.count_nonzero(mask)

    total_pixels = mask.shape[0] * mask.shape[1]

    hair_percent = (
        100.0 * hair_pixels / total_pixels
        if total_pixels > 0
        else 0.0
    )

    return {
        "original": rgb,
        "blackhat": blackhat,
        "mask": mask,
        "hair_mask": mask,
        "hair_removed": removed,
        "removed": removed,
        "hair_percent": hair_percent,
    }


# ============================================================
# SEGMENTATION
# ============================================================

def _remove_hair_from_segmentation(
    rgb,
    mask,
    hair_mask
):
    """
    Mengurangi rambut yang ikut terdeteksi pada mask lesi.
    """

    if hair_mask is None:
        return mask

    # Rambut dihapus dari kandidat mask.
    mask = cv2.bitwise_and(
        mask,
        cv2.bitwise_not(hair_mask)
    )

    return mask


def _center_prior(shape):
    """
    Prior lokasi tengah gambar.
    Digunakan hanya sebagai pendukung, bukan penentu utama.
    """

    h, w = shape

    yy, xx = np.mgrid[0:h, 0:w]

    cx = w / 2.0
    cy = h / 2.0

    sigma_x = w * 0.42
    sigma_y = h * 0.42

    prior = np.exp(
        -(
            ((xx - cx) ** 2) / (2 * sigma_x ** 2)
            +
            ((yy - cy) ** 2) / (2 * sigma_y ** 2)
        )
    )

    prior = prior.astype(np.float32)

    prior = prior / (
        prior.max() + 1e-8
    )

    return prior


def segment_image(image, sensitivity=None, min_area=None, smoothing=None, return_threshold=False, **kwargs):
    """Automatic lesion segmentation: hair detection/inpainting, Otsu, cleanup, main lesion selection."""
    original = to_rgb(image)
    work, _ = _resize_if_needed(original, max_side=700)
    h, w = work.shape[:2]

    # Hair must be removed before thresholding and excluded from final mask.
    hair_mask, _ = detect_hair(work, kernel_size=19, threshold=8, expansion=1)
    hair_removed = cv2.inpaint(work, hair_mask, 3, cv2.INPAINT_TELEA) if np.any(hair_mask) else work.copy()

    lab = cv2.cvtColor(hair_removed, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0]
    luminance = cv2.GaussianBlur(luminance, (5, 5), 0)
    threshold_value, otsu_dark = cv2.threshold(luminance, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # Restrict edge/background artifacts and remove detected hair from Otsu output.
    otsu_dark = cv2.bitwise_and(otsu_dark, cv2.bitwise_not(hair_mask))
    otsu_dark = cv2.morphologyEx(otsu_dark, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=2)
    otsu_dark = cv2.morphologyEx(otsu_dark, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    # Keep a lesion-sized component; avoid tiny noise and components touching all image borders.
    n, labels, stats, centers = cv2.connectedComponentsWithStats(otsu_dark, connectivity=8)
    candidates = []
    total = h * w
    for idx in range(1, n):
        x, y, cw, ch, area = stats[idx]
        ratio = area / max(1, total)
        if ratio < 0.006 or ratio > 0.72:
            continue
        cx, cy = centers[idx]
        distance = np.sqrt(((cx - w/2) / w) ** 2 + ((cy - h/2) / h) ** 2)
        border_touch = (x <= 1) or (y <= 1) or (x + cw >= w - 1) or (y + ch >= h - 1)
        score = np.sqrt(ratio) * (1.0 - min(distance, 0.7)) * (0.65 if border_touch else 1.0)
        candidates.append((score, idx))

    final = np.zeros((h, w), dtype=np.uint8)
    if candidates:
        candidates.sort(reverse=True)
        main_id = candidates[0][1]
        final[labels == main_id] = 255
        main_cx, main_cy = centers[main_id]
        for _, idx in candidates[1:]:
            cx, cy = centers[idx]
            dist = np.hypot((cx-main_cx)/w, (cy-main_cy)/h)
            if dist < 0.12:
                final[labels == idx] = 255
    else:
        final = otsu_dark.copy()

    # Final exclusion pass after morphology/component operations so hair is not reintroduced.
    final = cv2.bitwise_and(final, cv2.bitwise_not(hair_mask))
    final = cv2.morphologyEx(final, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    final = cv2.bitwise_and(final, cv2.bitwise_not(hair_mask))
    final = (final > 0).astype(np.uint8) * 255
    final = _restore_size(final, original.shape)
    segmented = cv2.bitwise_and(original, original, mask=final)
    if return_threshold:
        return final, segmented, int(threshold_value)
    return final, segmented



# ============================================================
# SEGMENTATION VISUALIZATION
# ============================================================

def segmentation_contour(
    image,
    mask,
    color=(255, 0, 0),
    thickness=2
):
    """
    Kontur merah pada citra RGB asli.
    """

    rgb = to_rgb(image)

    mask = np.asarray(
        mask,
        dtype=np.uint8
    )

    if mask.max() <= 1:
        mask = mask * 255

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    output = rgb.copy()

    cv2.drawContours(
        output,
        contours,
        -1,
        color,
        thickness
    )

    return output


# ============================================================
# ENHANCEMENT
# ============================================================

def enhance_image(
    image,
    clip_limit=2.0,
    tile_size=8
):
    """
    CLAHE pada luminance LAB.
    """

    rgb = to_rgb(image)

    tile_size = max(
        2,
        int(tile_size)
    )

    lab = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2LAB
    )

    l_channel, a_channel, b_channel = (
        cv2.split(lab)
    )

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(
            tile_size,
        tile_size
    )
    )

    enhanced_l = clahe.apply(
        l_channel
    )

    enhanced_lab = cv2.merge(
        (
            enhanced_l,
            a_channel,
            b_channel
        )
    )

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return enhanced_rgb


# ============================================================
# GRAYSCALE
# ============================================================

def grayscale_image(image):
    """
    Grayscale dengan output 3-channel
    agar kompatibel dengan Streamlit.
    """

    rgb = to_rgb(image)

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    gray_rgb = cv2.cvtColor(
        gray,
        cv2.COLOR_GRAY2RGB
    )

    return gray_rgb


# ============================================================
# PREPROCESS DISPATCHER
# ============================================================

def preprocess_image(
    image,
    method="Original",
    **options
):
    """
    Dispatcher preprocessing.
    """

    rgb = to_rgb(image)

    if method == "Original":
        return rgb

    if method in FILTER_TYPES:

        return apply_filter(
            rgb,
            filter_type=method,
            kernel_size=options.get(
                "kernel_size", 5
            ),
            sigma=options.get(
                "sigma", 1.0
            )
        )

    if method == "Mean Filter":

        return apply_filter(
            rgb,
            "Mean Filter",
            options.get("kernel_size", 5)
        )

    if method == "Median Filter":

        return apply_filter(
            rgb,
            "Median Filter",
            options.get("kernel_size", 5)
        )

    if method == "Gaussian Filter":

        return apply_filter(
            rgb,
            "Gaussian Filter",
            options.get("kernel_size", 5),
            options.get("sigma", 1.0)
        )

    if method == "Segmentation & Masking":

        mask, segmented = segment_image(
            rgb,
            sensitivity=options.get(
                "sensitivity", 55
            ),
            min_area=options.get(
                "min_area", 0.01
            ),
            smoothing=options.get(
                "smoothing", 2
            )
        )

        return segmented

    if method == "Enhancement":

        return enhance_image(
            rgb,
            clip_limit=options.get(
                "clip_limit", 2.0
            ),
            tile_size=options.get(
                "tile_size", 8
            )
        )

    if method == "Hair Removal":

        result = hair_removal_steps(
            rgb,
            kernel_size=options.get(
                "kernel_size", 17
            ),
            threshold=options.get(
                "threshold", 10
            ),
            expansion=options.get(
                "expansion", 1
            ),
            inpaint_radius=options.get(
                "inpaint_radius", 3
            )
        )

        return result["hair_removed"]

    if method == "Grayscale":

        return grayscale_image(rgb)

    return rgb
