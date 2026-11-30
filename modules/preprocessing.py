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

def detect_hair(
    image,
    kernel_size=17,
    threshold=10,
    expansion=1
):
    """
    Deteksi kandidat rambut gelap menggunakan Black-hat
    dan filter struktur garis.

    Output:
        hair_mask
        blackhat
    """

    rgb = to_rgb(image)

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    kernel_size = _odd(kernel_size, 5)

    blackhat_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    blackhat = cv2.morphologyEx(
        gray,
        cv2.MORPH_BLACKHAT,
        blackhat_kernel
    )

    _, candidate = cv2.threshold(
        blackhat,
        int(threshold),
        255,
        cv2.THRESH_BINARY
    )

    # ========================================================
    # DETEKSI GARIS DENGAN MULTI-ORIENTASI
    # ========================================================

    line_masks = []

    line_length = max(15, kernel_size)

    for angle in [0, 45, 90, 135]:

        line_kernel = np.zeros(
            (line_length, line_length),
            dtype=np.uint8
        )

        cv2.line(
            line_kernel,
            (0, line_length // 2),
            (line_length - 1, line_length // 2),
            1,
            thickness=1
        )

        if angle != 0:

            rotation = cv2.getRotationMatrix2D(
                (
                    line_length // 2,
                    line_length // 2
                ),
                angle,
                1.0
            )

            line_kernel = cv2.warpAffine(
                line_kernel,
                rotation,
                (line_length, line_length),
                flags=cv2.INTER_NEAREST
            )

        directional = cv2.morphologyEx(
            candidate,
            cv2.MORPH_OPEN,
            line_kernel
        )

        line_masks.append(directional)

    directional_mask = np.maximum.reduce(
        line_masks
    )

    mask = cv2.bitwise_or(
        candidate,
        directional_mask
    )

    # ========================================================
    # FILTER KOMPONEN
    # ========================================================

    n_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    filtered_mask = np.zeros_like(mask)

    h, w = gray.shape

    min_length = max(
        10,
        int(min(h, w) * 0.015)
    )

    for i in range(1, n_labels):

        x, y, cw, ch, area = stats[i]

        longest = max(cw, ch)
        shortest = max(1, min(cw, ch))

        aspect_ratio = longest / shortest

        # Rambut biasanya berupa struktur memanjang.
        if (
            longest >= min_length
            and aspect_ratio >= 2.0
            and area <= longest * 12
        ):

            filtered_mask[labels == i] = 255

    # Perluasan mask agar rambut tertutup penuh.
    if expansion > 0:

        expansion_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3)
        )

        filtered_mask = cv2.dilate(
            filtered_mask,
            expansion_kernel,
            iterations=int(expansion)
        )

    return filtered_mask, blackhat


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


def segment_image(
    image,
    sensitivity=55,
    min_area=0.01,
    smoothing=2,
    **kwargs
):
    """
    Segmentasi lesi dermoskopi.

    Output:
        mask:
            Lesi putih, background hitam.

        segmented:
            RGB asli dengan area di luar mask dihilangkan.

    """

    rgb_original = to_rgb(image)

    rgb, scale = _resize_if_needed(
        rgb_original,
        max_side=700
    )

    h, w = rgb.shape[:2]

    # ========================================================
    # 1. COLOR SPACE
    # ========================================================

    lab = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2LAB
    )

    hsv = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2HSV
    )

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    l_channel, a_channel, b_channel = cv2.split(lab)

    saturation = hsv[:, :, 1]

    # ========================================================
    # 2. SMOOTHING
    # ========================================================

    smooth_kernel = _odd(
        max(3, int(smoothing) * 2 + 1)
    )

    smooth = cv2.GaussianBlur(
        rgb,
        (smooth_kernel, smooth_kernel),
        0
    )

    smooth_lab = cv2.cvtColor(
        smooth,
        cv2.COLOR_RGB2LAB
    )

    smooth_l = smooth_lab[:, :, 0]

    # ========================================================
    # 3. DARK LESION CANDIDATES
    # ========================================================

    sens = int(
        np.clip(sensitivity, 0, 100)
    )

    # Sensitivity semakin tinggi, threshold semakin longgar.
    threshold_value = int(
        110 - sens * 0.55
    )

    threshold_value = np.clip(
        threshold_value,
        40,
        110
    )

    dark_mask = cv2.threshold(
        smooth_l,
        int(threshold_value),
        255,
        cv2.THRESH_BINARY_INV
    )[1]

    # ========================================================
    # 4. COLOR DIFFERENCE
    # ========================================================

    median_l = np.median(smooth_l)

    local_dark = (
        smooth_l.astype(np.float32)
        < median_l - (8 - sens * 0.04)
    )

    local_dark = (
        local_dark.astype(np.uint8) * 255
    )

    # ========================================================
    # 5. SATURATION
    # ========================================================

    saturation_threshold = max(
        15,
        int(30 - sens * 0.15)
    )

    saturation_mask = cv2.threshold(
        saturation,
        saturation_threshold,
        255,
        cv2.THRESH_BINARY
    )[1]

    # ========================================================
    # 6. COMBINE
    # ========================================================

    candidate = cv2.bitwise_and(
        dark_mask,
        cv2.bitwise_or(
            local_dark,
            saturation_mask
        )
    )

    # ========================================================
    # 7. REMOVE HAIR
    # ========================================================

    hair_mask, _ = detect_hair(
        rgb,
        kernel_size=17,
        threshold=10,
        expansion=1
    )

    candidate = _remove_hair_from_segmentation(
        rgb,
        candidate,
        hair_mask
    )

    # ========================================================
    # 8. MORPHOLOGICAL CLEANING
    # ========================================================

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=2
    )

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_OPEN,
        open_kernel,
        iterations=1
    )

    # ========================================================
    # 9. COMPONENT SELECTION
    # ========================================================

    n_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            candidate,
            connectivity=8
        )
    )

    min_area_pixels = max(
        30,
        int(float(min_area) * h * w)
    )

    center_prior = _center_prior(
        (h, w)
    )

    candidates = []

    for i in range(1, n_labels):

        x, y, cw, ch, area = stats[i]

        if area < min_area_pixels:
            continue

        cx, cy = centroids[i]

        center_score = center_prior[
            int(np.clip(cy, 0, h - 1)),
            int(np.clip(cx, 0, w - 1))
        ]

        # Component dengan area cukup dan dekat pusat
        # mendapat skor lebih tinggi.
        score = (
            np.sqrt(area)
            * (0.5 + 0.5 * center_score)
        )

        candidates.append(
            (score, i)
        )

    final_mask = np.zeros_like(
        candidate
    )

    if candidates:

        candidates.sort(
            key=lambda item: item[0],
            reverse=True
        )

        # Ambil komponen utama, tetapi gabungkan
        # komponen yang berada dekat komponen utama.
        main_id = candidates[0][1]

        main_component = (
            labels == main_id
        ).astype(np.uint8) * 255

        main_stats = stats[main_id]

        mx, my, mw, mh, ma = main_stats

        main_cx, main_cy = centroids[main_id]

        for score, idx in candidates:

            cx, cy = centroids[idx]

            distance = np.sqrt(
                (cx - main_cx) ** 2
                +
                (cy - main_cy) ** 2
            )

            if idx == main_id:

                final_mask[
                    labels == idx
                ] = 255

            elif distance < max(
                w * 0.18,
                h * 0.18
            ):

                final_mask[
                    labels == idx
                ] = 255

    # ========================================================
    # 10. SMOOTH MASK
    # ========================================================

    smooth_mask_kernel = _odd(
        max(3, int(smoothing) * 2 + 1)
    )

    final_mask = cv2.medianBlur(
        final_mask,
        smooth_mask_kernel
    )

    final_mask = cv2.morphologyEx(
        final_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (5, 5)
        ),
        iterations=1
    )

    # ========================================================
    # 11. RESTORE ORIGINAL SIZE
    # ========================================================

    final_mask = _restore_size(
        final_mask,
        rgb_original.shape
    )

    final_mask = (
        final_mask > 0
    ).astype(np.uint8) * 255

    # ========================================================
    # 12. MASK RGB
    # ========================================================

    segmented_rgb = cv2.bitwise_and(
        rgb_original,
        rgb_original,
        mask=final_mask
    )

    return final_mask, segmented_rgb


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
