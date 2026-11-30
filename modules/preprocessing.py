
# ============================================================
# PREPROCESSING MODULE - DERMACNN
# Filtering, Segmentation, Enhancement, Hair Removal, Grayscale
# ============================================================

import cv2
import numpy as np
from PIL import Image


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
    "Median Filter": "Mengurangi noise impulsif menggunakan median lokal.",
    "Gaussian Filter": "Menghaluskan citra menggunakan Gaussian kernel.",
    "Segmentation & Masking": "Memisahkan lesi dari background menggunakan Otsu.",
    "Enhancement": "Meningkatkan kontras menggunakan CLAHE.",
    "Hair Removal": "Mendeteksi rambut gelap dan merekonstruksi area rambut.",
    "Grayscale": "Mengubah citra RGB menjadi grayscale.",
}


# ============================================================
# BASIC HELPERS
# ============================================================

def _odd(value, minimum=3):
    value = max(int(value), minimum)

    if value % 2 == 0:
        value += 1

    return value


def to_rgb(image):
    """
    Mengubah PIL Image atau numpy array menjadi RGB uint8.

    Mendukung:
    - PIL Image
    - Grayscale 2D
    - RGB 3 channel
    - RGBA 4 channel
    """

    if image is None:
        raise ValueError("Image tidak boleh None.")

    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        return np.asarray(image, dtype=np.uint8)

    image = np.asarray(image)

    if image.size == 0:
        raise ValueError("Image kosong.")

    if image.ndim == 2:
        image = cv2.cvtColor(
            image.astype(np.uint8),
            cv2.COLOR_GRAY2RGB
        )

    elif image.ndim == 3:

        if image.shape[2] == 1:
            image = cv2.cvtColor(
                image[:, :, 0].astype(np.uint8),
                cv2.COLOR_GRAY2RGB
            )

        elif image.shape[2] == 4:
            image = image[:, :, :3]

        elif image.shape[2] != 3:
            raise ValueError(
                "Format image harus grayscale, RGB, atau RGBA."
            )

    else:
        raise ValueError(
            "Dimensi image tidak valid."
        )

    image = np.nan_to_num(
        image,
        nan=0,
        posinf=255,
        neginf=0
    )

    image = np.clip(
        image,
        0,
        255
    ).astype(np.uint8)

    return image


def _resize_if_needed(image, max_side=700):
    """
    Resize image jika terlalu besar untuk mempercepat processing.
    """

    h, w = image.shape[:2]

    largest = max(h, w)

    if largest <= max_side:
        return image.copy(), 1.0

    scale = max_side / float(largest)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    return resized, scale


def _restore_size(image, original_shape):
    """
    Mengembalikan image ke ukuran asli.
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
    Mean, Median, dan Gaussian filtering.

    Parameters
    ----------
    image : image input
    filter_type : Mean Filter, Median Filter, Gaussian Filter
    kernel_size : ukuran kernel
    sigma : Gaussian sigma

    Returns
    -------
    filtered : RGB uint8
    """

    rgb = to_rgb(image)

    kernel_size = _odd(
        kernel_size,
        minimum=3
    )

    if filter_type in [
        "Mean Filter",
        "Mean"
    ]:

        filtered = cv2.blur(
            rgb,
            (kernel_size, kernel_size)
        )

    elif filter_type in [
        "Median Filter",
        "Median"
    ]:

        filtered = cv2.medianBlur(
            rgb,
            kernel_size
        )

    elif filter_type in [
        "Gaussian Filter",
        "Gaussian"
    ]:

        sigma = max(
            float(sigma),
            0.0
        )

        filtered = cv2.GaussianBlur(
            rgb,
            (kernel_size, kernel_size),
            sigmaX=sigma,
            sigmaY=sigma
        )

    else:

        filtered = rgb.copy()

    return filtered


def difference_image(original, processed):
    """
    Visualisasi perbedaan absolute antara original
    dan hasil preprocessing.
    """

    original = to_rgb(original)
    processed = to_rgb(processed)

    if original.shape != processed.shape:

        processed = cv2.resize(
            processed,
            (
                original.shape[1],
                original.shape[0]
            ),
            interpolation=cv2.INTER_LINEAR
        )

    return cv2.absdiff(
        original,
        processed
    )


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
    Deteksi kandidat rambut menggunakan Black-hat,
    thresholding, dan struktur garis.

    Returns
    -------
    hair_mask : mask rambut
    blackhat : hasil black-hat
    """

    rgb = to_rgb(image)

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    kernel_size = _odd(
        kernel_size,
        minimum=5
    )

    blackhat_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    blackhat = cv2.morphologyEx(
        gray,
        cv2.MORPH_BLACKHAT,
        blackhat_kernel
    )

    threshold = max(
        0,
        min(255, int(threshold))
    )

    candidate = cv2.threshold(
        blackhat,
        threshold,
        255,
        cv2.THRESH_BINARY
    )[1]

    # --------------------------------------------------------
    # MULTI-ORIENTATION LINE DETECTION
    # --------------------------------------------------------

    line_masks = []

    line_length = max(
        15,
        kernel_size
    )

    for angle in [
        0,
        45,
        90,
        135
    ]:

        line_kernel = np.zeros(
            (line_length, line_length),
            dtype=np.uint8
        )

        cv2.line(
            line_kernel,
            (
                0,
                line_length // 2
            ),
            (
                line_length - 1,
                line_length // 2
            ),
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
                (
                    line_length,
                    line_length
                ),
                flags=cv2.INTER_NEAREST
            )

        directional = cv2.morphologyEx(
            candidate,
            cv2.MORPH_OPEN,
            line_kernel
        )

        line_masks.append(
            directional
        )

    directional_mask = np.maximum.reduce(
        line_masks
    )

    mask = cv2.bitwise_or(
        candidate,
        directional_mask
    )

    # --------------------------------------------------------
    # FILTER CONNECTED COMPONENTS
    # --------------------------------------------------------

    n_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    filtered_mask = np.zeros_like(
        mask
    )

    h, w = gray.shape

    min_length = max(
        10,
        int(min(h, w) * 0.015)
    )

    for i in range(1, n_labels):

        x, y, cw, ch, area = stats[i]

        longest = max(
            cw,
            ch
        )

        shortest = max(
            1,
            min(cw, ch)
        )

        aspect_ratio = (
            longest / float(shortest)
        )

        # Rambut umumnya memanjang dan tipis.
        if (
            longest >= min_length
            and aspect_ratio >= 2.0
            and area <= longest * 12
        ):

            filtered_mask[
                labels == i
            ] = 255

    # --------------------------------------------------------
    # EXPANSION
    # --------------------------------------------------------

    expansion = max(
        0,
        int(expansion)
    )

    if expansion > 0:

        expansion_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3)
        )

        filtered_mask = cv2.dilate(
            filtered_mask,
            expansion_kernel,
            iterations=expansion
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
    Hair removal pipeline.

    Returns:
        original
        blackhat
        mask
        hair_mask
        hair_removed
        removed
        hair_percent
    """

    rgb = to_rgb(image)

    mask, blackhat = detect_hair(
        rgb,
        kernel_size=kernel_size,
        threshold=threshold,
        expansion=expansion
    )

    inpaint_radius = max(
        1,
        int(inpaint_radius)
    )

    removed = cv2.inpaint(
        rgb,
        mask,
        inpaintRadius=inpaint_radius,
        flags=cv2.INPAINT_TELEA
    )

    hair_pixels = np.count_nonzero(
        mask
    )

    total_pixels = (
        mask.shape[0] * mask.shape[1]
    )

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
# SEGMENTATION - OTSU
# ============================================================

def _clean_binary_mask(mask):
    """
    Membersihkan binary mask dengan morphological processing.
    """

    mask = np.asarray(
        mask,
        dtype=np.uint8
    )

    if mask.max() <= 1:
        mask = mask * 255

    mask = np.where(
        mask > 0,
        255,
        0
    ).astype(np.uint8)

    # Closing untuk menghubungkan area terputus
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=2
    )

    # Opening untuk mengurangi noise kecil
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        open_kernel,
        iterations=1
    )

    return mask


def _select_otsu_component(binary):
    """
    Memilih komponen utama dari hasil Otsu.

    Pemilihan berdasarkan:
    - area komponen
    - posisi komponen
    - ukuran relatif terhadap citra

    Menghindari pemilihan komponen kecil akibat noise.
    """

    binary = np.asarray(
        binary,
        dtype=np.uint8
    )

    h, w = binary.shape

    total_area = h * w

    n_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    if n_labels <= 1:

        return np.zeros_like(
            binary
        )

    center_x = w / 2.0
    center_y = h / 2.0

    candidates = []

    for i in range(1, n_labels):

        x, y, cw, ch, area = stats[i]

        area_ratio = (
            area / float(total_area)
        )

        # Filter komponen terlalu kecil
        if area_ratio < 0.005:
            continue

        # Filter komponen terlalu besar
        if area_ratio > 0.85:
            continue

        cx, cy = centroids[i]

        normalized_distance = np.sqrt(
            ((cx - center_x) / w) ** 2
            +
            ((cy - center_y) / h) ** 2
        )

        # Skor area dan kedekatan pusat
        area_score = np.sqrt(
            area_ratio
        )

        center_score = (
            1.0 / (
                1.0
                +
                normalized_distance * 2.0
            )
        )

        score = (
            area_score * 0.65
            +
            center_score * 0.35
        )

        candidates.append(
            (score, i)
        )

    if not candidates:

        return np.zeros_like(
            binary
        )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    main_id = candidates[0][1]

    main_cx, main_cy = centroids[
        main_id
    ]

    selected = np.zeros_like(
        binary
    )

    # Ambil komponen utama dan komponen
    # yang berada cukup dekat dengannya.
    for score, idx in candidates:

        cx, cy = centroids[idx]

        distance = np.sqrt(
            ((cx - main_cx) / w) ** 2
            +
            ((cy - main_cy) / h) ** 2
        )

        if (
            idx == main_id
            or distance < 0.20
        ):

            selected[
                labels == idx
            ] = 255

    return selected


def segment_image(
    image,
    sensitivity=None,
    min_area=None,
    smoothing=None,
    **kwargs
):
    """
    Segmentasi lesi menggunakan Otsu Thresholding.

    Parameter sensitivity, min_area, dan smoothing tetap diterima
    untuk kompatibilitas dengan pemanggilan app lama, tetapi
    tidak digunakan pada algoritma segmentasi terbaru.

    Returns
    -------
    mask:
        Lesi putih, background hitam.

    segmented:
        RGB original yang hanya menampilkan area mask.
    """

    rgb_original = to_rgb(
        image
    )

    # Resize untuk processing
    rgb, scale = _resize_if_needed(
        rgb_original,
        max_side=700
    )

    # --------------------------------------------------------
    # 1. LAB COLOR SPACE
    # --------------------------------------------------------

    lab = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2LAB
    )

    l_channel = lab[:, :, 0]

    # --------------------------------------------------------
    # 2. GAUSSIAN BLUR
    # --------------------------------------------------------

    blurred = cv2.GaussianBlur(
        l_channel,
        (5, 5),
        0
    )

    # --------------------------------------------------------
    # 3. OTSU THRESHOLD
    # --------------------------------------------------------

    threshold_value, binary_dark = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV
        +
        cv2.THRESH_OTSU
    )

    # --------------------------------------------------------
    # 4. COMPONENT SELECTION
    # --------------------------------------------------------

    binary_dark = _clean_binary_mask(
        binary_dark
    )

    selected_mask = _select_otsu_component(
        binary_dark
    )

    # --------------------------------------------------------
    # 5. FALLBACK
    # --------------------------------------------------------

    # Jika mask terlalu kecil atau kosong, gunakan
    # Otsu tanpa pemilihan connected component.
    selected_pixels = np.count_nonzero(
        selected_mask
    )

    total_pixels = (
        selected_mask.shape[0]
        *
        selected_mask.shape[1]
    )

    selected_ratio = (
        selected_pixels / float(total_pixels)
        if total_pixels > 0
        else 0.0
    )

    if (
        selected_pixels == 0
        or selected_ratio < 0.005
    ):

        selected_mask = binary_dark.copy()

    # --------------------------------------------------------
    # 6. FINAL CLEANING
    # --------------------------------------------------------

    selected_mask = _clean_binary_mask(
        selected_mask
    )

    # --------------------------------------------------------
    # 7. RESTORE IMAGE SIZE
    # --------------------------------------------------------

    selected_mask = _restore_size(
        selected_mask,
        rgb_original.shape
    )

    selected_mask = np.where(
        selected_mask > 0,
        255,
        0
    ).astype(np.uint8)

    # --------------------------------------------------------
    # 8. MASK RGB
    # --------------------------------------------------------

    segmented_rgb = cv2.bitwise_and(
        rgb_original,
        rgb_original,
        mask=selected_mask
    )

    return selected_mask, segmented_rgb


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
    Menampilkan kontur segmentasi pada RGB original.
    """

    rgb = to_rgb(
        image
    )

    mask = np.asarray(
        mask,
        dtype=np.uint8
    )

    if mask.ndim == 3:

        mask = mask[:, :, 0]

    if mask.max() <= 1:

        mask = mask * 255

    if mask.shape[:2] != rgb.shape[:2]:

        mask = cv2.resize(
            mask,
            (
                rgb.shape[1],
                rgb.shape[0]
            ),
            interpolation=cv2.INTER_NEAREST
        )

    mask = np.where(
        mask > 0,
        255,
        0
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    output = rgb.copy()

    if contours:

        cv2.drawContours(
            output,
            contours,
            -1,
            color,
            int(thickness)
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
    CLAHE enhancement pada luminance LAB.
    """

    rgb = to_rgb(
        image
    )

    clip_limit = max(
        0.1,
        float(clip_limit)
    )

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
        clipLimit=clip_limit,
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
    Konversi RGB menjadi grayscale.

    Output tetap 3 channel agar kompatibel
    dengan tampilan Streamlit.
    """

    rgb = to_rgb(
        image
    )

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
    Dispatcher seluruh preprocessing.

    Mempertahankan kompatibilitas dengan training.py
    dan pemanggilan preprocessing sebelumnya.
    """

    rgb = to_rgb(
        image
    )

    # --------------------------------------------------------
    # ORIGINAL
    # --------------------------------------------------------

    if method == "Original":

        return rgb

    # --------------------------------------------------------
    # FILTERING
    # --------------------------------------------------------

    if method in FILTER_TYPES:

        return apply_filter(
            rgb,
            filter_type=method,
            kernel_size=options.get(
                "kernel_size",
                5
            ),
            sigma=options.get(
                "sigma",
                1.0
            )
        )

    # --------------------------------------------------------
    # SEGMENTATION
    # --------------------------------------------------------

    if method == "Segmentation & Masking":

        mask, segmented = segment_image(
            rgb
        )

        return segmented

    # --------------------------------------------------------
    # ENHANCEMENT
    # --------------------------------------------------------

    if method == "Enhancement":

        return enhance_image(
            rgb,
            clip_limit=options.get(
                "clip_limit",
                2.0
            ),
            tile_size=options.get(
                "tile_size",
                8
            )
        )

    # --------------------------------------------------------
    # HAIR REMOVAL
    # --------------------------------------------------------

    if method == "Hair Removal":

        result = hair_removal_steps(
            rgb,
            kernel_size=options.get(
                "kernel_size",
                17
            ),
            threshold=options.get(
                "threshold",
                10
            ),
            expansion=options.get(
                "expansion",
                1
            ),
            inpaint_radius=options.get(
                "inpaint_radius",
                3
            )
        )

        return result["hair_removed"]

    # --------------------------------------------------------
    # GRAYSCALE
    # --------------------------------------------------------

    if method == "Grayscale":

        return grayscale_image(
            rgb
        )

    # --------------------------------------------------------
    # UNKNOWN METHOD
    # --------------------------------------------------------

    return rgb
