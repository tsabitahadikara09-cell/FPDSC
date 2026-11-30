
import cv2
import numpy as np

# ============================================================
# CONFIGURATION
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

IMAGE_METHODS = [
    "Original",
    "Filtering",
    "Segmentation & Masking",
    "Enhancement",
    "Hair Removal",
    "Grayscale",
]

METHOD_DESCRIPTIONS = {
    "Original": "Citra RGB asli sebagai pembanding.",
    "Filtering": "Mengurangi noise menggunakan filter Mean, Median, atau Gaussian.",
    "Mean Filter": "Mengurangi noise dengan menghitung rata-rata piksel tetangga.",
    "Median Filter": "Mengurangi noise dengan median piksel tetangga dan mempertahankan tepi.",
    "Gaussian Filter": "Mengurangi noise menggunakan pembobotan Gaussian.",
    "Segmentation & Masking": (
        "Segmentasi lesi menggunakan Otsu thresholding. "
        "Mask ditampilkan hitam-putih dan hasil segmentasi berupa "
        "citra RGB dengan kontur merah."
    ),
    "Enhancement": "Meningkatkan kontras menggunakan CLAHE.",
    "Hair Removal": "Mendeteksi rambut dan menghilangkannya menggunakan inpainting.",
    "Grayscale": "Mengubah citra RGB menjadi grayscale.",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ============================================================
# BASIC UTILITIES
# ============================================================

def _odd(n, minimum=3):
    """Memastikan nilai kernel ganjil."""
    n = max(int(round(n)), minimum)
    return n if n % 2 == 1 else n + 1


def _ellipse(size):
    """Membuat kernel morfologi berbentuk ellipse."""
    size = _odd(size)
    return cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (size, size)
    )


def to_rgb(image):
    """
    Mengubah PIL Image atau NumPy array menjadi RGB uint8.
    """

    if hasattr(image, "convert"):
        image = image.convert("RGB")

    arr = np.asarray(image)

    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)

    elif arr.ndim == 3:

        if arr.shape[2] == 1:
            arr = cv2.cvtColor(
                arr[:, :, 0],
                cv2.COLOR_GRAY2RGB
            )

        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(
                arr,
                cv2.COLOR_RGBA2RGB
            )

        elif arr.shape[2] != 3:
            raise ValueError(
                "Format citra tidak didukung. "
                "Gunakan grayscale, RGB, atau RGBA."
            )

    else:
        raise ValueError("Dimensi citra tidak valid.")

    if arr.dtype != np.uint8:

        if np.issubdtype(arr.dtype, np.floating):
            if arr.size > 0 and np.nanmax(arr) <= 1.0:
                arr = arr * 255.0

        arr = np.nan_to_num(
            arr,
            nan=0,
            posinf=255,
            neginf=0
        )

        arr = np.clip(arr, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(arr)


def _fill_holes(mask):
    """
    Mengisi lubang di dalam objek mask.

    Input:
        Mask uint8 0/255.

    Output:
        Mask uint8 0/255.
    """

    mask = np.asarray(mask, dtype=np.uint8)

    padded = cv2.copyMakeBorder(
        mask,
        1, 1, 1, 1,
        cv2.BORDER_CONSTANT,
        value=0
    )

    inverse = cv2.bitwise_not(padded)

    flood_mask = np.zeros(
        (
            inverse.shape[0] + 2,
            inverse.shape[1] + 2
        ),
        dtype=np.uint8
    )

    cv2.floodFill(
        inverse,
        flood_mask,
        (0, 0),
        0
    )

    filled = cv2.bitwise_or(
        padded,
        inverse
    )

    return filled[1:-1, 1:-1]


def _largest_component(mask, min_area_ratio=0.001):
    """
    Mengambil komponen terbesar dari binary mask.

    Komponen yang terlalu kecil dianggap noise.
    """

    mask = np.asarray(mask, dtype=np.uint8)

    num_labels, labels, stats, _ = \
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )

    if num_labels <= 1:
        return np.zeros_like(mask)

    image_area = mask.shape[0] * mask.shape[1]
    min_area = max(10, int(image_area * min_area_ratio))

    candidates = []

    for label_id in range(1, num_labels):

        area = stats[label_id, cv2.CC_STAT_AREA]

        if area >= min_area:
            candidates.append((label_id, area))

    if not candidates:
        return np.zeros_like(mask)

    largest_label = max(
        candidates,
        key=lambda item: item[1]
    )[0]

    result = np.zeros_like(mask)
    result[labels == largest_label] = 255

    return result


# ============================================================
# FILTERING
# ============================================================

def apply_filter(
    image,
    filter_type="Gaussian Filter",
    kernel_size=5
):
    """
    Mean, Median, atau Gaussian Filter.

    Return:
        RGB uint8 image.
    """

    arr = to_rgb(image)
    k = _odd(kernel_size)

    if filter_type == "Mean Filter':
        return cv2.blur(arr, (k, k))

    elif filter_type == "Median Filter":
        return cv2.medianBlur(arr, k)

    elif filter_type == "Gaussian Filter":
        return cv2.GaussianBlur(
            arr,
            (k, k),
            sigmaX=0
        )

    else:
        raise ValueError(
            f"Filter tidak dikenal: {filter_type}"
        )


# ============================================================
# SEGMENTATION & MASKING - OTSU
# ============================================================

def create_otsu_mask(image):
    """
    Membuat mask lesi menggunakan Otsu thresholding.

    Output:
        Binary mask:
        - Lesi = putih (255)
        - Background = hitam (0)
    """

    arr = to_rgb(image)

    # --------------------------------------------------------
    # 1. RGB -> Grayscale
    # --------------------------------------------------------
    gray = cv2.cvtColor(
        arr,
        cv2.COLOR_RGB2GRAY
    )

    # --------------------------------------------------------
    # 2. Noise reduction
    # --------------------------------------------------------
    smooth = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # --------------------------------------------------------
    # 3. Otsu threshold
    # --------------------------------------------------------
    _, mask = cv2.threshold(
        smooth,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # --------------------------------------------------------
    # 4. Morphological closing
    # --------------------------------------------------------
    close_kernel = _ellipse(7)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=2
    )

    # --------------------------------------------------------
    # 5. Morphological opening
    # --------------------------------------------------------
    open_kernel = _ellipse(3)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        open_kernel,
        iterations=1
    )

    # --------------------------------------------------------
    # 6. Fill holes
    # --------------------------------------------------------
    mask = _fill_holes(mask)

    # --------------------------------------------------------
    # 7. Ambil komponen utama
    # --------------------------------------------------------
    mask = _largest_component(
        mask,
        min_area_ratio=0.001
    )

    # --------------------------------------------------------
    # 8. Smooth contour
    # --------------------------------------------------------
    mask = cv2.GaussianBlur(
        mask,
        (5, 5),
        0
    )

    _, mask = cv2.threshold(
        mask,
        127,
        255,
        cv2.THRESH_BINARY
    )

    return mask


def segment_image(image):
    """
    Segmentasi lesi.

    Return:
        mask:
            Lesi putih, background hitam.

        segmented:
            Citra RGB asli dengan kontur lesi merah.
            Tidak grayscale dan tidak membuat background hitam.
    """

    arr = to_rgb(image)

    # --------------------------------------------------------
    # 1. Membuat mask Otsu
    # --------------------------------------------------------
    mask = create_otsu_mask(arr)

    # --------------------------------------------------------
    # 2. Mencari contour
    # --------------------------------------------------------
    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # --------------------------------------------------------
    # 3. Citra segmentasi tetap RGB
    # --------------------------------------------------------
    segmented = arr.copy()

    if contours:

        # Mengambil kontur dengan luas terbesar
        largest_contour = max(
            contours,
            key=cv2.contourArea
        )

        # Ketebalan kontur mengikuti ukuran citra
        thickness = max(
            2,
            int(min(arr.shape[:2]) * 0.006)
        )

        # RGB merah
        cv2.drawContours(
            segmented,
            [largest_contour],
            contourIdx=-1,
            color=(255, 0, 0),
            thickness=thickness,
            lineType=cv2.LINE_AA
        )

    return mask, segmented


def segmentation_visualization(image):
    """
    Fungsi khusus untuk visualisasi segmentasi.

    Return:
        original
        mask
        segmented
    """

    arr = to_rgb(image)

    mask, segmented = segment_image(arr)

    return {
        "original": arr,
        "mask": mask,
        "segmented": segmented
    }


# ============================================================
# ENHANCEMENT - CLAHE
# ============================================================

def enhance_image(
    image,
    clip_limit=2.0,
    tile_size=8
):
    """
    Meningkatkan kontras citra dengan CLAHE.

    CLAHE diaplikasikan pada kanal luminance LAB
    agar warna citra tidak banyak berubah.
    """

    arr = to_rgb(image)

    lab = cv2.cvtColor(
        arr,
        cv2.COLOR_RGB2LAB
    )

    l_channel, a_channel, b_channel = \
        cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(
            int(tile_size),
            int(tile_size)
        )
    )

    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge([
        enhanced_l,
        a_channel,
        b_channel
    ])

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    return enhanced_rgb


# ============================================================
# HAIR REMOVAL
# ============================================================

def hair_removal_steps(
    image,
    kernel_size=17,
    threshold=25,
    inpaint_radius=3
):
    """
    Hair removal menggunakan Black Hat morphology
    dan inpainting.

    Return:
        original
        blackhat
        mask
        hair_removed
        hair_percent
    """

    arr = to_rgb(image)

    h, w = arr.shape[:2]

    gray = cv2.cvtColor(
        arr,
        cv2.COLOR_RGB2GRAY
    )

    # --------------------------------------------------------
    # 1. Black Hat
    # --------------------------------------------------------
    kernel_size = _odd(kernel_size)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_size, kernel_size)
    )

    blackhat = cv2.morphologyEx(
        gray,
        cv2.MORPH_BLACKHAT,
        kernel
    )

    blackhat_display = cv2.normalize(
        blackhat,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    # --------------------------------------------------------
    # 2. Threshold
    # --------------------------------------------------------
    raw_mask = (
        blackhat > int(threshold)
    ).astype(np.uint8) * 255

    # --------------------------------------------------------
    # 3. Mengurangi area tebal
    # --------------------------------------------------------
    thick = cv2.morphologyEx(
        raw_mask,
        cv2.MORPH_OPEN,
        _ellipse(5)
    )

    thin = cv2.subtract(
        raw_mask,
        thick
    )

    # --------------------------------------------------------
    # 4. Deteksi garis tipis dan panjang
    # --------------------------------------------------------
    min_length = max(
        20,
        int(0.04 * max(h, w))
    )

    num_labels, labels, stats, _ = \
        cv2.connectedComponentsWithStats(
            thin,
            connectivity=8
        )

    seeds = np.zeros_like(raw_mask)

    for i in range(1, num_labels):

        component_width = stats[
            i,
            cv2.CC_STAT_WIDTH
        ]

        component_height = stats[
            i,
            cv2.CC_STAT_HEIGHT
        ]

        area = stats[
            i,
            cv2.CC_STAT_AREA
        ]

        length = np.hypot(
            component_width,
            component_height
        )

        if length >= min_length:

            if area / max(length, 1) <= 5:

                seeds[labels == i] = 255

    # --------------------------------------------------------
    # 5. Menghubungkan bagian rambut yang terputus
    # --------------------------------------------------------
    near_seed = cv2.dilate(
        seeds,
        _ellipse(5)
    )

    mask = cv2.bitwise_or(
        seeds,
        cv2.bitwise_and(
            raw_mask,
            near_seed
        )
    )

    # Memperlebar mask sedikit agar rambut tertutup
    mask = cv2.dilate(
        mask,
        _ellipse(3)
    )

    # --------------------------------------------------------
    # 6. Inpainting
    # --------------------------------------------------------
    hair_removed = cv2.inpaint(
        arr,
        mask,
        float(inpaint_radius),
        cv2.INPAINT_TELEA
    )

    hair_percent = float(
        (mask > 0).mean() * 100
    )

    return {
        "original": arr,
        "blackhat": blackhat_display,
        "mask": mask,
        "hair_removed": hair_removed,
        "hair_percent": hair_percent
    }


def remove_hair(
    image,
    kernel_size=17,
    threshold=25,
    inpaint_radius=3
):
    """
    Mengembalikan citra setelah hair removal saja.
    """

    result = hair_removal_steps(
        image,
        kernel_size=kernel_size,
        threshold=threshold,
        inpaint_radius=inpaint_radius
    )

    return result["hair_removed"]


# ============================================================
# GRAYSCALE
# ============================================================

def grayscale_image(image):
    """
    Mengubah RGB menjadi grayscale.

    Return tetap 3-channel RGB agar kompatibel
    dengan tampilan Streamlit dan training.
    """

    arr = to_rgb(image)

    gray = cv2.cvtColor(
        arr,
        cv2.COLOR_RGB2GRAY
    )

    gray_rgb = cv2.cvtColor(
        gray,
        cv2.COLOR_GRAY2RGB
    )

    return gray_rgb


# ============================================================
# PREPROCESSING DISPATCHER
# ============================================================

def preprocess_image(
    image,
    method,
    **options
):
    """
    Dispatcher preprocessing.

    Input:
        image
        method

    Output:
        RGB uint8 image
    """

    arr = to_rgb(image)

    # --------------------------------------------------------
    # ORIGINAL
    # --------------------------------------------------------
    if method == "Original":
        return arr

    # --------------------------------------------------------
    # FILTERING
    # --------------------------------------------------------
    if method == "Filtering":

        filter_type = options.get(
            "filter_type",
            "Gaussian Filter"
        )

        kernel_size = options.get(
            "kernel_size",
            5
        )

        return apply_filter(
            arr,
            filter_type,
            kernel_size
        )

    # --------------------------------------------------------
    # INDIVIDUAL FILTERS
    # --------------------------------------------------------
    if method in FILTER_TYPES:

        return apply_filter(
            arr,
            method,
            options.get("kernel_size", 5)
        )

    # --------------------------------------------------------
    # SEGMENTATION
    # --------------------------------------------------------
    if method == "Segmentation & Masking":

        _, segmented = segment_image(arr)

        return segmented

    # --------------------------------------------------------
    # ENHANCEMENT
    # --------------------------------------------------------
    if method == "Enhancement":

        return enhance_image(
            arr,
            options.get("clip_limit", 2.0),
            options.get("tile_size", 8)
        )

    # --------------------------------------------------------
    # HAIR REMOVAL
    # --------------------------------------------------------
    if method == "Hair Removal":

        return remove_hair(
            arr,
            options.get("kernel_size", 17),
            options.get("threshold", 25),
            options.get("inpaint_radius", 3)
        )

    # --------------------------------------------------------
    # GRAYSCALE
    # --------------------------------------------------------
    if method == "Grayscale":

        return grayscale_image(arr)

    # --------------------------------------------------------
    # UNKNOWN METHOD
    # --------------------------------------------------------
    raise ValueError(
        f"Metode preprocessing tidak dikenal: {method}"
    )
