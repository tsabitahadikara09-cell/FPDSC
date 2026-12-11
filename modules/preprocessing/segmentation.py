"""Backend segmentasi lesi kulit untuk DermaCNN.

UI tetap berada di app.py. Modul ini menghasilkan mask biner lesi dan citra RGB
bermasker. Rambut/garis tipis dikeluarkan dari mask setelah proses morfologi agar
tidak tersambung kembali ke area lesi.
"""

import cv2
import numpy as np

from .common import to_rgb, _resize_if_needed, _restore_size


def _odd(value, minimum=3):
    value = max(minimum, int(value))
    return value if value % 2 else value + 1


def _detect_hair_lines(rgb):
    """Deteksi konservatif rambut berbentuk garis tipis dan memanjang.

    Garis kandidat diranking berdasarkan panjang dan respons black-hat.
    Jumlah piksel yang dihapus dibatasi agar tekstur lesi tidak ikut terhapus
    ketika citra memiliki banyak struktur linear.
    """
    image = to_rgb(rgb)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    kernel_size = _odd(max(15, int(min(h, w) * 0.045)), 5)
    horizontal = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, 3))
    )
    vertical = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, kernel_size))
    )
    response = cv2.max(horizontal, vertical)

    edges = cv2.Canny(gray, 40, 115)
    min_length = max(24, int(min(h, w) * 0.10))
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=max(18, int(min(h, w) * 0.055)),
        minLineLength=min_length,
        maxLineGap=max(5, int(min(h, w) * 0.025)),
    )

    hair = np.zeros((h, w), dtype=np.uint8)
    if lines is None:
        return hair

    candidates = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < min_length:
            continue
        line = np.zeros((h, w), dtype=np.uint8)
        cv2.line(line, (int(x1), int(y1)), (int(x2), int(y2)), 255, 1, cv2.LINE_AA)
        values = response[line > 0]
        strength = float(np.mean(values)) if values.size else 0.0
        if strength >= 3.5:
            # Utamakan garis panjang dengan respons gelap yang kuat.
            candidates.append((strength * np.sqrt(length), length, strength, (x1, y1, x2, y2)))

    candidates.sort(reverse=True, key=lambda item: item[0])
    max_pixels = int(h * w * 0.04)
    for _, length, strength, coords in candidates:
        x1, y1, x2, y2 = map(int, coords)
        trial = hair.copy()
        cv2.line(trial, (x1, y1), (x2, y2), 255, 2, cv2.LINE_AA)
        if np.count_nonzero(trial) <= max_pixels:
            hair = trial

    hair = cv2.dilate(
        hair,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    return hair


def _estimate_seed_center(lab_l):
    """Pusat awal lesi; dataset dermoskopi umumnya menempatkan lesi di tengah."""
    h, w = lab_l.shape
    return w // 2, h // 2


def _largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == index, 255, 0).astype(np.uint8)


def _fill_main_region(mask):
    """Isi lubang tekstur kecil agar mask merepresentasikan satu area lesi."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask)
    largest = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [largest], -1, 255, thickness=cv2.FILLED)
    return filled


def _grabcut_lesion(rgb, hair_mask):
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0]
    cx, cy = _estimate_seed_center(luminance)

    # Rambut di-inpaint untuk membantu GrabCut mengenali batas lesi,
    # tetapi exclusion mask asli tetap disimpan untuk tahap akhir.
    clean = cv2.inpaint(rgb, hair_mask, 3, cv2.INPAINT_TELEA) if np.any(hair_mask) else rgb.copy()

    yy, xx = np.mgrid[0:h, 0:w]
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

    # Area kandidat tidak memenuhi seluruh gambar; fokus ke area sekitar lesi.
    outer = (((xx - cx) / (w * 0.31)) ** 2 + ((yy - cy) / (h * 0.34)) ** 2) <= 1.0
    inner = (((xx - cx) / (w * 0.075)) ** 2 + ((yy - cy) / (h * 0.085)) ** 2) <= 1.0
    gc_mask[outer] = cv2.GC_PR_FGD
    gc_mask[inner] = cv2.GC_FGD

    # Bagian sangat luar menjadi background pasti, menjaga mask tidak melebar.
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(
            clean,
            gc_mask,
            None,
            bgd_model,
            fgd_model,
            6,
            cv2.GC_INIT_WITH_MASK,
        )
        mask = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
            255,
            0,
        ).astype(np.uint8)
    except cv2.error:
        # Fallback aman jika GrabCut gagal pada citra tertentu.
        gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        mask = cv2.bitwise_and(mask, outer.astype(np.uint8) * 255)

    # Bersihkan noise dan satukan bagian lesi yang berdekatan.
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        iterations=2,
    )
    mask = _largest_component(mask)
    mask = _fill_main_region(mask)

    # Keluarkan rambut setelah operasi morfologi agar garis tidak tersambung lagi.
    if np.any(hair_mask):
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(hair_mask))

    # Hilangkan sisa komponen kecil yang terpisah setelah exclusion rambut.
    mask = _largest_component(mask)
    return mask, luminance



def _trim_top_hair_extension(mask, hair_mask):
    """Buang tonjolan mask di atas lesi jika rambut terdeteksi masuk dari tepi atas.

    Pada beberapa citra NV, rambut panjang dari tepi atas tersambung ke area
    lesi sehingga GrabCut menganggap area di sepanjang rambut sebagai bagian
    lesi. Pemotongan hanya aktif bila hair mask benar-benar menyentuh tepi atas.
    Batas potong ditentukan dari baris pertama yang sudah memiliki lebar dan
    jumlah piksel mask yang cukup besar untuk mewakili badan lesi, bukan garis.
    """
    result = mask.copy()
    h, w = result.shape[:2]

    if hair_mask is None or not np.any(hair_mask[:3, :]):
        return result

    min_span = max(18, int(w * 0.10))
    min_pixels = max(12, int(w * 0.035))
    lesion_top = None

    for y in range(h):
        xs = np.flatnonzero(result[y] > 0)
        if xs.size == 0:
            continue

        span = int(xs[-1] - xs[0] + 1)
        if span >= min_span and xs.size >= min_pixels:
            lesion_top = y
            break

    if lesion_top is None or lesion_top <= 1:
        return result

    # Sisakan satu baris penyangga agar batas atas lesi tidak terpotong terlalu jauh.
    result[:max(0, lesion_top - 1), :] = 0

    # Pastikan hanya komponen utama yang tersisa setelah tonjolan rambut diputus.
    return _largest_component(result)

def segment_image(
    image,
    sensitivity=None,
    min_area=None,
    smoothing=None,
    return_threshold=False,
    **kwargs,
):
    """Segmentasi area lesi.

    Parameters lama dipertahankan agar kompatibel dengan app.py.
    Returns:
        (mask, segmented) atau (mask, segmented, threshold) jika
        return_threshold=True.
    """
    original = to_rgb(image)
    work, _ = _resize_if_needed(original, max_side=700)

    hair_mask = _detect_hair_lines(work)
    mask, luminance = _grabcut_lesion(work, hair_mask)

    # Khusus rambut yang masuk dari tepi atas: cegah tonjolan mask mengikuti
    # rambut ke area kulit di atas lesi. Tidak mengubah citra tanpa rambut tepi atas.
    mask = _trim_top_hair_extension(mask, hair_mask)

    # Threshold Otsu tetap dihitung dan ditampilkan di UI sebagai informasi.
    # Mask akhir menggunakan GrabCut + refinement agar tidak mengikutsertakan
    # semua piksel gelap seperti yang terjadi pada Otsu tunggal.
    blurred_l = cv2.GaussianBlur(luminance, (5, 5), 0)
    threshold_value, _ = cv2.threshold(
        blurred_l,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )

    mask = _restore_size(mask, original.shape)
    mask = (mask > 0).astype(np.uint8) * 255
    segmented = cv2.bitwise_and(original, original, mask=mask)

    if return_threshold:
        return mask, segmented, int(threshold_value)
    return mask, segmented


def segmentation_contour(image, mask, color=(255, 0, 0), thickness=2):
    """Opsional: gambar kontur RGB. Tidak dipakai pada UI mask utama."""
    rgb = to_rgb(image).copy()
    binary = np.asarray(mask, dtype=np.uint8)
    if binary.ndim == 3:
        binary = binary[..., 0]
    if binary.max() <= 1:
        binary = binary * 255
    if binary.shape[:2] != rgb.shape[:2]:
        binary = cv2.resize(
            binary,
            (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(rgb, contours, -1, color, int(thickness))
    return rgb
