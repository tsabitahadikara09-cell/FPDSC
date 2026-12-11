"""Backend Segmentation & Masking untuk DermaCNN.

UI tetap berada di app.py. Fungsi segment_image mempertahankan signature lama
agar kompatibel dengan pemanggilan dari app.py.

Alur:
1. Deteksi konservatif rambut yang menyentuh tepi gambar.
2. Inpainting rambut sebelum segmentasi (rambut tidak dipotong dari mask akhir).
3. GrabCut dengan background di luar ROI sebagai DEFINITE background.
4. Morphological cleanup dan pengisian area utama lesi.
5. Otsu dihitung sebagai nilai threshold informatif untuk UI.
"""

import cv2
import numpy as np

from .common import to_rgb, _resize_if_needed, _restore_size


def _largest_component(mask):
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask, dtype=np.uint8)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == idx, 255, 0).astype(np.uint8)


def _fill_largest_contour(mask):
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return np.zeros_like(mask, dtype=np.uint8)
    contour = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    return filled


def _detect_border_hairs(rgb):
    """Deteksi rambut panjang yang masuk/keluar dari tepi citra.

    Tidak memakai semua garis Hough di seluruh gambar karena pola jaringan,
    tekstur, dan struktur internal lesi sering salah terdeteksi sebagai rambut.
    Kandidat hanya diterima jika salah satu ujung garis dekat tepi gambar dan
    memiliki respons black-hat yang cukup.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    min_dim = min(h, w)
    kernel = max(15, int(min_dim * 0.045))
    if kernel % 2 == 0:
        kernel += 1

    blackhat = cv2.morphologyEx(
        gray,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel)),
    )
    edges = cv2.Canny(gray, 35, 100)
    min_length = max(28, int(min_dim * 0.075))
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=25,
        minLineLength=min_length,
        maxLineGap=max(6, min_length // 5),
    )

    hair = np.zeros((h, w), dtype=np.uint8)
    if lines is None:
        return hair

    margin = max(5, int(min_dim * 0.035))

    def near_border(x, y):
        return (
            x <= margin or x >= w - 1 - margin
            or y <= margin or y >= h - 1 - margin
        )

    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < min_length:
            continue
        if not (near_border(x1, y1) or near_border(x2, y2)):
            continue

        line = np.zeros((h, w), dtype=np.uint8)
        cv2.line(
            line,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            255,
            thickness=1,
            lineType=cv2.LINE_AA,
        )
        response = blackhat[line > 0]
        if response.size and float(np.mean(response)) >= 2.0:
            cv2.line(
                hair,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                255,
                thickness=2,
                lineType=cv2.LINE_AA,
            )

    hair = cv2.dilate(
        hair,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    return hair


def _grabcut_lesion(rgb):
    """Segmentasi lesi di ROI tengah dengan background luar yang dikunci."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0]

    cx, cy = w // 2, h // 2
    yy, xx = np.mgrid[0:h, 0:w]

    # ROI dibuat cukup lebar untuk lesi dermoskopi yang sedikit tidak simetris.
    outer = (
        ((xx - cx) / (w * 0.34)) ** 2
        + ((yy - cy) / (h * 0.37)) ** 2
    ) <= 1.0
    inner = (
        ((xx - cx) / (w * 0.065)) ** 2
        + ((yy - cy) / (h * 0.075)) ** 2
    ) <= 1.0

    # PENTING: area luar ROI adalah definite background, bukan probable background.
    # Ini mencegah rambut dari tepi gambar ikut dipilih oleh GrabCut.
    gc_mask = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
    gc_mask[outer] = cv2.GC_PR_FGD
    gc_mask[inner] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(
            rgb,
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
        # Fallback Otsu dibatasi ROI; tetap menjaga format keluaran.
        blurred = cv2.GaussianBlur(luminance, (5, 5), 0)
        _, mask = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        mask = cv2.bitwise_and(mask, outer.astype(np.uint8) * 255)

    # Hilangkan serabut/tonjolan tipis, lalu satukan bagian lesi yang berdekatan.
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1,
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        iterations=2,
    )
    mask = _largest_component(mask)
    mask = _fill_largest_contour(mask)

    # Kunci ulang area di luar ROI setelah morfologi.
    mask[~outer] = 0
    return mask, luminance


def segment_image(
    image,
    sensitivity=None,
    min_area=None,
    smoothing=None,
    return_threshold=False,
    **kwargs,
):
    """Menghasilkan (mask, segmented) atau (mask, segmented, threshold)."""
    original = to_rgb(image)
    work, _ = _resize_if_needed(original, max_side=700)

    # Rambut tepi di-inpaint sebelum segmentasi, bukan dihapus dari mask akhir.
    # Ini mencegah lubang/garis hitam terbentuk di dalam area lesi.
    hair_mask = _detect_border_hairs(work)
    if np.any(hair_mask):
        clean = cv2.inpaint(work, hair_mask, 3, cv2.INPAINT_TELEA)
    else:
        clean = work.copy()

    mask, luminance = _grabcut_lesion(clean)

    # Nilai Otsu dipertahankan untuk ditampilkan oleh UI yang sudah ada.
    blurred = cv2.GaussianBlur(luminance, (5, 5), 0)
    threshold_value, _ = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )

    mask = _restore_size(mask, original.shape)
    mask = (mask > 0).astype(np.uint8) * 255
    segmented = cv2.bitwise_and(clean, clean, mask=mask)

    if return_threshold:
        return mask, segmented, int(threshold_value)
    return mask, segmented


def segmentation_contour(image, mask, color=(255, 0, 0), thickness=2):
    """Fungsi kontur opsional; tidak digunakan untuk tampilan mask utama."""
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
