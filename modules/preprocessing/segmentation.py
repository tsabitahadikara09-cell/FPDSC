"""Backend segmentasi dan masking Otsu; terpisah dari hair removal UI."""
import cv2
import numpy as np
from .common import to_rgb, _resize_if_needed, _restore_size
from .hair_detection import detect_hair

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
