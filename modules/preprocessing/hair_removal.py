"""Backend hair removal menggunakan deteksi rambut selektif dan inpainting."""
import cv2
import numpy as np
from .common import to_rgb
from .hair_detection import detect_hair


def hair_removal_steps(
    image,
    kernel_size=17,
    threshold=10,
    expansion=1,
    inpaint_radius=3
):
    """Menjalankan deteksi rambut dan rekonstruksi area rambut.

    Struktur dictionary keluaran dipertahankan agar tetap kompatibel dengan
    app.py yang sudah ada.
    """
    rgb = to_rgb(image)

    mask, blackhat = detect_hair(
        rgb,
        kernel_size=kernel_size,
        threshold=threshold,
        expansion=expansion
    )

    # Jangan melakukan inpainting bila tidak ada kandidat rambut.
    if np.any(mask):
        radius = max(1, min(5, int(inpaint_radius)))
        removed = cv2.inpaint(
            rgb,
            mask,
            inpaintRadius=radius,
            flags=cv2.INPAINT_TELEA
        )
    else:
        removed = rgb.copy()

    hair_pixels = int(np.count_nonzero(mask))
    total_pixels = int(mask.shape[0] * mask.shape[1])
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
