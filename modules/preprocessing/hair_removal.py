"""Backend hair removal menggunakan deteksi rambut dan inpainting."""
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
