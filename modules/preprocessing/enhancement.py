"""Backend enhancement CLAHE."""
import cv2
from .common import to_rgb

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
