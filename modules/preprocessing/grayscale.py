"""Backend konversi grayscale."""
import cv2
from .common import to_rgb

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
