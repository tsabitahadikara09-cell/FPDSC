"""Backend filtering: Mean, Median, Gaussian."""
import cv2
from .common import to_rgb, _odd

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
