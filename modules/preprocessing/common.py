"""Helper umum preprocessing DermaCNN. Logika diambil dari implementasi asli."""
import cv2
import numpy as np
from PIL import Image

def _odd(value, minimum=3):
    value = int(value)

    if value < minimum:
        value = minimum

    if value % 2 == 0:
        value += 1

    return value

def to_rgb(image):
    """
    Mengubah input PIL / numpy menjadi RGB uint8.
    """

    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        return np.asarray(image, dtype=np.uint8)

    image = np.asarray(image)

    if image.ndim == 2:
        image = cv2.cvtColor(
            image.astype(np.uint8),
            cv2.COLOR_GRAY2RGB
        )

    elif image.ndim == 3:

        if image.shape[2] == 4:
            image = image[:, :, :3]

        elif image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)

    image = np.clip(image, 0, 255).astype(np.uint8)

    return image

def _resize_if_needed(image, max_side=700):
    """
    Resize untuk mempercepat proses.
    """

    h, w = image.shape[:2]

    largest = max(h, w)

    if largest <= max_side:
        return image, 1.0

    scale = max_side / largest

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    return resized, scale

def _restore_size(image, original_shape):
    """
    Mengembalikan ukuran citra ke ukuran asli.
    """

    h, w = original_shape[:2]

    if image.shape[:2] != (h, w):

        image = cv2.resize(
            image,
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )

    return image
