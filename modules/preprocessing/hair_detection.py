"""Backend deteksi rambut dermatoskopi."""
import cv2
import numpy as np
from .common import to_rgb, _odd

def detect_hair(image, kernel_size=17, threshold=10, expansion=1):
    """Detect long, thin dark hairs using edge-based Hough lines and black-hat support."""
    rgb = to_rgb(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel_size = _odd(kernel_size, 5)
    blackhat = cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    )
    # Black-hat is used as a supporting response, not directly as a mask (it
    # otherwise captures skin texture and lesion detail excessively).
    edges = cv2.Canny(gray, 35, 100)
    h, w = gray.shape
    min_length = max(28, int(min(h, w) * 0.075))
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=25,
        minLineLength=min_length, maxLineGap=max(6, min_length // 5)
    )
    mask = np.zeros((h, w), dtype=np.uint8)
    if lines is not None:
        # OpenCV versions may return Hough lines as (N, 1, 4) or (N, 4).
        # Flatten both layouts safely to avoid IndexError.
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = map(int, line)
            length = float(np.hypot(x2 - x1, y2 - y1))
            if length >= min_length:
                cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=3, lineType=cv2.LINE_AA)
    # Keep detected line pixels that have some dark-hair response, but don't
    # require it everywhere because thin hairs can be low contrast.
    support = cv2.dilate(blackhat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    _, support = cv2.threshold(support, max(2, int(threshold)//2), 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(mask, support)
    exp = max(0, min(3, int(expansion)))
    if exp:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=exp)
    return mask, blackhat
