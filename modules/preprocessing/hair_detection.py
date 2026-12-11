"""Backend deteksi rambut dermatoskopi yang lebih selektif.

Strategi:
- Menggunakan black-hat directional multi-angle untuk menangkap rambut lurus
  maupun sedikit melengkung.
- Menyaring kandidat berdasarkan bentuk memanjang dan ketebalan komponen.
- Tidak menggunakan HoughLinesP, karena garis tepi lesi/tekstur dapat ikut
  terdeteksi sebagai banyak garis palsu.
"""
import cv2
import numpy as np
from .common import to_rgb, _odd


def _line_kernel(length, angle_degrees, thickness=1):
    """Membuat structuring element garis pada orientasi tertentu."""
    length = _odd(length, 5)
    size = length
    kernel = np.zeros((size, size), dtype=np.uint8)

    center = (size // 2, size // 2)
    radius = (length - 1) // 2
    angle = np.deg2rad(angle_degrees)

    dx = int(round(radius * np.cos(angle)))
    dy = int(round(radius * np.sin(angle)))

    p1 = (center[0] - dx, center[1] - dy)
    p2 = (center[0] + dx, center[1] + dy)

    cv2.line(
        kernel, p1, p2, 1,
        thickness=max(1, int(thickness)),
        lineType=cv2.LINE_8
    )
    return kernel


def _directional_blackhat(gray, kernel_size):
    """Respons black-hat maksimum dari beberapa arah dan skala."""
    base = _odd(kernel_size, 7)
    lengths = sorted(set([
        max(9, base - 6),
        base,
        base + 10
    ]))

    response = np.zeros_like(gray, dtype=np.uint8)

    # Sudut dibuat cukup rapat agar rambut yang agak melengkung tetap terwakili.
    for length in lengths:
        for angle in range(0, 180, 15):
            kernel = _line_kernel(length, angle, thickness=1)
            current = cv2.morphologyEx(
                gray,
                cv2.MORPH_BLACKHAT,
                kernel
            )
            response = cv2.max(response, current)

    return response


def _component_is_hair(xs, ys, area, min_length, total_pixels):
    """Menguji apakah satu komponen cukup tipis dan memanjang seperti rambut."""

    if area < 8:
        return False

    # Komponen sangat besar cenderung merupakan tekstur/area lesi, bukan rambut.
    if area > max(80, int(total_pixels * 0.0025)):
        return False

    x_span = int(xs.max() - xs.min() + 1)
    y_span = int(ys.max() - ys.min() + 1)
    major = max(x_span, y_span)
    minor = max(1, min(x_span, y_span))

    if major < min_length:
        return False

    # PCA: rambut lurus atau melengkung biasanya memiliki sebaran piksel
    # dominan pada satu arah. Ini lebih fleksibel daripada rasio bounding-box saja.
    points = np.column_stack((xs.astype(np.float32), ys.astype(np.float32)))
    if len(points) >= 3:
        covariance = np.cov(points, rowvar=False)
        eigenvalues = np.linalg.eigvalsh(covariance)
        eigenvalues = np.sort(np.maximum(eigenvalues, 1e-6))
        elongation = float(np.sqrt(eigenvalues[-1] / eigenvalues[0]))
    else:
        elongation = major / minor

    # Bentuk yang cukup memanjang diterima. Untuk rambut melengkung,
    # izinkan rasio PCA lebih rendah bila ketebalan bounding-box kecil.
    thin_component = minor <= 7
    elongated_component = elongation >= 2.4 or (thin_component and major / minor >= 1.7)

    if not elongated_component:
        return False

    # Batasi area relatif terhadap panjang agar tekstur lesi yang tebal tertolak.
    if area / max(1, major) > 7.5:
        return False

    return True


def detect_hair(image, kernel_size=17, threshold=10, expansion=1):
    """Menghasilkan mask rambut dan directional black-hat response.

    Parameter tetap kompatibel dengan pemanggilan lama dari app.py:
    kernel_size, threshold, dan expansion.
    """
    rgb = to_rgb(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    total_pixels = h * w

    response = _directional_blackhat(gray, kernel_size)

    # Threshold respons black-hat. Nilai UI threshold tetap digunakan,
    # tetapi dibatasi minimum agar noise tekstur tidak mudah lolos.
    response_threshold = max(8, int(threshold))
    _, candidate = cv2.threshold(
        response,
        response_threshold,
        255,
        cv2.THRESH_BINARY
    )

    # Sambungkan fragmen kecil pada rambut yang melengkung, tanpa memperlebar
    # mask secara agresif.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidate = cv2.morphologyEx(
        candidate,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=1
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate,
        connectivity=8
    )

    min_length = max(12, int(min(h, w) * 0.025))
    mask = np.zeros((h, w), dtype=np.uint8)

    for idx in range(1, count):
        x, y, cw, ch, area = stats[idx]
        local_labels = labels[y:y + ch, x:x + cw]
        local_y, local_x = np.where(local_labels == idx)
        local_x = local_x + x
        local_y = local_y + y

        if _component_is_hair(
            local_x, local_y, int(area), min_length, total_pixels
        ):
            mask[labels == idx] = 255

    # Ekspansi hanya sedikit untuk menutup lebar rambut yang terdeteksi.
    # Nilai 2 tetap didukung, tetapi tidak pernah melebar lebih dari itu.
    exp = max(0, min(2, int(expansion)))
    if exp:
        dilation_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (3, 3)
        )
        mask = cv2.dilate(mask, dilation_kernel, iterations=exp)

    return mask, response
