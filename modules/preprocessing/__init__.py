"""API kompatibilitas preprocessing DermaCNN. Fungsi tiap proses tetap berada di file terpisah."""
from .common import to_rgb
from .filtering import apply_filter, difference_image
from .segmentation import segment_image, segmentation_contour
from .enhancement import enhance_image
from .hair_detection import detect_hair
from .hair_removal import hair_removal_steps
from .grayscale import grayscale_image

PREPROCESS_PAGES = ["Filtering", "Segmentation & Masking", "Enhancement", "Hair Removal", "Grayscale"]
FILTER_TYPES = ["Mean Filter", "Median Filter", "Gaussian Filter"]
METHOD_DESCRIPTIONS = {
    "Original": "Citra asli tanpa preprocessing.",
    "Mean Filter": "Mengurangi noise menggunakan rata-rata lokal.",
    "Median Filter": "Mengurangi noise impulsif dengan median lokal.",
    "Gaussian Filter": "Menghaluskan citra dengan Gaussian kernel.",
    "Segmentation & Masking": "Memisahkan lesi dari background.",
    "Enhancement": "Meningkatkan kontras menggunakan CLAHE.",
    "Hair Removal": "Mendeteksi rambut gelap dan merekonstruksi area rambut.",
    "Grayscale": "Mengubah citra RGB menjadi grayscale.",
}

def preprocess_image(image, method="Original", **options):
    rgb = to_rgb(image)
    if method == "Original": return rgb
    if method in FILTER_TYPES:
        return apply_filter(rgb, filter_type=method, kernel_size=options.get("kernel_size", 5), sigma=options.get("sigma", 1.0))
    if method == "Segmentation & Masking":
        return segment_image(rgb, sensitivity=options.get("sensitivity", 55), min_area=options.get("min_area", 0.01), smoothing=options.get("smoothing", 2))[1]
    if method == "Enhancement":
        return enhance_image(rgb, clip_limit=options.get("clip_limit", 2.0), tile_size=options.get("tile_size", 8))
    if method == "Hair Removal":
        return hair_removal_steps(rgb, kernel_size=options.get("kernel_size", 17), threshold=options.get("threshold", 10), expansion=options.get("expansion", 1), inpaint_radius=options.get("inpaint_radius", 3))["hair_removed"]
    if method == "Grayscale": return grayscale_image(rgb)
    return rgb
