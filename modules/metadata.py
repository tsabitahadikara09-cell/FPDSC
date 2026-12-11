"""Metadata dataset: label dari CSV Ground Truth + info teknis tiap file gambar."""

from pathlib import Path

import pandas as pd
from PIL import Image

from modules.dataset import CLASS_NAMES, build_image_map, load_labels


def build_metadata():
    """Return (DataFrame, error_message). error_message None jika berhasil."""
    try:
        labels = load_labels()
    except Exception as exc:
        return pd.DataFrame(), str(exc)

    image_map = build_image_map()
    rows = []

    for _, item in labels.iterrows():
        path = image_map.get(item["image_id"])
        info = {
            "image_id": item["image_id"],
            "label": item["label"],
            "class_name": CLASS_NAMES[item["label"]],
            "source_csv": item["source"],
            "image_available": False,
            "format": None,
            "width": None,
            "height": None,
            "aspect_ratio": None,
            "size_kb": None,
            "image_path": "",
        }

        if path is not None:
            try:
                with Image.open(path) as img:
                    info["format"] = img.format
                    info["width"], info["height"] = img.size
                info["aspect_ratio"] = round(info["width"] / info["height"], 2)
                info["size_kb"] = round(Path(path).stat().st_size / 1024, 1)
                info["image_path"] = str(path)
                info["image_available"] = True
            except Exception:
                pass

        rows.append(info)

    metadata = pd.DataFrame(rows)
    if metadata.empty:
        return metadata, "Metadata kosong: tidak ada baris dengan label MEL/NV/BKL."
    return metadata, None
