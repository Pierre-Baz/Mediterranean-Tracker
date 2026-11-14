"""Paths, manifests and image normalization shared by the dataset collectors."""

import csv
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
MIN_SIDE = 160
MAX_SIDE = 512


def read_table(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def release_label(collection, folder):
    if collection == "ffocat" and folder.startswith("CIRFOOD-"):
        return folder.partition("_")[2].strip()
    return folder


def write_table(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_image(raw, relative_path):
    """Decode, orient and resize a photo, then record hashes for duplicate checks."""
    with Image.open(io.BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if min(image.size) < MIN_SIDE:
            raise ValueError("Image is too small")
        if max(image.size) / min(image.size) > 4:
            raise ValueError("Image is unusually wide or tall")
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        width, height = image.size
        pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
        difference_hash = 0
        for y in range(8):
            for x in range(8):
                offset = y * 9 + x
                difference_hash = (difference_hash << 1) | (pixels[offset] > pixels[offset + 1])

        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=88, optimize=True)
        data = buffer.getvalue()

    path = ROOT / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return {
        "path": relative_path,
        "width": width,
        "height": height,
        "sha256": hashlib.sha256(data).hexdigest(),
        "dhash": f"{difference_hash:016x}",
    }
