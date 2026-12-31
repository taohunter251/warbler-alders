from __future__ import annotations

import io

import numpy as np
from PIL import Image

SIDE, FAR, LEAST, MOST, SAME = 384, 40.0, 300, 0.9, 0.80
PLAIN, FEW = 0.90, 100


def mask(image: bytes) -> np.ndarray | None:
    picture = Image.open(io.BytesIO(image)).convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")
    pixels = np.asarray(flat.resize((SIDE, SIDE), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    inside = ((pixels - np.median(border, axis=0)) ** 2).sum(axis=2) > FAR ** 2
    if inside.sum() < LEAST or inside.mean() > MOST:
        return None
    rows, columns = np.where(inside)
    crop = inside[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    height, width = crop.shape
    scale = 256 / max(height, width)
    width, height = max(1, round(scale * width)), max(1, round(scale * height))
    square = Image.new("L", (256, 256))
    square.paste(Image.fromarray(crop.astype("uint8") * 255).resize((width, height), Image.Resampling.BILINEAR), ((256 - width) // 2, (256 - height) // 2))
    return np.array(square) > 127


def overlap(photo: bytes, front: bytes) -> float | None:
    one, other = mask(photo), mask(front)
    return None if one is None or other is None else float((one & other).sum() / (one | other).sum())


def off(photo: bytes, front: bytes) -> bool:
    try:
        shared = overlap(photo, front)
    except Exception:
        return True
    return shared is None or shared < SAME


def inner_detail(image: bytes) -> float | None:
    """Mean brightness step between neighbouring pixels inside the object, its longest side at 256."""
    picture = Image.open(io.BytesIO(image)).convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")
    pixels = np.asarray(flat, dtype=np.float32)
    paper = np.median(np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])), axis=0)
    rows, columns = np.where(((pixels - paper) ** 2).sum(2) > FAR ** 2)
    if not len(rows):
        return None
    crop = flat.crop((int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1))
    small = crop.resize(tuple(max(1, round(256 * side / max(crop.size))) for side in crop.size), Image.Resampling.BOX)
    pixels = np.asarray(small, dtype=np.float32)
    inside = ((pixels - paper) ** 2).sum(2) > FAR ** 2
    for _ in range(2):
        wide = np.pad(inside, 1)
        inside = inside & wide[:-2, 1:-1] & wide[2:, 1:-1] & wide[1:-1, :-2] & wide[1:-1, 2:]
    light = pixels @ np.array([0.299, 0.587, 0.114])
    steps = np.concatenate((np.abs(np.diff(light, axis=0))[inside[1:] & inside[:-1]], np.abs(np.diff(light, axis=1))[inside[:, 1:] & inside[:, :-1]]))
    return float(steps.mean()) if steps.size >= FEW else None


def plainer(photo: bytes, front: bytes) -> bool:
    try:
        wanted, now = inner_detail(photo), inner_detail(front)
    except Exception:
        return True
    return not wanted or not now or now < PLAIN * wanted
