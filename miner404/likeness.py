from __future__ import annotations

import io

import numpy as np
from PIL import Image

OTHER_PHOTOS = True
STEPS = (4, 8, 12)
LEAST = 0.03
RULE = (1.301, -0.313, 0.105, 0.034, -0.067, -0.015)
FRAME, SIDE, CELLS = 512, 96, 16
LIGHT = (0.299, 0.587, 0.114)
BY_VIEW = ((0.1714, -0.2695), (0.1823, -0.2518), (0.4984, -0.1048), (-0.4009, -0.107))
WEIGHTS = (-0.0571, -0.4634, 1.3102, 0.4159, -1.2347, 0.8663, 1.1178, 2.6226, 0.4804, 1.2856)


def _cells(values: np.ndarray) -> np.ndarray:
    h, w = values.shape[:2]
    ys, xs = (np.arange(CELLS + 1) * h) // CELLS, (np.arange(CELLS + 1) * w) // CELLS
    total = np.zeros((h + 1, w + 1, *values.shape[2:]))
    total[1:, 1:] = values.cumsum(0).cumsum(1)
    out = total[ys[1:]][:, xs[1:]] - total[ys[:-1]][:, xs[1:]] - total[ys[1:]][:, xs[:-1]] + total[ys[:-1]][:, xs[:-1]]
    size = np.outer(ys[1:] - ys[:-1], xs[1:] - xs[:-1])
    return out / size.reshape(CELLS, CELLS, *([1] * (values.ndim - 2)))


def _sized(values: np.ndarray, height: int, width: int) -> np.ndarray:
    h, w = values.shape[:2]
    ys = np.minimum(((np.arange(height) + 0.5) * h / height).astype(int), h - 1)
    xs = np.minimum(((np.arange(width) + 0.5) * w / width).astype(int), w - 1)
    return values[ys][:, xs]


def _grey(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * LIGHT[0] + rgb[..., 1] * LIGHT[1] + rgb[..., 2] * LIGHT[2]


def _alike(a: np.ndarray, b: np.ndarray, level: bool = True) -> float:
    a, b = (x.ravel() - (x.mean() if level else 0.0) for x in (a, b))
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def _directions(light: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gx, gy = np.zeros_like(light), np.zeros_like(light)
    gx[:, 1:-1], gy[1:-1] = light[:, 2:] - light[:, :-2], light[2:] - light[:-2]
    force = np.hypot(gx, gy) * mask
    turn = (np.arctan2(gy, gx) % np.pi) / np.pi * 6
    low = np.floor(turn).astype(int) % 6
    part = turn - np.floor(turn)
    layers = np.zeros((*light.shape, 6))
    rows, cols = np.indices(light.shape)
    layers[rows, cols, low] = force * (1 - part)
    layers[rows, cols, (low + 1) % 6] += force * part
    cells = np.sqrt(np.maximum(0, _cells(layers)))
    return cells / (np.sqrt((cells ** 2).sum(-1, keepdims=True)) + 0.5)


class Shot:
    def __init__(self, rgb: np.ndarray, mask: np.ndarray) -> None:
        ys, xs = np.nonzero(mask)
        self.ok = ys.size >= 40
        if not self.ok:
            return
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        self.height, self.width = y1 - y0, x1 - x0
        cut, inside = rgb[y0:y1, x0:x1].astype(np.float64), mask[y0:y1, x0:x1]
        self.fine, self.coarse = self._detail(_grey(cut), inside)
        flat = np.where(inside[..., None], cut, cut[inside].mean(0))
        square, self.outline = _sized(flat, SIDE, SIDE), _sized(inside, SIDE, SIDE)
        light = _grey(square)
        steps = np.zeros_like(light)
        steps[:, 1:] += np.abs(np.diff(light, axis=1)) * (self.outline[:, 1:] & self.outline[:, :-1])
        steps[1:] += np.abs(np.diff(light, axis=0)) * (self.outline[1:] & self.outline[:-1])
        self.lines = np.sqrt(np.maximum(0, _cells(steps)))
        self.turns = _directions(light, self.outline)
        self.tone = _cells(light)
        self.shape = self._true_shape(inside, int(ys.size))
        bins = (cut[inside] // 64).astype(int)
        self.colours = np.bincount(bins[:, 0] * 16 + bins[:, 1] * 4 + bins[:, 2], minlength=64) / ys.size

    @staticmethod
    def _detail(light: np.ndarray, keep: np.ndarray) -> tuple[float, float]:
        sums = []
        for _ in range(3):
            if min(light.shape) < 6:
                sums.append(0.0)
                continue
            ok = keep[:-1, :-1] & keep[1:, :-1] & keep[:-1, 1:]
            sums.append(float(((np.abs(np.diff(light, axis=1))[:-1] + np.abs(np.diff(light, axis=0))[:, :-1]) * ok).sum()) / FRAME ** 2)
            h, w = light.shape[0] // 2, light.shape[1] // 2
            light = light[:h * 2, :w * 2].reshape(h, 2, w, 2).mean((1, 3))
            keep = keep[:h * 2, :w * 2].reshape(h, 2, w, 2).all((1, 3))
        return sums[0], sums[2]

    @staticmethod
    def _true_shape(inside: np.ndarray, count: int) -> np.ndarray:
        scale = SIDE * 0.62 / np.sqrt(count)
        h, w = (min(SIDE * 2, max(4, round(side * scale))) for side in inside.shape)
        shape, cover = _sized(inside, h, w), np.zeros((SIDE * 2, SIDE * 2), bool)
        cy, cx = (np.nonzero(shape)[k].mean() for k in (0, 1))
        top, left = int(np.clip(round(SIDE - cy), 0, SIDE * 2 - h)), int(np.clip(round(SIDE - cx), 0, SIDE * 2 - w))
        cover[top:top + h, left:left + w] = shape
        return cover


def photo_shot(photo: bytes) -> Shot | None:
    rgb = np.asarray(Image.open(io.BytesIO(photo)).convert("RGB").resize((FRAME, FRAME), Image.Resampling.BILINEAR))
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    shot = Shot(rgb, ((rgb.astype(np.float64) - np.median(border, axis=0)) ** 2).sum(2) > 1600.0)
    return shot if shot.ok else None


def measures(view: Shot, photo: Shot) -> np.ndarray:
    return np.array([
        np.log(view.height / FRAME), np.log(view.width / FRAME), np.log(view.fine + 1e-3), np.log(view.coarse + 1e-3),
        _overlap(view.outline, photo.outline), _overlap(view.shape, photo.shape), _alike(view.lines, photo.lines),
        _alike(view.turns, photo.turns, False), _alike(view.tone, photo.tone), float(np.minimum(view.colours, photo.colours).sum())])


def look(sheet: bytes, photo: Shot) -> np.ndarray | None:
    grid = Image.open(io.BytesIO(sheet)).convert("RGB")
    w, h = grid.width // 2, grid.height // 2
    out = []
    for x, y in ((0, 0), (w, 0), (0, h), (w, h)):
        rgb = np.asarray(grid.crop((x, y, x + w, y + h)).resize((FRAME, FRAME), Image.Resampling.BOX))
        shot = Shot(rgb, rgb.min(2) < 248)
        if not shot.ok:
            return None
        out.append(measures(shot, photo))
    return np.array(out)


def gains(step: int, was: np.ndarray, now: np.ndarray) -> list[float]:
    s = step / 10
    change = np.clip(now - was, -1.0, 1.0)
    return [a * s + b * s * s + sum(w * float(d) for w, d in zip(WEIGHTS, row, strict=True)) for (a, b), row in zip(BY_VIEW, change, strict=True)]


def nearer(goal: float, step: int) -> float:
    return (abs(goal) - abs(step - goal)) / 8


def worth(views: list[float], step: int, asked: int, above: float | None) -> float:
    seen = 0.0 if above is None or above >= 50 else max(0.0, min(above, 45.0) - 9.0)
    s = step / 8
    terms = (sum(views) / len(views), min(views), nearer(asked, step), 0.0 if above is None else nearer(seen, step), s, s * s)
    return round(sum(w * v for w, v in zip(RULE, terms, strict=True)), 6)
