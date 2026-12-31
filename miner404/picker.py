from __future__ import annotations

import io
import json
import math
import mmap
import struct
import zipfile
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .compare import Rater, Views

PATCH, REGISTERS, FRAME, SIDE, PHOTO = 14, 4, 512, 504, 518
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
ROWS, WIDE_ROWS = 512, 1024
WORK_LIMIT = 12_000.0
Shown = tuple[np.ndarray, np.ndarray]


def opened(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as image:
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            flat = Image.new("RGBA", image.size, (255, 255, 255, 255))
            flat.alpha_composite(image)
            image = flat
        return np.asarray(image.convert("RGB"))


def gelu(x: np.ndarray) -> np.ndarray:
    for start in range(0, len(x), 32):
        part = x[start:start + 32]
        y = part * part
        y *= 0.044715
        y += 1
        y *= part
        y *= -2 * math.sqrt(2 / math.pi)
        np.exp(np.minimum(y, 80, out=y), out=y)
        y += 1
        part /= y
    return x


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    y = np.exp(x - x.max(axis, keepdims=True))
    return y / y.sum(axis, keepdims=True)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.sqrt((x * x).sum(-1, keepdims=True)), 1e-12)


def cells(pixels: np.ndarray) -> np.ndarray:
    n = pixels.shape[0] // PATCH
    return pixels[:n * PATCH, :n * PATCH].reshape(n, PATCH, n, PATCH, 3).transpose(0, 2, 4, 1, 3).reshape(n * n, 3, PATCH * PATCH)


def subject(pixels: np.ndarray, whole: np.ndarray) -> np.ndarray:
    edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]]).astype(np.int64)
    middle = np.sort(edge, axis=0)[(len(edge) - 1) // 2]
    n = pixels.shape[0] // PATCH
    wide = np.pad((np.abs(whole.astype(np.int64) - middle[None, :, None]).max((1, 2)) > 14).reshape(n, n), 1)
    grown = np.zeros((n, n), bool)
    for dy in range(3):
        for dx in range(3):
            grown |= wide[dy:dy + n, dx:dx + n]
    return np.flatnonzero(grown) if 0.05 < grown.mean() < 0.97 else np.arange(n * n)


def photo_cells(raw: bytes) -> Shown:
    pixels = np.asarray(Image.fromarray(opened(raw)).resize((PHOTO, PHOTO), Image.Resampling.BICUBIC))
    whole = cells(pixels)
    keep = subject(pixels, whole)
    return whole[keep], keep


def view_cells(raw: bytes) -> Shown:
    pixels, edge = opened(raw), (FRAME - SIDE) // 2
    if pixels.shape[0] != FRAME:
        pixels = np.asarray(Image.fromarray(pixels).resize((FRAME, FRAME), Image.Resampling.BOX))
    whole = cells(pixels[edge:edge + SIDE, edge:edge + SIDE])
    keep = np.flatnonzero(whole.min((1, 2)) < 250)
    return whole[keep], keep


def spans(lengths: Sequence[int]) -> list[slice]:
    edges = np.cumsum([0, *lengths])
    return [slice(int(a), int(b)) for a, b in zip(edges, edges[1:])]


def mapped(path: Path) -> dict[str, np.ndarray]:
    arrays = {}
    with path.open("rb") as handle, zipfile.ZipFile(handle) as pack:
        whole = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ, trackfd=False)
        for one in pack.infolist():
            handle.seek(one.header_offset + 26)
            handle.seek(sum(struct.unpack("<HH", handle.read(4))), io.SEEK_CUR)
            if one.compress_type != zipfile.ZIP_STORED or np.lib.format.read_magic(handle) != (1, 0):
                raise ValueError(f"{path.name} must hold plain uncompressed arrays")
            shape, _, kind = np.lib.format.read_array_header_1_0(handle)
            arrays[one.filename.removesuffix(".npy")] = np.frombuffer(whole, kind, math.prod(shape), handle.tell()).reshape(shape)
    return arrays


class Weights:
    def __init__(self, folder: Path):
        plan = json.loads((folder / "picker.json").read_text())
        self.w = {}
        for part in plan["parts"]:
            self.w |= mapped(folder / part)
        if (plan["frame"], plan["side"], plan["photo"]) != (FRAME, SIDE, PHOTO):
            raise ValueError("the networks must read pictures of one size")
        self.heads, self.depth = plan["heads"], plan["depth"]
        self.gain = float(np.exp(self.w["gain"].astype(np.float64)))
        self.layers = plan.get("reader", 0)


class Picker:
    def __init__(self, own: Weights, photo: Shown, dtype):
        self.own, self.dtype = own, dtype
        self.memory = self.remember(*photo)

    def weight(self, name: str) -> np.ndarray:
        return self.own.w[name].astype(np.float32).astype(self.dtype, copy=False)

    def line(self, x: np.ndarray, name: str) -> np.ndarray:
        y = x @ self.weight(f"{name}.weight").T
        y += self.weight(f"{name}.bias")
        return y

    def norm(self, x: np.ndarray, name: str, eps: float) -> np.ndarray:
        y = x - x.mean(-1, keepdims=True)
        y /= np.sqrt((y * y).mean(-1, keepdims=True) + eps)
        y *= self.weight(f"{name}.weight")
        y += self.weight(f"{name}.bias")
        return y

    def looks(self, cells: np.ndarray) -> np.ndarray:
        x = cells.astype(self.dtype) / 255
        mean = x.mean(-1)
        return np.concatenate([mean, 2 * np.sqrt(np.maximum((x * x).mean(-1) - mean * mean, 0) + 1e-5)], 1).astype(self.dtype)

    def start(self, cells: np.ndarray, places: np.ndarray, extra: np.ndarray) -> np.ndarray:
        x = ((cells.astype(self.dtype) / 255 - MEAN[None, :, None]) / STD[None, :, None]).astype(self.dtype).reshape(len(cells), -1)
        x = np.concatenate([self.weight("cls")[0] + self.weight("pos")[0, :1], self.weight("reg")[0], self.line(x, "patch") + places])
        x[0] += extra
        return x

    def look(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, out: np.ndarray, gate=None) -> None:
        scale = 1 / math.sqrt(q.shape[-1])
        for head in range(len(q)):
            turned = k[head].T
            for start in range(0, q.shape[1], ROWS):
                rows = slice(start, start + ROWS)
                a = q[head, rows] @ turned
                a *= scale
                a -= a.max(-1, keepdims=True)
                np.exp(a, out=a)
                a /= a.sum(-1, keepdims=True)
                seen = a @ v[head]
                if gate is None:
                    out[head, rows] = seen
                else:
                    seen *= gate[head]
                    out[head, rows] += seen

    def block(self, x: np.ndarray, i: int, parts: Sequence[slice], memory=None):
        name, (n, d) = f"blocks.{i}", x.shape
        heads = self.own.heads
        q, k, v = (part.copy() for part in self.line(self.norm(x, f"{name}.norm1", 1e-6), f"{name}.qkv").reshape(n, 3, heads, d // heads).transpose(1, 2, 0, 3))
        a = np.empty_like(q)
        for part in parts:
            self.look(q[:, part], k[:, part], v[:, part], a[:, part])
        if memory is not None:
            self.look(q, *memory, a, self.weight(f"{name}.gate"))
        moved = self.line(a.transpose(1, 0, 2).reshape(n, d), f"{name}.proj")
        moved *= self.weight(f"{name}.g1")
        moved += x
        wide, wide_bias, back, back_bias, last = (self.weight(f"{name}.{one}") for one in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias", "g2"))
        calm = self.norm(moved, f"{name}.norm2", 1e-6)
        for start in range(0, n, WIDE_ROWS):
            rows = slice(start, start + WIDE_ROWS)
            y = calm[rows] @ wide.T
            y += wide_bias
            y = gelu(y) @ back.T
            y += back_bias
            y *= last
            moved[rows] += y
        return moved, (k, v)

    def remember(self, shown: np.ndarray, keep: np.ndarray) -> dict:
        x, memory = self.start(shown, self.weight("pos")[0, 1:][keep], self.weight("photo")[0, 0]), []
        for i in range(self.own.depth):
            x, kept = self.block(x, i, [slice(0, len(x))])
            memory.append(kept)
        x = self.norm(x, "norm", 1e-6)
        tokens = x[1 + REGISTERS:]
        told = self.told(tokens, keep, PHOTO // PATCH) if self.own.layers else []
        return {"kv": memory, "cls": x[0], "tokens": tokens, "look": self.looks(shown), "key": unit(self.line(tokens, "match.key")), "value": self.line(tokens, "match.value"), "read": told}

    def spots(self, keep: np.ndarray, side: int) -> np.ndarray:
        at = np.stack([(keep // side + 0.5) / side, (keep % side + 0.5) / side], 1)[:, :, None]
        turn = at * (np.pi * 2.0 ** np.arange(8) / 2)
        return np.concatenate([np.sin(turn), np.cos(turn)], 2).reshape(len(keep), -1).astype(self.dtype)

    def eight(self, x: np.ndarray, parts: int) -> np.ndarray:
        n, d = x.shape
        return x.reshape(n, parts, 8, d // parts // 8).transpose(1, 2, 0, 3).copy()

    def told(self, tokens: np.ndarray, keep: np.ndarray, side: int) -> list:
        photo = self.line(tokens, "reader.photo") + self.line(self.spots(keep, side), "reader.place")
        return [tuple(self.eight(self.line(self.norm(photo, f"reader.layers.{i}.np", 1e-6), f"reader.layers.{i}.told"), 2)) for i in range(self.own.layers)]

    def seen(self, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        out = np.empty_like(q)
        self.look(q, k, v, out)
        return out.transpose(1, 0, 2).reshape(q.shape[1], -1)

    def read(self, tokens: np.ndarray, keep: np.ndarray, side: int, angle: int, memory: list) -> float:
        x = self.line(tokens, "reader.view") + self.line(self.spots(keep, side), "reader.place") + self.weight("reader.kind")[angle]
        x = np.concatenate([self.weight("reader.read")[0], x])
        for i, (k, v) in enumerate(memory):
            name = f"reader.layers.{i}"
            x = x + self.line(self.seen(*self.eight(self.line(self.norm(x, f"{name}.n1", 1e-6), f"{name}.own"), 3)), f"{name}.p1")
            x = x + self.line(self.seen(self.eight(self.line(self.norm(x, f"{name}.n2", 1e-6), f"{name}.ask"), 1)[0], k, v), f"{name}.p2")
            x = x + self.line(gelu(self.line(self.norm(x, f"{name}.n3", 1e-6), f"{name}.fc1")), f"{name}.fc2")
        return float(self.line(self.norm(x[:2], "reader.norm", 1e-6).reshape(1, -1), "reader.tell")[0, 0])

    def small(self, x: np.ndarray, name: str) -> np.ndarray:
        return self.line(gelu(self.line(self.norm(x, f"{name}.0", 1e-5), f"{name}.1")), f"{name}.{4 if name == 'head' else 3}")

    def part(self, hot: np.ndarray, own, other, own_look, other_look, best, name: str, weigh: str, tokens) -> float:
        a = softmax(hot)
        look = own_look - a @ other_look
        size = np.abs(look)
        q = self.small(np.concatenate([np.abs(own - a @ other), look, size[:, :3].sum(-1, keepdims=True), size[:, 3:].sum(-1, keepdims=True), best[:, None]], 1), name)[:, 0]
        return float((q * softmax(self.line(tokens, weigh)[:, 0])).sum())

    def marked(self, x: np.ndarray, shown: np.ndarray, keep: np.ndarray, angle: int) -> float:
        memory = self.memory
        tokens = x[1 + REGISTERS:]
        pooled = softmax(self.line(tokens, "look")[:, 0]) @ tokens
        score = float(self.small(np.concatenate([x[0], pooled])[None], "head")[0, 0])
        links = unit(self.line(tokens, "match.key")) @ memory["key"].T
        value, look, warm = self.line(tokens, "match.value"), self.looks(shown), float(np.exp(self.weight("match.warm").astype(np.float64)))
        score += self.part(links * warm, value, memory["value"], look, memory["look"], links.max(1), "match.seen", "match.weigh_seen", tokens)
        score += self.part(links.T * warm, memory["value"], value, memory["look"], look, links.max(0), "match.miss", "match.weigh_miss", memory["tokens"])
        both = unit(x[0]) * unit(memory["cls"]) * math.sqrt(len(x[0]))
        score += float(self.small(both[None], "twin")[0, 0])
        return score + self.read(tokens, keep, SIDE // PATCH, angle, memory["read"]) if self.own.layers else score

    def score(self, views: Sequence[Shown]) -> float:
        asked = [(angle, shown, keep) for angle, (shown, keep) in enumerate(views) if len(keep)]
        scores = [-10.0] * (len(views) - len(asked))
        if asked:
            begun = [self.start(shown, self.weight("places")[keep], self.weight("angle")[angle]) for angle, shown, keep in asked]
            x, parts = np.concatenate(begun), spans([len(one) for one in begun])
            for i in range(self.own.depth):
                x, _ = self.block(x, i, parts, self.memory["kv"][i])
            x = self.norm(x, "norm", 1e-6)
            scores += [self.marked(x[part], shown, keep, angle) for part, (angle, shown, keep) in zip(parts, asked)]
        return self.own.gain * sum(scores) / 4


@lru_cache(maxsize=1)
def loaded() -> tuple[Weights, ...]:
    folders = sorted(path.parent for path in (Path(__file__).resolve().parent / "weights").glob("*/picker.json"))
    if not folders:
        raise FileNotFoundError("no comparer weights")
    return tuple(Weights(folder) for folder in folders)


def work(tokens: int, others: int) -> float:
    return 3.7e-5 * tokens * (4608 + others)


def counted(photo: Shown, nets: int, score: Callable[[int, Views, list[Shown]], float], exact: Callable[[str, Views, Views], float] | None = None) -> Rater:
    size = len(photo[1])
    spent, sheets, numbers = [nets * work(size, size)], {}, {}

    def shown(views: Views) -> list[Shown]:
        if tuple(views) not in sheets:
            sheets[tuple(views)] = [view_cells(raw) for raw in views]
        return sheets[tuple(views)]

    def price(views: Views) -> float:
        return max(1.0, sum(work(len(keep), len(keep) + size) for _, keep in shown(views)))

    def number(at: int, views: Views) -> float:
        if (at, *views) not in numbers:
            numbers[at, *views] = score(at, views, shown(views))
            spent[0] += price(views)
        return numbers[at, *views]

    def fits_pair(first: Views, second: Views) -> bool:
        need = sum(price(v) * sum((at, *v) not in numbers for at in range(nets))
                   for v in (first, second))
        return spent[0] + need <= WORK_LIMIT

    return Rater(lambda views: number(0, views), lambda views: sum(number(at, views) for at in range(nets)) / nets, exact,
                 lambda views: (WORK_LIMIT - spent[0]) / price(views), fits_pair)


def rater(raw: bytes) -> Rater:
    nets, photo, pickers, doubles = loaded(), photo_cells(raw), {}, {}

    def score(at: int, _: Views, shown: list[Shown]) -> float:
        if at not in pickers:
            pickers[at] = Picker(nets[at], photo, np.float32)
        return pickers[at].score(shown)

    def exact(kind: str, one: Views, other: Views) -> float:
        asked, pair = nets[:1] if kind == "glance" else nets, (tuple(one), tuple(other))
        for at, own in enumerate(asked):
            fresh = [views for views in pair if (at, views) not in doubles]
            if fresh:
                picker = Picker(own, photo, np.float64)
                doubles.update({(at, views): picker.score([view_cells(shot) for shot in views]) for views in fresh})
        return sum(doubles[at, pair[0]] - doubles[at, pair[1]] for at in range(len(asked))) / len(asked)

    return counted(photo, len(nets), score, exact)
