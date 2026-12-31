from __future__ import annotations

import base64
import io
import json
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SYSTEM = "You measure camera angles from product photos and answer in the JSON format asked for."
QUESTION = (
    "The photo shows one object standing on the ground. Estimate the elevation of the camera: the angle in degrees between the line of sight "
    "and the horizontal ground plane. 0 = the camera is level with the object, top faces look like thin lines; 90 = straight down; negative = "
    "the camera looks up and undersides show.\n"
    "Measure, do not guess by habit: a round horizontal rim, disc or plate looks like an ellipse, and its height divided by its width is the sine "
    "of the angle; the top of a box looks shorter than its real depth by the same factor; when the near and the far edge of a horizontal face "
    "almost coincide, the angle is a few degrees. Name up to three such measurements with the numbers you read off the photo, then give the angle "
    "and the range you are sure of.")
SIDE_SYSTEM = "You find the direction a product photo was taken from and answer in the JSON format asked for."
SIDE_QUESTION = (
    "The first image is a product photo. The second image is a sheet of renders of a 3D model of the same object. The camera walks around the model from tile to tile: "
    "the number in each tile is the camera's angle in degrees, 0 = straight at the front of the model, and every tile is taken from the same height as the photo.\n"
    "Find the angle the photo was taken from. Compare which faces and corners are visible, how wide each visible side looks against the others, which way the front points, "
    "and which parts cover which. Mind left and right: the mirrored view is wrong. When the photo falls between two tiles, interpolate. "
    "Set same_all_round to true when the object looks alike from every side, so that no angle can be told.")
HEIGHT_SYSTEM = "You find the height a product photo was taken from and answer in the JSON format asked for."
HEIGHT_QUESTION = (
    "The first image is a product photo. The second image is a sheet of renders of a 3D model of the same object from the side the photo shows. From tile to tile only the height of the camera changes: "
    "the number in each tile is the camera's elevation in degrees, 0 = level with the object, 90 = straight down, negative = from below.\n"
    "Find the elevation the photo was taken from. Compare how much of the top faces is visible against the side faces, how open round rims and discs look, where the near and the far edge of the base lie, "
    "and what the front parts cover. Judge only the camera height: small errors in the model's shape do not matter. When the photo falls between two tiles, interpolate.")
SIDES = (-75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75)
HEIGHTS = (-5, 0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60)
PAPER, COLUMNS, TILE = "e6e6e2", 4, 330
SIDE = 768
THIN, LOW, TALL = 0.25, 0.5, 0.65
LEANS = {"low": (15, 22, 30, 38), "mid": (8, 15, 22), "tall": (0, 8, 15)}
SHIFT = {"low": 0, "mid": -8, "tall": -8}
DROP, LEAST, MOST = 9, 3, 38
TWO_HEIGHTS = True


def shown(picture: Image.Image) -> dict[str, Any]:
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "input_image", "image_url": url, "detail": "high"}


def content(photo: bytes, question: str = QUESTION, page: Image.Image | None = None) -> list[dict[str, Any]]:
    picture = Image.open(io.BytesIO(photo)).convert("RGB")
    picture.thumbnail((SIDE, SIDE))
    return [{"type": "input_text", "text": question}, shown(picture), *([shown(page)] if page is not None else [])]


def sheet(grid: bytes, marks: tuple[str, ...], trim: float) -> Image.Image:
    tiles = Image.open(io.BytesIO(grid)).convert("RGB")
    size = tiles.width // COLUMNS
    edge = round(size * trim)
    page = Image.new("RGB", (COLUMNS * TILE, -(-len(marks) // COLUMNS) * TILE), f"#{PAPER}")
    draw, font = ImageDraw.Draw(page), ImageFont.load_default(26)
    for number, mark in enumerate(marks):
        column, row = number % COLUMNS, number // COLUMNS
        x, y = column * size, row * size
        tile = tiles.crop((x + edge, y + edge, x + size - edge, y + size - edge)).resize((TILE, TILE), Image.LANCZOS)
        page.paste(tile, (column * TILE, row * TILE))
        draw.text((column * TILE + 10, row * TILE + 8), mark, fill="#c00000", font=font)
        draw.rectangle((column * TILE, row * TILE, (column + 1) * TILE - 1, (row + 1) * TILE - 1), outline="#888888")
    return page


def form() -> dict[str, Any]:
    return {"format": {"type": "json_schema", "name": "camera", "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": ["measurements", "elevation", "least", "most", "top"],
        "properties": {"measurements": {"type": "array", "items": {"type": "string"}}, "elevation": {"type": "number"},
                       "least": {"type": "number"}, "most": {"type": "number"},
                       "top": {"type": "string", "enum": ["hidden", "sliver", "clear", "wide"]}}}}}


def answered(name: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {"format": {"type": "json_schema", "name": name, "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}}}


def side_form() -> dict[str, Any]:
    return answered("direction", {"evidence": {"type": "string"}, "angle": {"type": "number"}, "sure": {"type": "integer"},
                                  "same_all_round": {"type": "boolean"}})


def height_form() -> dict[str, Any]:
    return answered("height", {"evidence": {"type": "string"}, "elevation": {"type": "number"}, "sure": {"type": "integer"}})


def number(answer: str, name: str, limit: float) -> float | None:
    try:
        value = float(json.loads(answer)[name])
    except (ValueError, TypeError, KeyError):
        return None
    return value if -limit <= value <= limit else None


def elevation(answer: str) -> float | None:
    return number(answer, "elevation", 90)


def direction(answer: str) -> float | None:
    angle = number(answer, "angle", 90)
    return angle if angle is None or not json.loads(answer).get("same_all_round") else 0.0


def kind(sheet: bytes) -> str | None:
    pair = np.asarray(Image.open(io.BytesIO(sheet)).convert("RGB"))
    half = pair.shape[1] // 2
    heights, widths = [], []
    for tile in (pair[:, :half], pair[:, half:]):
        ys, xs = np.nonzero((tile < 245).any(-1))
        if ys.size == 0:
            return None
        heights.append(int(ys.max() - ys.min() + 1))
        widths.append(int(xs.max() - xs.min() + 1))
    if min(widths) < THIN * max(widths):
        return None
    ratio = max(heights) / max(widths)
    return "tall" if ratio >= TALL else "low" if ratio < LOW else "mid"


def lean(shape: str, above: float, compared: float | None = None) -> int:
    if shape == "tall" and compared is not None:
        goal = (above + compared) / 2 - DROP
        return round(min(MOST, goal)) if goal >= LEAST else 0
    goal = above + SHIFT[shape]
    return min(LEANS[shape], key=lambda angle: (abs(angle - goal), angle))
