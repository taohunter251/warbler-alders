from __future__ import annotations

import difflib
import hashlib
import io
import json
import math
import random
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Protocol, Unpack, cast

import numpy as np
from PIL import Image
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError
from openai.types.responses import Response, ResponseInputParam
from openai.types.responses.response_create_params import ResponseCreateParamsBase
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError

from . import angle, compact_camera as camera, compact_chooser as chooser, compare, geocost, lean, lenient, likeness, measure_own, patch, photo, pitch_view, prompts, texcost
from .tiltpick import add_mid_tilt
from .codefix import fix_module
from .powfix import fix_unary_pow
from .budget import (CALL_LIMIT, CHARS_PER_TOKEN, CREDIT_LIMIT, HARD_ROOM, LOW_BUDGET, PRICING, RESERVE_OUTPUT, SAFETY, TOKENS_PER_IMAGE,
                     Budget, call_credits, exact_case, worst_case)
from .fallback import fallback_module
from .images import (data_url, object_closeup, object_quarters, object_square, photo_background, png_data_url, side_by_side, to_jpeg, view_sheet,
                     zoomed_views)
from .stretch import stretches_by_edits, stretches_whole_object
from .viewlock import follows_camera, without_hooks

SOL = "gpt-6.2-sol"
SOL61 = "gpt-6.1-sol"
SOL62 = "gpt-6.2-sol"
TERRA = "gpt-6.1-terra"
ASTRA = "gpt-6-astra"
SELECT_EFFORT = "medium"
GATE_EFFORT = "high"
GATE_MAX_OUTPUT = 16384
GENERATE_MAX_OUTPUT = 32768
SELECT_MAX_OUTPUT = 8192
GARBAGE_PENALTY = 2.0
ASTRA_MAX_OUTPUT = 22000
EFFORT_MAX_OUTPUT = {"xhigh": 44000, "max": 64000}
WALL_CAP = 46000
WALL_RESEND_OFFSET = 7000
GRID_WEIGHT = 0.25
PARENT_MARGIN = 0.25
JOIN_ATTEMPTS = 6
RENDER_WAITS = (5, 10, 20, 40, 60, 60)
RENDER_TIMEOUT_RETRIES = 2
RENDER_GATEWAY_WAITS = (5, 10, 15, 20)
RENDER_THROTTLE_RETRIES = 60
RRA_GIVE_UPS = 4
CHAIN_ROOM = 18
CHOICE_ROOM = 2
FAN_ROOM = 8
BASE_RATINGS, UNDO_RATINGS = 3, 9
LEAN_ROOM = 7
OPTIONAL_ROOM = 6
DRAFT_ID = 1
REDRAFT_ID = 50
REWRITE_BASE = 100
REPAIR_OFFSET = 5000
FIXED_VIEW_OFFSET = 10000
FIXED_VIEW_LIMIT = 2
FOLLOWS_CAMERA = "follows camera"
EMPTY_RENDER = json.dumps({"error": "EMPTY_RENDER: the module runs, but nothing of the object is visible from any camera. A size, position or vertex is "
                                    "usually NaN or infinite (a division by zero, the root of a negative number, an undefined field), or the object is "
                                    "scaled to zero. Find that place and fix it."})
SELECT_ID = 9000
LINE_PICK_ID = 9200
FINAL_SELECT_ID = 9800
LUNA = "gpt-6-luna"
FAN_ID, FAN_TRIES = 9710, 4
FAN_OUTPUT = {LUNA: 22000, TERRA: 6000}
TEXT_READ_ID = 9985
TEXT_CHECK_ID = 9984
FACE_ON_ID = 9960
FO_FLAT = 0.21
FO_STAND = 0.5
FO_PHOTO = 0.6
CHECK_ID = 9950
CRITIQUE_ID = 9400
ROUND_REVIEWS = {1: 60, 2: 70, 3: 80}
CLAY_ROOM = 30
ROUND_REVIEW_OFFSET = 100
JUDGE_DRAW = 0.7
CHECK_SEVERITY = 5
GATE_ANGLES = ("slightly left of the front", "slightly right of the front")
PICK_ANGLES = (*GATE_ANGLES, "the front, from slightly below", "the front, from slightly above")
PICK_VIEWS = (0, 1)
PICK_EFFORT = "medium"
LAST_ASK_OUTPUT = 512
LAST_ASK_HELD = 200
LAST_TURNED = (1, 2)
LAST_FINALS = 4
TAIL_MAX_OUTPUT = 20000
TAIL_ASK_MAX_OUTPUT = 2000
TAIL_KEEP_CALLS = 2
VERTEX_LIMIT = 250000
VERTEX_GOAL = 240000
VERTEX_EFFORT = "high"
SPEED_REPAIR_ID = 9770
SPEED_HINTS = 4
SPEED_FALLBACKS = 24
WALK_RENDERS = 4
GATE_LOW_MAX_OUTPUT = 2048
SIZED_EXTRA = {"high": 8000, "xhigh": 20000, "max": 30000}
PATCH_HELD = {"high": 9000, "xhigh": 26000, "max": 26000}
LATE_STEPS = (16, 15, 14, 13, 12, 11, 10, 9, 8)
LATE_XHIGH_FROM = 8
MID_STEPS = (7, 6, 5, 4)
EARLY_STEPS = (3, 2, 1)
ASTRA_STEPS = (6, 4, 1)
LOW_ROUND_COST = {("gpt-6.2-sol", "max"): (14600, 9125)}

ASTRA62 = "gpt-6.2-astra"
ASTRA63 = "gpt-6.3-astra"
ASTRA63_LOSSES = 2
LA63_FULL_MAX = 30000
LA63_THINK = 6500
LA63_GROWTH = 1.15
LA63_PATCH_GROWTH = 0.75
LA63_PATCH_FLOOR = 14000
LA63_EFFORTS = ("low", "medium", "high")
FINAL_THINK = {"xhigh": (16500, 11500), "high": (6500, 5000)}
FINAL_GROWTH = {False: (1.25, 1.1), True: (0.75, 0.35)}
FINAL_FLOOR = 11000
LINES_ROOM = {"high": (22000, 11500), "medium": (11000, 6000)}
LINES_THINK = 5500
LAST_LINES_ROOM = (14000, 9000)
LATE_LINES_LEAST = 11500
NEXT_EDIT_LEAST = 10000
NEXT_EDIT_ROOMS = (LATE_LINES_LEAST, NEXT_EDIT_LEAST, 6000, 0)
STRONG_ROOMS = (LATE_LINES_LEAST, NEXT_EDIT_LEAST, 0)
NEXT_EDIT_GROWN = 4500
FIRST_EDIT_UNSEEN = 5200
FIRST_EDIT_TEXT = 8000
FIRST_EDIT_MOST = 14000
LATE_TEXT = 12000
LATE_THINK = {"high": 4500, "medium": 1000}
LATE_ASK_OUTPUT = 1024
LATE_DROP = 1.5
PASS_OUTPUT = 12000
RESCUE_POINTED = 4
RESCUE_TRIES = 24
LA_CAP = 8000
LA_FULL_CAP = 18000
LA_PLAN_CAP = 18000
P12_EFFORT = "high"
PFG = '\n\nParts first in this rewrite: check every distinct part the target shows (handles, bases, buttons, dials, control panels, legs, bulbs, holes, mounts, straps, lids, wheels, text panels) in the close-ups and the grid. Add every part the module lacks and move or reshape every part it places or shapes wrongly before any other shape, material or color change, and keep the parts that are already correct.'
PFG_STEPS = (2, 3, 4)
P12_STEP = 11
P12_MAX_OUTPUT = 6000
P12_MIN_OUTPUT = 2000
P12_ASK_MAX_OUTPUT = 1500
TC_FLOOR = 20000
TC_FLOOR_PATCH = 10000
P12_ROOM = 5000
P12_CHARS_PER_TOKEN = 2.5
P12_TOKENS_PER_IMAGE = 1500

LEVEL_VIEW = RenderOptions(thetas=(0,), phis=(0,), img_size=384, gap=0, bg_color="ffffff", lighting="neutral")
MID_TILT_VIEW = RenderOptions(thetas=(0, 0, 0, 0, 0), phis=(0, -10, -20, -30, -40), img_size=256, gap=0, bg_color="ffffff",
                              lighting="neutral")
FRONT_JUDGE = RenderOptions(thetas=(30, 330, 0, 0), phis=(0, 0, 15, -30), img_size=1024, gap=0, bg_color="ffffff",
                            lighting="neutral")
LEAN_VIEW = replace(FRONT_JUDGE, img_size=512)
LEAN_SIZE_VIEW = RenderOptions(thetas=(0, 90), phis=(0, 0), img_size=256, cam_radius=80.0, cam_fov_deg=0.93, gap=0, bg_color="ffffff",
                               lighting="neutral")
LEAN_ID = 9962
LEAN_MAX_OUTPUT = 4096
LEAN_LOW_MAX_OUTPUT = 2048
CAMERA_ID = 9963
CAMERA_MAX_OUTPUT = 2500
SIDE_ID = 9964
HEIGHT_ID = 9965
SHEET_MAX_OUTPUT = 3000
SHEET_EDIT_ROOM = 14500
SIDE_TRIM = 70 / 512
SIDE_VIEW = replace(FRONT_JUDGE, thetas=tuple(float(angle % 360) for angle in camera.SIDES), phis=(0.0,) * len(camera.SIDES), img_size=512, bg_color=camera.PAPER)
HEIGHT_VIEW = replace(FRONT_JUDGE, thetas=(0.0,) * len(camera.HEIGHTS), phis=tuple(0.0 - angle for angle in camera.HEIGHTS), img_size=384,
                      cam_radius=5.0, cam_fov_deg=17.0, bg_color=camera.PAPER)
GRID_VIEW = RenderOptions(lighting="neutral")

WRAPPER = """
function __drawCalls404(root) {
  let count = 0;
  root.traverse(function (node) { if (node.isMesh || node.isLine || node.isPoints) count += 1; });
  return count;
}

function __mergeByMaterial404(THREE, root) {
  root.updateMatrixWorld(true);
  const byMaterial = new Map();
  const groups = [];
  root.traverse(function (node) {
    if (!node.isMesh || node.isInstancedMesh || !node.visible || node.children.length || Array.isArray(node.material)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes.position) return;
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const names = Object.keys(geometry.attributes).sort();
    const key = names.map(function (n) { return n + ':' + geometry.attributes[n].itemSize; }).join(',');
    if (!byMaterial.has(node.material)) byMaterial.set(node.material, new Map());
    const byLayout = byMaterial.get(node.material);
    if (!byLayout.has(key)) { const group = { names: names, meshes: [] }; byLayout.set(key, group); groups.push(group); }
    byLayout.get(key).meshes.push(node);
  });
  const vector = new THREE.Vector3();
  const normalMatrix = new THREE.Matrix3();
  const merged = [];
  for (const group of groups) {
    const meshes = group.meshes;
    if (meshes.length < 2) continue;
    let vertexCount = 0;
    let indexCount = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      vertexCount += geometry.attributes.position.count;
      indexCount += geometry.index ? geometry.index.count : geometry.attributes.position.count;
    }
    const arrays = {};
    for (const name of group.names) arrays[name] = new Float32Array(vertexCount * meshes[0].geometry.attributes[name].itemSize);
    const index = vertexCount > 65535 ? new Uint32Array(indexCount) : new Uint16Array(indexCount);
    let vertexOffset = 0;
    let indexOffset = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      const matrix = mesh.matrixWorld;
      normalMatrix.getNormalMatrix(matrix);
      const count = geometry.attributes.position.count;
      for (const name of group.names) {
        const attribute = geometry.attributes[name];
        const size = attribute.itemSize;
        const out = arrays[name];
        for (let i = 0; i < count; i++) {
          const base = (vertexOffset + i) * size;
          if (name === 'position' || name === 'normal') {
            vector.fromBufferAttribute(attribute, i);
            if (name === 'position') vector.applyMatrix4(matrix); else vector.applyNormalMatrix(normalMatrix);
            out[base] = vector.x; out[base + 1] = vector.y; out[base + 2] = vector.z;
          } else {
            out[base] = attribute.getX(i);
            if (size > 1) out[base + 1] = attribute.getY(i);
            if (size > 2) out[base + 2] = attribute.getZ(i);
            if (size > 3) out[base + 3] = attribute.getW(i);
          }
        }
      }
      const flip = matrix.determinant() < 0;
      const triangles = geometry.index ? geometry.index.count : count;
      for (let i = 0; i < triangles; i++) {
        const source = flip ? i - (i % 3) + [0, 2, 1][i % 3] : i;
        index[indexOffset + i] = (geometry.index ? geometry.index.getX(source) : source) + vertexOffset;
      }
      vertexOffset += count;
      indexOffset += triangles;
    }
    const combined = new THREE.BufferGeometry();
    for (const name of group.names) {
      combined.setAttribute(name, new THREE.BufferAttribute(arrays[name], meshes[0].geometry.attributes[name].itemSize));
    }
    combined.setIndex(new THREE.BufferAttribute(index, 1));
    for (const mesh of meshes) mesh.parent.remove(mesh);
    merged.push(new THREE.Mesh(combined, meshes[0].material));
  }
  for (const mesh of merged) root.add(mesh);
}

function __vertices404(root) {
  let count = 0;
  root.traverse(function (node) {
    if ((node.isMesh || node.isLine || node.isPoints) && node.geometry && node.geometry.attributes && node.geometry.attributes.position) {
      count += node.geometry.attributes.position.count;
    }
  });
  return count;
}

function __like404(array, size) {
  return array instanceof Float32Array ? new Float32Array(size)
    : array instanceof Uint16Array ? new Uint16Array(size)
    : array instanceof Uint32Array ? new Uint32Array(size)
    : array instanceof Uint8Array ? new Uint8Array(size)
    : array instanceof Int8Array ? new Int8Array(size)
    : array instanceof Int16Array ? new Int16Array(size)
    : array instanceof Int32Array ? new Int32Array(size)
    : array instanceof Uint8ClampedArray ? new Uint8ClampedArray(size)
    : array instanceof Float64Array ? new Float64Array(size) : null;
}

function __weld404(THREE, root) {
  const bits = new Float32Array(1);
  const word = new Uint32Array(bits.buffer);
  const done = new Set();
  root.traverse(function (node) {
    if (!(node.isMesh || node.isLine || node.isPoints)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes || !geometry.attributes.position || done.has(geometry)) return;
    done.add(geometry);
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const count = geometry.attributes.position.count;
    const parts = [];
    for (const name of Object.keys(geometry.attributes)) {
      const attribute = geometry.attributes[name];
      const shared = attribute.isInterleavedBufferAttribute ? attribute.data : null;
      const array = shared ? shared.array : attribute.array;
      const size = attribute.itemSize;
      if (attribute.count !== count || !__like404(array, 0) || !(size >= 1)) return;
      parts.push({ name: name, attribute: attribute, array: array, size: size,
        stride: shared ? shared.stride : size, offset: shared ? attribute.offset : 0 });
    }
    const old = geometry.index ? geometry.index.array : null;
    const length = old ? geometry.index.count : count;
    if (old) for (let j = 0; j < length; j++) if (!(old[j] < count)) return;
    let capacity = 16;
    while (capacity < count * 2) capacity *= 2;
    const mask = capacity - 1;
    const table = new Int32Array(capacity).fill(-1);
    const keep = new Uint32Array(count);
    const remap = new Uint32Array(count);
    let unique = 0;
    for (let i = 0; i < count; i++) {
      let h = 0x2545f491;
      for (const part of parts) {
        const base = i * part.stride + part.offset;
        for (let k = 0; k < part.size; k++) {
          bits[0] = part.array[base + k] + 0;
          h = Math.imul(h ^ word[0], 0x9e3779b1);
          h ^= h >>> 15;
        }
      }
      h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
      h ^= h >>> 13;
      let slot = h & mask;
      for (;;) {
        const found = table[slot];
        if (found < 0) {
          table[slot] = unique;
          keep[unique] = i;
          remap[i] = unique;
          unique += 1;
          break;
        }
        const first = keep[found];
        let same = true;
        for (const part of parts) {
          const a = first * part.stride + part.offset;
          const b = i * part.stride + part.offset;
          for (let k = 0; k < part.size && same; k++) same = part.array[a + k] === part.array[b + k];
          if (!same) break;
        }
        if (same) { remap[i] = found; break; }
        slot = (slot + 1) & mask;
      }
    }
    if (unique === count) return;
    for (const part of parts) {
      const out = __like404(part.array, unique * part.size);
      for (let j = 0; j < unique; j++) {
        const from = keep[j] * part.stride + part.offset;
        for (let k = 0; k < part.size; k++) out[j * part.size + k] = part.array[from + k];
      }
      geometry.setAttribute(part.name, new THREE.BufferAttribute(out, part.size, part.attribute.normalized));
    }
    const index = unique > 65535 ? new Uint32Array(length) : new Uint16Array(length);
    for (let j = 0; j < length; j++) index[j] = remap[old ? old[j] : j];
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
  });
}

function __textures404(root) {
  const found = new Map();
  root.traverse(function (node) {
    const materials = node.material ? [].concat(node.material) : [];
    for (const material of materials) {
      for (const key of Object.keys(material)) {
        const value = material[key];
        if (value && value.isDataTexture && value.image && value.image.data) {
          if (!found.has(value)) found.set(value, []);
          found.get(value).push([material, key]);
        }
      }
    }
  });
  return found;
}

function __shrinkTextures404(THREE, root, limit) {
  for (let pass = 0; pass < 8; pass++) {
    const found = __textures404(root);
    let total = 0;
    let largest = null;
    for (const texture of found.keys()) {
      total += texture.image.data.byteLength;
      if (!largest || texture.image.data.byteLength > largest.image.data.byteLength) largest = texture;
    }
    if (total <= limit || !largest || largest.image.width < 16 || largest.image.height < 16) return;
    const width = largest.image.width;
    const height = largest.image.height;
    const data = largest.image.data;
    const channels = Math.round(data.length / (width * height));
    const halfWidth = Math.floor(width / 2);
    const halfHeight = Math.floor(height / 2);
    const size = halfWidth * halfHeight * channels;
    const out = data instanceof Float32Array ? new Float32Array(size)
      : data instanceof Uint16Array ? new Uint16Array(size) : new Uint8Array(size);
    for (let y = 0; y < halfHeight; y++) {
      for (let x = 0; x < halfWidth; x++) {
        for (let c = 0; c < channels; c++) {
          const a = ((2 * y) * width + 2 * x) * channels + c;
          const b = a + channels;
          const d = a + width * channels;
          out[(y * halfWidth + x) * channels + c] = (data[a] + data[b] + data[d] + data[d + channels]) / 4;
        }
      }
    }
    const smaller = new THREE.DataTexture(out, halfWidth, halfHeight, largest.format, largest.type);
    smaller.wrapS = largest.wrapS;
    smaller.wrapT = largest.wrapT;
    smaller.magFilter = largest.magFilter;
    smaller.minFilter = largest.minFilter;
    smaller.generateMipmaps = largest.generateMipmaps;
    smaller.colorSpace = largest.colorSpace;
    smaller.flipY = largest.flipY;
    smaller.repeat.copy(largest.repeat);
    smaller.offset.copy(largest.offset);
    smaller.needsUpdate = true;
    for (const [material, key] of found.get(largest)) material[key] = smaller;
  }
}

export default function generate(THREE) {
  const root = new THREE.Group();
  root.add(__asset404(THREE));
  if (__drawCalls404(root) > 200) __mergeByMaterial404(THREE, root);
  if (__vertices404(root) > 250000) __weld404(THREE, root);
  __shrinkTextures404(THREE, root, 4100000);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z);
  if (extent > 0 && Number.isFinite(extent)) {
    const center = box.getCenter(new THREE.Vector3());
    const scale = 0.95 / extent;
    root.scale.setScalar(scale);
    root.position.set(-center.x * scale, -center.y * scale, -center.z * scale);
  }
  return root;
}
"""
_FIT = "  const box = new THREE.Box3().setFromObject(root);\n"
_TILT = """  const __low = new THREE.Box3().setFromObject(root, true).getSize(new THREE.Vector3());
  if (__low.y < 0.5 * Math.max(__low.x, __low.z) && Math.min(__low.x, __low.z) >= 0.25 * Math.max(__low.x, __low.z)) root.rotation.x = 15 * Math.PI / 180;
  if (root.rotation.x > 0 && __low.y < 0.2 * Math.max(__low.x, __low.z)) root.rotation.x = Math.max(root.rotation.x, 30 * Math.PI / 180);
"""


_EXPORT_LINE = "export default function generate(THREE) {\n"
_OUTLINE_FUNCTION = """
function __bake404(THREE, root) {
  root.updateMatrixWorld(true);
  let vertices = 0;
  root.traverse(function (node) {
    if (node.geometry && node.geometry.attributes.position && !node.isInstancedMesh) vertices += node.geometry.attributes.position.count;
  });
  if (vertices > 250000) return;
  const instance = new THREE.Matrix4();
  const offset = new THREE.Matrix4();
  const places = new Map();
  const thinned = new Map();
  const thin = function (material, ratio) {
    if (!material || !(material.thickness > 0) || Math.abs(ratio - 1) < 1e-6) return material;
    const key = material.uuid + ":" + ratio;
    if (!thinned.has(key)) {
      const copy = material.clone();
      copy.thickness = material.thickness * ratio;
      thinned.set(key, copy);
    }
    return thinned.get(key);
  };
  const reversed = function (geometry) {
    const count = geometry.index ? geometry.index.count : geometry.attributes.position.count;
    const order = new Uint32Array(count - (count % 3));
    for (let i = 0; i < order.length; i++) {
      const corner = i - (i % 3) + [0, 2, 1][i % 3];
      order[i] = geometry.index ? geometry.index.getX(corner) : corner;
    }
    geometry.setIndex(new THREE.BufferAttribute(order, 1));
    return geometry;
  };
  root.traverse(function (node) {
    const isShape = node.isMesh || node.isLine || node.isPoints;
    if (!isShape || !node.geometry || !node.geometry.attributes.position) return;
    const place = new THREE.Vector3().setFromMatrixPosition(node.matrixWorld);
    places.set(node, place);
    const ratio = Math.cbrt(Math.abs(node.matrixWorld.determinant()));
    node.material = Array.isArray(node.material) ? node.material.map((m) => thin(m, ratio)) : thin(node.material, ratio);
    offset.makeTranslation(-place.x, -place.y, -place.z);
    if (node.isInstancedMesh) {
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, instance);
        node.setMatrixAt(i, instance.premultiply(node.matrixWorld).premultiply(offset));
      }
      node.instanceMatrix.needsUpdate = true;
      node.boundingBox = null;
      node.boundingSphere = null;
      if (node.matrixWorld.determinant() < 0) node.geometry = reversed(node.geometry.clone());
      return;
    }
    let geometry = node.geometry.clone();
    geometry.applyMatrix4(node.matrixWorld);
    geometry.applyMatrix4(offset);
    if (node.isMesh && node.matrixWorld.determinant() < 0) geometry = reversed(geometry);
    node.geometry = geometry;
  });
  root.traverse(function (node) {
    const place = places.get(node);
    let up = new THREE.Vector3();
    for (let p = node.parent; p && p !== root.parent; p = p.parent) {
      const q = places.get(p);
      if (q) { up = q; break; }
    }
    if (place) node.position.copy(place).sub(up); else node.position.set(0, 0, 0);
    node.quaternion.identity();
    node.scale.set(1, 1, 1);
  });
  root.updateMatrixWorld(true);
}
"""
_BAKE_RESET = "    node.scale.set(1, 1, 1);\n  });\n  root.updateMatrixWorld(true);\n}\n"
_BAKE_RESET_FIXED = "    node.scale.set(1, 1, 1);\n    node.updateMatrix();\n  });\n  root.updateMatrixWorld(true);\n}\n"


def chain_wrapper(fill: float, outline_fit: bool = False) -> str:
    wrapper = WRAPPER.replace(_FIT, _TILT + _FIT, 1).replace("0.95 / extent", f"{fill} / extent", 1)
    if outline_fit:
        bake = _OUTLINE_FUNCTION.replace(_BAKE_RESET, _BAKE_RESET_FIXED, 1)
        wrapper = wrapper.replace(_FIT, "  __bake404(THREE, root);\n" + _FIT, 1).replace(_EXPORT_LINE, bake + "\n" + _EXPORT_LINE, 1)
    return wrapper


_EXPORT = re.compile(r"export\s+default\s+function\s*(?:[A-Za-z_$][\w$]*\s*)?\(")
_CLAY = """
function __clay404(THREE, root) {
  const clay = new THREE.MeshStandardMaterial({ color: 0x787878, roughness: 0.4, metalness: 0 });
  root.traverse(function (node) {
    if (node.isMesh) node.material = clay;
  });
  return root;
}

export default function generate(THREE) {
  return __clay404(THREE, __shaded404(THREE));
}
"""


def clay_source(source: str) -> str:
    return _EXPORT.sub("function __shaded404(", source, count=1) + _CLAY

_WS_ARG = r"([^,()]+(?:\([^()]*\))?[^,()]*)"


def _nonuniform_scales(raw: str) -> int:
    n = 0
    for m in re.finditer(r"\.scale(?:\.set)?\(\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*\)", raw or ""):
        n += len({x.strip() for x in m.group(1, 2, 3)}) > 1
    n += len(re.findall(r"\.scale\.[xyz]\s*\*?=", raw or ""))
    return n


LETTERING_NOTES = (
    "The library's lettering: inside an `F.paint` callback, `F.text(set, text, x, y, dot, hex, {spacing, bold})` writes "
    "legible letters with a built-in 5x8 font (A-Z, a-z, 0-9, common signs; `dot` = pixels per font dot; returns the width); "
    "`F.textWidth(text, dot)` measures. `F.label(text or [lines], {size, bg, color, dot, align})` -> a DataTexture with the text "
    "centered (size 256, 512 by itself for long text), for `F.mat(0xffffff, {map})`. Never write your own font for these letters. "
    "The font has Latin letters, digits and common signs only: draw text in any other script (Cyrillic, Greek, Chinese, "
    "Japanese, Korean, Arabic and others) with your own per-pixel strokes in that part's `F.paint` callback, shaped as the "
    "photo shows it. Texture memory stays within 4 MB: the textures that carry this text come first, then fewer textured "
    "kinds (0.5 MB each at the default size 256), `size: 128` for small parts.\n")


FACTORY_JS = (__import__("pathlib").Path(__file__).with_name("factory.js").read_text(encoding="utf-8").strip() + "\n\n")
FACTORY_LINES = FACTORY_JS.count("\n")
_LINE_REF = __import__("re").compile(r"\bline (\d+)(?![\d.])|\((\d+)(?=:\d+\))")


def library_lines_removed(errors: str) -> str:
    def back(m):
        n = int(m.group(1) or m.group(2))
        if n <= FACTORY_LINES:
            return m.group(0)
        return f"line {n - FACTORY_LINES}" if m.group(1) else f"({n - FACTORY_LINES}"
    return _LINE_REF.sub(back, errors)


class ModelCalls(Protocol):
    def create(self, *, request_id: int = 0, **params: Unpack[ResponseCreateParamsBase]) -> Response: ...


class Renderer(Protocol):
    def render(self, source: str, options: RenderOptions) -> bytes: ...


def grid_of(tiles: list[bytes], options: RenderOptions) -> bytes:
    count = len(tiles)
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    size, gap = options.img_size, options.gap
    sheet = Image.new("RGBA", (cols * size + (cols - 1) * gap, rows * size + (rows - 1) * gap), (0, 0, 0, 255))
    for index, tile in enumerate(tiles):
        image = Image.open(io.BytesIO(tile)).convert("RGBA")
        sheet.paste(image, ((index % cols) * (size + gap), (index // cols) * (size + gap)))
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    return buffer.getvalue()


class PatientRenderer:
    def __init__(self, renderer: Renderer) -> None:
        self._renderer = renderer
        self.gateway_codes: tuple[int, ...] = (500, 502, 504)
        self.cap = 0
        self.room = 0
        self.rendered: set[str] = set()
        self.refused = 0
        self.exceeded = 0
        self.give_ups = 0
        self.latest: tuple[str, bytes] = ("", b"")

    def render(self, source: str, options: RenderOptions, room: int = 0) -> bytes:
        return self._counted(source, options, room)

    def over(self, room: int) -> bool:
        return self.cap > 0 and len(self.rendered) >= self.cap - room

    @contextmanager
    def reserving(self, room: int) -> Iterator[None]:
        saved = self.room
        self.room = max(saved, room)
        try:
            yield
        finally:
            self.room = saved

    def _counted(self, source: str, options: RenderOptions, room: int) -> bytes:
        key = hashlib.sha256(json.dumps([options.query(), source], sort_keys=True).encode()).hexdigest()
        kept, image = self.latest
        if key == kept:
            return image
        if key not in self.rendered and self.over(max(room, self.room)):
            self.refused += 1
            raise _render_capped()
        image = self._tiled(source, options)
        self.rendered.add(key)
        if options is FRONT_JUDGE:
            self.latest = key, image
        return image

    def _tiled(self, source: str, options: RenderOptions) -> bytes:
        try:
            return self._patient(source, options)
        except RenderRejected as rejection:
            if len(options.thetas) < 2 or "RENDER_TIMEOUT:" not in rejection.detail_json:
                raise
        tiles = [self._patient(source, replace(options, thetas=(theta,), phis=(phi,)))
                 for theta, phi in zip(options.thetas, options.phis, strict=True)]
        return grid_of(tiles, options)

    def _give_up(self, error: Exception) -> RenderRejected:
        if self.give_ups >= RRA_GIVE_UPS:
            raise RendersGivenUp(f"Renderer request failed: {error}") from error
        self.give_ups += 1
        return _render_timeout()

    def _patient(self, source: str, options: RenderOptions) -> bytes:
        waits = iter(RENDER_WAITS)
        timeouts = 0
        throttled = 0
        gateway = 0
        busy = 2
        while True:
            try:
                return self._renderer.render(source, options)
            except RenderRejected as rejection:
                timeouts += 1
                self.exceeded += "TIMEOUT_EXCEEDED" in rejection.detail_json
                if "TIMEOUT_EXCEEDED" not in rejection.detail_json or timeouts > RENDER_TIMEOUT_RETRIES:
                    raise
            except RenderUnavailable as error:
                response = getattr(error.__cause__, "response", None)
                if getattr(response, "status_code", None) in self.gateway_codes:
                    gateway += 1
                    if gateway > len(RENDER_GATEWAY_WAITS):
                        raise self._give_up(error) from error
                    time.sleep(RENDER_GATEWAY_WAITS[gateway - 1])
                    continue
                if getattr(response, "status_code", None) == 503:
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if getattr(response, "status_code", None) == 429:
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                wait = next(waits, None)
                if wait is None:
                    if getattr(response, "status_code", None) is None:
                        raise self._give_up(error) from error
                    raise
                time.sleep(wait)
            except (ExchangePending, WitnessError):
                raise
            except Exception as error:
                status = getattr(getattr(error, "response", None), "status_code", None)
                if status == 429:
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if status not in self.gateway_codes:
                    raise
                gateway += 1
                if gateway > len(RENDER_GATEWAY_WAITS):
                    raise self._give_up(error) from error
                time.sleep(RENDER_GATEWAY_WAITS[gateway - 1])


def _empty(sheet: bytes) -> bool:
    low, high = Image.open(io.BytesIO(sheet)).convert("L").getextrema()
    return high - low < 3


def _render_capped() -> RenderRejected:
    return RenderRejected(json.dumps({"error": "RENDER_CAP: the per-image preview render allowance is spent."}))


class RendersGivenUp(RenderUnavailable):
    pass


def _render_timeout() -> RenderRejected:
    detail = "RENDER_TIMEOUT: the renderer could not finish this module in time. Make it lighter: "
    return RenderRejected(json.dumps({"error": detail + "fewer meshes, fewer vertices, lower segment counts."}))


OVERLOAD_WAITS = (5, 10, 15, 20)
LOSABLE_WAITS = (5,)
OVERLOADED = ("Unusable provider response", "Recorded witness capture failed", "currently overloaded", "server_is_overloaded",
              "HTTP 429",
              "Error code: 500", "Error code: 502", "Error code: 503", "Error code: 504", "Bad Gateway", "Gateway Timeout",
              "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "HTTP 5")
CREDENTIAL_SIGNS = ("credential", "subscription")
WALL = "Recorded witness capture failed"
RECORDED_FAILURES = (WALL, "Unusable provider response")
SPARE_EFFORT = "xhigh"
SPARE_OFFSET = 50
GATE_SPARE_OFFSET = 500
OTHER_SPARE_OFFSET = 20000
WALL_RETRIES = 1


class CallFailed(Exception):
    pass


class LostCall(Exception):
    pass


def recorded(error: APIError) -> bool:
    return isinstance(error, APIStatusError) or any(sign in str(error) for sign in RECORDED_FAILURES)


@dataclass
class Candidate:
    name: str
    source: str
    front: bytes
    sides: bytes
    raw: str = ""
    views: list[bytes] = field(default_factory=list)
    parent: Candidate | None = None
    fixes: list[str] = field(default_factory=list)
    notes: str = ""
    shots: list[bytes] = field(default_factory=list)
    paints: list[bytes] = field(default_factory=list)
    clay: bytes = b""
    unfinished: bool = False
    previous_notes: str | None = None


@dataclass
class Judgement:
    score: float
    fixes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Draft:
    start: str
    model: str
    effort: str


@dataclass(frozen=True)
class Step:
    rewrites: tuple[tuple[str, str], ...] = ()
    focus: tuple[str, ...] = ()
    fallback: tuple[str, str] | None = None
    patch: bool = False
    info: tuple[str, ...] = ()
    nudge: str = ""
    gate_views: int = 2
    anew: bool = False
    numbered: bool = False
    rescue: bool = True
    only_first: bool = False
    least: float | None = None
    close: bool = False


@dataclass(frozen=True)
class StagePlan:
    drafts: tuple[Draft, ...]
    steps: tuple[Step, ...]
    draft_keep: int = 0
    fill: float = 0.99
    keep_dark: bool = False
    merge_call: tuple[str, str] = (SOL, "high")
    merge_others: int = 2
    merge_rounds: int = 1
    render_cap: int = 0
    tail: tuple[Step, ...] = ()
    draft_review: bool = False
    draft_review_call: tuple[str, str, int] = (SOL, "medium", SELECT_MAX_OUTPUT)
    review_steps: tuple[int, ...] = ()
    astra63: bool = True
    strict_gate_from: int = 0
    draft_nudge: str = ""
    standby: StagePlan | None = None
    finals: tuple[Step, ...] = ()
    clay_review: bool = False
    late_drops: bool = False
    lines: int = 1
    line_steps: int = 0
    line_paths: tuple[tuple[Step, ...], ...] = ()
    line_numbers: tuple[int, ...] = ()
    own_edits: bool = False
    gate_by: tuple[str, str] = (SOL, GATE_EFFORT)
    late_gate_by: tuple[str, str] = (SOL, GATE_EFFORT)
    whole: StagePlan | None = None
    last_pick: bool = False
    last_edits: tuple[Step, ...] = ()
    terra_picks: bool = False
    fan: tuple[Step, ...] = ()
    fan_held: int = 0
    strong_edits: bool = False


@dataclass
class Call:
    request_id: int
    model: str
    instructions: str
    content: list[dict[str, Any]]
    effort: str
    max_output_tokens: int
    text: dict[str, Any] | None = None
    estimate: float = 0.0
    reserve_output: int = 0
    hard: bool = False
    asks: tuple[float, ...] = ()
    spare: Call | None = None
    losable: bool = False
    patient: bool = False
    p12: bool = False
    alone: bool = False
    numbered: bool = False
    rescue: bool = True


def spare_id(request_id: int) -> int:
    if 9000 <= request_id < 9200:
        return request_id + GATE_SPARE_OFFSET
    if request_id % 100 == 0:
        return request_id + SPARE_OFFSET
    return request_id + OTHER_SPARE_OFFSET


def spare_of(call: Call) -> Call:
    if call.model == ASTRA63:
        return replace(call, request_id=spare_id(call.request_id), model=ASTRA62, estimate=0.0, spare=None, losable=True,
                       patient=waits_long(call))
    effort = SPARE_EFFORT if call.effort == "max" else call.effort
    cap = EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT) if call.model == ASTRA else call.max_output_tokens
    if call.effort == "max":
        cap = min(cap, EFFORT_MAX_OUTPUT[SPARE_EFFORT])
    return replace(call, request_id=spare_id(call.request_id), model=SOL61, effort=effort, max_output_tokens=cap,
                   estimate=0.0, spare=None, losable=True, patient=waits_long(call))


def waits_long(call: Call) -> bool:
    return call.text is not None and call.effort != "max"


def spared(call: Call) -> Call:
    if call.alone:
        call.losable = True
    elif call.spare is None and (call.model != SOL61 or call.effort == "max"):
        call.spare = spare_of(call)
        call.losable = True
        call.patient = waits_long(call)
    return call


def astra63_cap(raw: str, request_id: int, patch_edit: bool) -> int:
    if not patch_edit and request_id % REPAIR_OFFSET // REWRITE_BASE == 1:
        return LA63_FULL_MAX
    tokens = len(raw) / MODULE_CHARS_PER_TOKEN
    if patch_edit:
        return min(LA63_FULL_MAX, max(LA63_PATCH_FLOOR, int(tokens * LA63_PATCH_GROWTH) + LA63_THINK))
    return min(LA63_FULL_MAX, max(LA_FULL_CAP, int(tokens * LA63_GROWTH) + LA63_THINK))


def final_room(patch_edit: bool, effort: str, tokens: float) -> tuple[int, int]:
    most, least = (min(LA63_FULL_MAX, max(FINAL_FLOOR, int(tokens * growth) + think))
                   for growth, think in zip(FINAL_GROWTH[patch_edit], FINAL_THINK[effort], strict=True))
    return most, least


def lines_room(model: str, effort: str, tokens: float) -> tuple[int, int]:
    if model == SOL:
        return LAST_LINES_ROOM
    most, least = LINES_ROOM[effort]
    return most, min(least, int(tokens) + LINES_THINK)


OC_SLOPE, OC_MARGIN, OC_FLOOR = 1.2, 6000, 12000


def told_room(call: Call, most: int = LATE_TEXT) -> Call:
    if call.model == SOL:
        return call
    *before, last = call.content
    room = min(most, (call.max_output_tokens - LATE_THINK[call.effort]) // 500 * 500)
    call.content = [*before, {**last, "text": last["text"].replace(f"under {LATE_TEXT:,} tokens", f"under {room:,} tokens")}]
    return call


def sized_output(model: str, effort: str, patch_edit: bool, parent_tokens: float, cap: int) -> int:
    standard = RESERVE_OUTPUT.get((model, cap), cap)
    if model != SOL or effort not in SIZED_EXTRA:
        return standard
    return min(standard, PATCH_HELD[effort] if patch_edit else int(parent_tokens) + SIZED_EXTRA[effort])


def extract_source(text: str) -> str | None:
    text = text.strip()
    blocks = [b for b in re.findall(r"```(?:javascript|js|mjs)?[^\n]*\n([\s\S]*?)```", text) if _EXPORT.search(b)]
    if blocks:
        text = blocks[-1].strip()
    return text if _EXPORT.search(text) else None


_EXP_OPERAND = r"(?:\d+(?:\.\d+)?|[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[[^\[\]\n]*\])*(?:\([^()\n]*\))?|\([^()\n]*\))"
_UNARY_POW = re.compile(r"-\s*(" + _EXP_OPERAND + r")\s*\*\*\s*(-?\s*" + _EXP_OPERAND + r")")
_PREFIX_WORDS = ("return", "typeof", "case", "yield", "void", "in", "of", "else", "do")


def exponent_safe(source: str) -> str:
    out, last = [], 0
    for m in _UNARY_POW.finditer(source):
        before = source[:m.start()].rstrip()
        prev = before[-1:] if before else ""
        word = re.search(r"[A-Za-z_$][\w$]*$", before)
        if prev and (prev.isalnum() or prev in "_$)]}\"'`") and not (word and word.group(0) in _PREFIX_WORDS):
            continue
        out += [source[last:m.start()], f"-({m.group(1)} ** {m.group(2)})"]
        last = m.end()
    return "".join(out) + source[last:] if out else source

def pow_safe(source: str) -> str:
    source = exponent_safe(source)
    try:
        return fix_unary_pow(source)
    except Exception:
        return source


def normalize(source: str, wrapper: str = WRAPPER) -> str:
    source = pow_safe(source)
    match = _EXPORT.search(source)
    if match is None:
        return source
    inner = source[: match.start()] + "function __asset404(" + source[match.end():]
    return inner + "\n" + wrapper


class Pipeline:
    def __init__(self, image: bytes, seed: int, calls: ModelCalls, renderer: Renderer) -> None:
        self.image = image
        self.seed = seed
        self.first_edit: tuple[Candidate, Candidate] | None = None
        self.history: list[tuple[int, str, bool]] = []
        self.changes: list[tuple[int, str, bool]] = []
        self.finished: list[Candidate] = []
        self.calls = calls
        self.renderer = PatientRenderer(renderer)
        self.budget = Budget()
        self.target = {"type": "input_image", "image_url": png_data_url(image), "detail": "high"}
        self.digest = hashlib.sha256(image).hexdigest()
        self.best_so_far: str | None = None
        self.wrapper = WRAPPER
        self.closeup: list[dict[str, Any]] = []
        self.quarters: list[dict[str, Any]] | None = None
        self.instructions = prompts.GENERATE_CHAIN
        self.fo_pending = False
        self.slant_routed = False
        try:
            if photo.slanted_long_object(image):
                self.instructions = prompts.GENERATE_CHAIN_SLANT
                self.slant_routed = True
        except Exception:
            pass
        self.instructions = self.instructions + prompts.FAC_DOC
        self.astra_cap = ASTRA_MAX_OUTPUT
        self.patch_ratios: list[float] = []
        self.end_others: list[Candidate] = []
        self.end_reserve = 0.0
        self.oc_prev: dict[str, int] = {}
        self.gate_notes = ""
        self.fixed_views = 0
        self.cut = False
        self.p12_done = False
        self.clay_on = False
        self.plan = StagePlan(drafts=(), steps=())
        self.pick_hold: tuple[float, ...] = ()
        self.salt = 0
        self.background = photo_background(image)
        self.organic = False
        self.square = object_square(image)
        self.wall_retries = WALL_RETRIES
        self.wall_lock = threading.Lock()
        self.lost_models: set[str] = set()
        self.astra63_losses = 0
        self.capped: set[int] = set()
        self.unseen_input = 0
        self.above_asked = False
        self.above: float | None = None
        self.compared_asked = False
        self.compared: float | None = None
        self.edit_need: tuple[float, ...] = ()
        self.lean_seen: int | None = None
        self.lean_asked: int | None = None
        self.rater: compare.Rater | None = None
        self.other_line: tuple[Candidate, str] | None = None

    def wrap(self, raw: str, wrapper: str | None = None) -> str:
        return ("" if self.organic else FACTORY_JS) + normalize(raw, self.wrapper if wrapper is None else wrapper)

    def merge_call(self, request_id: int, parent: Candidate, child: Candidate) -> Call:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        return self.module_call(request_id, SOL, "high", [
            {"type": "input_text", "text": "CURRENT version: close-ups from the judge's four front cameras (30 degrees left, 30 degrees right, from slightly below, from above), then its grid:"},
            *[image(v) for v in parent.views], image(parent.sides),
            {"type": "input_text", "text": "NEW version (its latest rewrite): the same views:"},
            *[image(v) for v in child.views], image(child.sides),
            {"type": "input_text", "text": prompts.MERGE_ROUND.format(current=parent.raw, new=child.raw)}])

    def checked(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        if not winner.raw or not winner.views:
            return winner
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in winner.views]
        call = Call(CHECK_ID, SOL, prompts.CHECK_SYSTEM, [self.target, *views, {"type": "input_text", "text": prompts.CHECK_USER}],
                    SELECT_EFFORT, SELECT_MAX_OUTPUT, text=prompts.check_schema())
        reply = self.run_stage(pool, [call])[0]
        try:
            found = json.loads(reply.output_text) if reply is not None else {}
            faults, severity = [str(f) for f in found.get("faults", [])][:6], int(found.get("severity", 0))
        except (ValueError, TypeError, AttributeError):
            return winner
        if not faults or severity < CHECK_SEVERITY:
            return winner
        note = prompts.CHECK_NOTE.format(faults="\n".join(f"- {fault}" for fault in faults))
        child = self.modules(pool, [self.rewrite_call(CHECK_ID + 10, SOL, "high", winner, "", note)], ["checked"], parents=[winner])[0]
        if child is None:
            return winner
        return self.select(pool, [child, winner], {winner.name}, 1, CHECK_ID + 20)[0]

    def merged_pick(self, pool: ThreadPoolExecutor, drafts: list[Candidate], picked: Candidate, offset: int = 0) -> Candidate:
        if len(drafts) < 2:
            return picked
        labels = [chr(65 + i) for i in range(len(drafts))]
        by = dict(zip(labels, drafts, strict=True))
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
        for label, draft in by.items():
            content += [{"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"}, image(draft.front),
                        {"type": "input_text", "text": f"CANDIDATE {label} GRID:"}, image(draft.sides)]
        content.append({"type": "input_text", "text": prompts.CRITIQUE_USER})
        reply = self.run_stage(pool, [Call(CRITIQUE_ID + offset, SOL, prompts.CRITIQUE_SYSTEM, content, "high", 16384,
                                           text=prompts.critique_schema(labels))])[0]
        try:
            critique = json.loads(reply.output_text) if reply is not None else None
            notes = {entry["label"]: entry for entry in critique["candidates"] if entry.get("label") in by}
            base = critique["base"] if critique.get("base") in by else labels[drafts.index(picked)]
        except (ValueError, TypeError, KeyError, AttributeError):
            return picked
        others = sorted((label for label in labels if label != base),
                        key=lambda label: -len(notes.get(label, {}).get("strengths", [])))[:self.plan.merge_others]
        notes.update(self.draft_notes_each(pool, by, [base, *others], offset))

        def block(label: str, role: str) -> str:
            note = notes.get(label, {})
            return (f"{role} MODULE (candidate {label})\nStrengths: " + "; ".join(note.get("strengths", [])) + "\nWeaknesses: "
                    + "; ".join(note.get("weaknesses", [])) + f"\n```javascript\n{by[label].raw}\n```")

        text = prompts.MERGE_PICK + "\n\n" + block(base, "BASE") + "".join("\n\n" + block(label, "OTHER") for label in others)
        model, effort = self.plan.merge_call
        cap = LA_CAP if model == ASTRA62 and effort == "high" else self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
        views: list[dict[str, Any]] = []
        for label, role in ((base, "BASE"), *((label, "OTHER") for label in others)):
            views += [{"type": "input_text", "text": f"{role} MODULE (candidate {label}) FRONT VIEWS:"}, image(by[label].front),
                      {"type": "input_text", "text": f"{role} MODULE (candidate {label}) GRID:"}, image(by[label].sides)]
        call = Call(CRITIQUE_ID + 10 + offset, model, self.instructions,
                    [{"type": "input_text", "text": text}, self.target, *self.closeup, *views], effort, cap)
        merged = self.modules(pool, [call], ["dm" if not offset else f"dm{offset // 20 + 1}"])[0]
        return merged if merged is not None else picked

    def fit_rest(self, base: list[Step], index: int, module: Candidate) -> list[Step]:
        if LOW_BUDGET:
            return self.fit_rest_low(base, index, module)
        rest = list(base[index:])
        chars = len(module.raw) * (1 + (MODULE_GROWTH - 1) * len(rest) / 9)
        size = chars / MODULE_CHARS_PER_TOKEN
        ratio = min(1.0, max(PATCH_FLOOR, sum(self.patch_ratios) / len(self.patch_ratios))) if self.patch_ratios else PATCH_PRIOR
        usable = CREDIT_LIMIT * (1 - SAFETY) - self.end_reserve
        text = int(len(self.instructions) + chars + len(prompts.REWRITE_PATCH) + 400)
        judge = worst_case(SOL, 4000, 9, SELECT_MAX_OUTPUT)

        def rewrite_cost(step: Step) -> float:
            model, effort = step.rewrites[0]
            reasoning, other = ROUND_COST.get((model, effort), ROUND_COST[(SOL, "xhigh")])
            weights = PRICING["models"][model]
            return (weights["input_credits_per_token"] * (other + size)
                    + weights["output_credits_per_token"] * (reasoning + size * (ratio if step.patch else 1.0)))


        def fits() -> bool:
            spent = self.budget.credits
            for step in rest:
                if not step.rewrites:
                    continue
                model, effort = step.rewrites[0]
                cap = (LA_CAP if step.patch else LA_PLAN_CAP) if model == ASTRA62 and effort == "high" else self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
                if spent + worst_case(model, text, 7, cap) > usable:
                    return False
                spent += rewrite_cost(step)
                if spent + 2 * judge > usable:
                    return False
                spent += 2 * SELECT_CALL_CREDITS
            return True

        xhigh = [i for i in range(len(rest) - 1, -1, -1) if rest[i].rewrites and rest[i].rewrites[0] == (SOL, "xhigh")]
        astra = [i for i in range(len(rest) - 1, -1, -1) if rest[i].rewrites and rest[i].rewrites[0][0] == ASTRA]
        lowered = len(xhigh) // 2
        moves = ([("high", i) for i in xhigh[:lowered]]
                 + [("xhigh", i) for i in astra] + [("high", i) for i in xhigh[lowered:]])
        for kind, i in moves:
            if fits():
                break
            rest[i] = replace(rest[i], rewrites=((SOL, kind),))
        return rest

    def fit_rest_low(self, base: Sequence[Step], index: int, module: Candidate) -> Sequence[Step]:
        rest = list(base[index:])
        chars = len(module.raw) * (1 + (MODULE_GROWTH - 1) * len(rest) / 9)
        size = chars / MODULE_CHARS_PER_TOKEN
        ratio = min(1.0, max(PATCH_FLOOR, sum(self.patch_ratios) / len(self.patch_ratios))) if self.patch_ratios else PATCH_PRIOR
        usable = CREDIT_LIMIT * (1 - SAFETY) - self.end_reserve
        ceiling = CREDIT_LIMIT * (1 - HARD_ROOM)
        text = int(len(self.instructions) + chars + len(prompts.REWRITE_PATCH) + 400)
        costs = {**ROUND_COST, **LOW_ROUND_COST}
        asks_by_views = {views: self.gate_reserve(views) for views in {step.gate_views for step in rest}}

        def rewrite_cost(step: Step) -> float:
            model, effort = step.rewrites[0]
            reasoning, other = costs.get((model, effort), costs[(SOL, "xhigh")])
            weights = PRICING["models"][model]
            return (weights["input_credits_per_token"] * (other + size)
                    + weights["output_credits_per_token"] * (reasoning + size * (ratio if step.patch else 1.0)))

        def fits() -> bool:
            spent = self.budget.credits
            for step in rest:
                if not step.rewrites:
                    continue
                model, effort = step.rewrites[0]
                cap = self.round_cap(step)
                asks = sum(asks_by_views[step.gate_views])
                held = exact_case(model, text, 7, sized_output(model, effort, step.patch, size, cap))
                if spent + held + asks > usable or spent + exact_case(model, text, 7, cap) > ceiling:
                    return False
                spent += rewrite_cost(step)
                if spent + asks > usable:
                    return False
                spent += step.gate_views * SELECT_CALL_CREDITS
            return True

        at = lambda steps: [k - index for k in steps if index <= k < index + len(rest)]
        late = self.plan.late_drops and index >= LATE_XHIGH_FROM
        if late:
            moves = ([("drop", i) for i in at(LATE_STEPS) if i and i + index != P12_STEP]
                     + [("high", i) for i in at((P12_STEP,))] + [("drop", i) for i in at((P12_STEP,)) if i])
        else:
            moves = ([("high", i) for i in at(LATE_STEPS)] + [("xhigh", i) for i in at(ASTRA_STEPS) if rest[i].rewrites[:1]
                      and rest[i].rewrites[0][0] == ASTRA] + [("drop", i) for i in at(LATE_STEPS) if i]
                     + [("xhigh", i) for i in at(MID_STEPS)] + [("high", i) for i in at(MID_STEPS)]
                     + [("drop", i) for i in at(MID_STEPS) if i]
                     + [("xhigh", i) for i in at(EARLY_STEPS)] + [("high", i) for i in at(EARLY_STEPS)])
        for kind, i in moves:
            if fits():
                break
            if not rest[i].rewrites:
                continue
            now = rest[i].rewrites[0]
            if kind == "drop":
                rest[i] = replace(rest[i], rewrites=())
            elif kind == "xhigh" and (now[0] == ASTRA or now == (SOL, "max")):
                rest[i] = replace(rest[i], rewrites=((SOL, "xhigh"),), fallback=(SOL, "high"))
            elif kind == "high" and now in ((SOL, "xhigh"), (SOL, "max")) or kind == "high" and now[0] == ASTRA:
                rest[i] = replace(rest[i], rewrites=((SOL, "high"),), fallback=None)
        if late and index != P12_STEP and rest[0].rewrites and not fits():
            rest[0] = replace(rest[0], rewrites=())
        if late and index < P12_STEP and rest[0].rewrites and not self.patch_room(rest[0], module, text, size):
            rest[0] = replace(rest[0], rewrites=())
        return rest

    def round_cap(self, step: Step) -> int:
        model, effort = step.rewrites[0]
        cap = (LA_CAP if step.patch else LA_PLAN_CAP) if model == ASTRA62 and effort == "high" else self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
        return self.oc_cap("patch" if step.patch else "whole", cap) if model == SOL and effort != "max" else cap

    def patch_room(self, step: Step, module: Candidate, text: int, size: float) -> bool:
        model, effort = step.rewrites[0]
        now = (exact_case(model, text, 7, sized_output(model, effort, step.patch, size, self.round_cap(step)))
               + step.gate_views * SELECT_CALL_CREDITS)
        astra = self.rewrite_call(REWRITE_BASE * (P12_STEP + 1), ASTRA62, P12_EFFORT, module, "", "", True)
        astra.max_output_tokens = P12_MAX_OUTPUT
        asks = [self.ask_call(0, b"", b"", angle, P12_ASK_MAX_OUTPUT) for angle in GATE_ANGLES]
        patch = self.p12_estimate(astra) + sum(map(self.p12_estimate, asks))
        return self.budget.credits + now + patch <= CREDIT_LIMIT - P12_ROOM

    def draft_review_notes(self, pool: ThreadPoolExecutor, draft: Candidate, offset: int = 0, optional: bool = False) -> str:
        found = self.draft_notes_each(pool, {draft.name: draft}, [draft.name], offset, prompts.DRAFT_REVIEW_USER,
                                      self.plan.draft_review_call, optional).get(draft.name) or {}
        lines = [f"- {text.strip()[:300]}" for text in found.get("weaknesses", []) if text.strip()]
        return prompts.DRAFT_REVIEW.format(notes="\n".join(lines)) if lines else ""

    def draft_notes_each(self, pool: ThreadPoolExecutor, by: dict[str, Candidate], chosen: list[str], offset: int,
                         user: str = prompts.DRAFT_NOTES_USER,
                         how: tuple[str, str, int] = (SOL, "medium", SELECT_MAX_OUTPUT), optional: bool = False) -> dict[str, dict]:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        calls = [Call(CRITIQUE_ID + offset + 1 + k, how[0], prompts.DRAFT_NOTES_SYSTEM,
                      [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup,
                       {"type": "input_text", "text": "CANDIDATE FRONT VIEWS:"}, image(by[label].front),
                       *self.clay_part(by[label]),
                       {"type": "input_text", "text": "CANDIDATE GRID:"}, image(by[label].sides),
                       {"type": "input_text", "text": user}],
                      how[1], how[2], text=prompts.DRAFT_NOTES_SCHEMA, losable=optional, patient=optional)
                 for k, label in enumerate(chosen)]
        found = {}
        for label, reply in zip(chosen, self.run_stage(pool, calls), strict=True):
            try:
                answer = json.loads(reply.output_text) if reply is not None else None
                found[label] = {"label": label, "strengths": [str(x) for x in answer["strengths"]][:6],
                                "weaknesses": [str(x) for x in answer["weaknesses"]][:6]}
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
        return found

    def ask_call(self, request_id: int, first: bytes, second: bytes, angle: str, max_output: int = GATE_MAX_OUTPUT) -> Call:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        return Call(request_id, SOL, prompts.JUDGE_SYSTEM, [
            {"type": "input_text", "text": "Reference image (target object):"}, self.target,
            {"type": "input_text", "text": "3D model 1:"}, image(first),
            {"type": "input_text", "text": "3D model 2:"}, image(second),
            {"type": "input_text", "text": prompts.JUDGE_USER.format(angle_desc=angle)}], GATE_EFFORT, max_output,
            text=prompts.judge_schema())

    def pick_call(self, request_id: int, first: bytes, second: bytes, view: int, model: str = TERRA) -> Call:
        call = self.ask_call(request_id, first, second, PICK_ANGLES[view], GATE_LOW_MAX_OUTPUT)
        return replace(call, model=TERRA, effort=PICK_EFFORT) if model == TERRA else call

    def last_ask(self, request_id: int, first: bytes, second: bytes, view: int) -> Call:
        return replace(self.pick_call(request_id, first, second, view), max_output_tokens=LAST_ASK_OUTPUT, hard=True)

    def last_hold(self, questions: int) -> tuple[float, ...]:
        return (self.worst(self.last_ask(0, b"", b"", 0), LAST_ASK_HELD),) * questions

    def choice_hold(self, finished: int) -> tuple[float, ...]:
        rivals = min(finished, LAST_FINALS) - 1
        if not self.plan.last_pick or rivals < 1:
            return ()
        return self.last_hold(len(PICK_ANGLES) * (rivals + 2))

    @staticmethod
    def lean_hold() -> float:
        chars = len(lean.SYSTEM) + len(lean.USER + "\nPhoto:") + len(lean.LOW_ANGLES) * len("Sheet A:")
        return exact_case(SOL, chars, 1 + len(lean.LOW_ANGLES), LEAN_LOW_MAX_OUTPUT)

    def gate_call(self, request_id: int, first: bytes, second: bytes, angle: str, max_output: int) -> Call:
        model, effort = self.plan.gate_by
        return replace(self.ask_call(request_id, first, second, angle, max_output), model=model, effort=effort)

    def closer(self, first: Candidate, second: Candidate) -> compare.Verdict | None:
        return None if compare.COMPARER is None else compare.COMPARER(self.image, first.shots, second.shots)

    def gate_reserve(self, views: int = 2, output: int = GATE_LOW_MAX_OUTPUT) -> tuple[float, ...]:
        if compare.COMPARER is not None:
            return ()
        return tuple(self.worst(self.gate_call(0, b"", b"", angle, output)) for angle in GATE_ANGLES[:views])

    def camera_call(self) -> Call:
        return Call(CAMERA_ID, SOL, camera.SYSTEM, camera.content(self.image), "high", CAMERA_MAX_OUTPUT, text=camera.form(), hard=True)

    def photo_above(self, pool: ThreadPoolExecutor) -> float | None:
        if not self.above_asked:
            self.above_asked = True
            reply = self.run_stage(pool, [self.camera_call()])[0]
            self.above = camera.elevation(reply.output_text) if reply is not None else None
        return self.above

    def sheet_call(self, request_id: int, system: str, question: str, page: Image.Image, form: dict[str, Any]) -> Call:
        return Call(request_id, SOL, system, camera.content(self.image, question, page), "high", SHEET_MAX_OUTPUT, text=form, hard=True)

    def compared_above(self, pool: ThreadPoolExecutor, level: str, above: float) -> float | None:
        if not self.compared_asked:
            self.compared_asked = True
            try:
                self.compared = self.measured_above(pool, level, above)
            except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
                raise
            except Exception:
                self.compared = None
        return self.compared

    def measured_above(self, pool: ThreadPoolExecutor, level: str, above: float) -> float | None:
        around = self.renderer.render(level, replace(SIDE_VIEW, phis=(0.0 - above,) * len(camera.SIDES)))
        ask = self.sheet_call(SIDE_ID, camera.SIDE_SYSTEM, camera.SIDE_QUESTION,
                              camera.sheet(around, tuple(f"{angle:+d}" if angle else "0" for angle in camera.SIDES), SIDE_TRIM), camera.side_form())
        if not self.budget.allows_hard([2 * self.worst(ask), *self.edit_need], keep_calls=1):
            return None
        reply = self.run_stage(pool, [ask])[0]
        side = camera.direction(reply.output_text) if reply is not None else None
        if side is None:
            return None
        upward = self.renderer.render(level, replace(HEIGHT_VIEW, thetas=(side % 360,) * len(camera.HEIGHTS)))
        ask = self.sheet_call(HEIGHT_ID, camera.HEIGHT_SYSTEM, camera.HEIGHT_QUESTION,
                              camera.sheet(upward, tuple(map(str, camera.HEIGHTS)), 0.0), camera.height_form())
        reply = self.run_stage(pool, [ask])[0]
        return camera.elevation(reply.output_text) if reply is not None else None

    def tilt_as_photo(self, pool: ThreadPoolExecutor, level: str) -> int | None:
        if self.lean_seen is not None:
            return self.lean_seen
        shape = camera.kind(self.renderer.render(level, LEAN_SIZE_VIEW))
        above = self.photo_above(pool) if shape is not None else None
        if above is None:
            return None
        return camera.lean(shape, above, self.compared_above(pool, level, above) if shape == "tall" and camera.TWO_HEIGHTS else None)

    def after_late_edit(self, views: int) -> tuple[float, ...]:
        camera_ask = () if self.above_asked else (self.worst(self.camera_call()),)
        return (*self.gate_reserve(views, LATE_ASK_OUTPUT), *camera_ask, call_credits(ASTRA63, self.unseen_input, 0))

    def late_edit_fits(self, step: Step, parent: Candidate) -> bool:
        if not self.plan.finals or ASTRA63 in self.lost_models:
            return True
        late = self.plan.finals[0]
        ahead, edit = (self.rewrite_call(0, *one.rewrites[0], parent, "", self.gate_notes + one.nudge, one.patch, numbered=one.numbered)
                       for one in (step, late))
        picks = self.last_hold(2 * len(PICK_ANGLES)) if self.pick_hold else ()
        room, fan = (NEXT_EDIT_LEAST, self.fan_reserve(parent)) if self.plan.strong_edits else (NEXT_EDIT_ROOMS[2], ())
        return self.budget.allows_hard([self.worst(ahead, PASS_OUTPUT), *self.gate_reserve(step.gate_views, LATE_ASK_OUTPUT), *picks,
                                        self.worst(edit, LATE_LINES_LEAST), *self.next_edits(parent, 0, room), *fan,
                                        *self.after_late_edit(late.gate_views)])

    def next_edits(self, parent: Candidate, number: int, output: int) -> tuple[float, ...]:
        held = []
        for step in self.plan.finals[number + 1:]:
            if output and not step.only_first:
                call = self.rewrite_call(0, *step.rewrites[0], parent, "", self.gate_notes + step.nudge, step.patch, numbered=step.numbered)
                held += [self.worst(call, output) + call_credits(call.model, NEXT_EDIT_GROWN, 0), *self.gate_reserve(step.gate_views, LATE_ASK_OUTPUT)]
        return tuple(held)

    def fan_reserve(self, parent: Candidate) -> tuple[float, ...]:
        steps = self.plan.fan[:self.plan.fan_held]
        return tuple(self.worst(self.rewrite_call(0, *step.rewrites[0], parent, "", step.nudge, step.patch, numbered=step.numbered), FAN_OUTPUT[step.rewrites[0][0]])
                     for step in steps)

    def outranks(self, parent: Candidate, child: Candidate, least: float) -> bool:
        if compare.WORTH is None or min(len(parent.shots), len(child.shots)) < len(PICK_ANGLES):
            return True
        with compare.AT_ONCE:
            return (least < 0 and self.ratings_left(child.shots) < UNDO_RATINGS) or self.rated_above("rate", child.shots, parent.shots, least)

    def judge_pick(self, pool: ThreadPoolExecutor, parent: Candidate, child: Candidate, request_id: int, index: int = 0,
                   views: int = 2, max_output: int = GATE_MAX_OUTPUT, strong: bool = False, least: float | None = None) -> bool:
        if len(parent.shots) < 2 or len(child.shots) < 2:
            return strong
        if self.fo_pending and self.stands(child.source):
            self.fo_pending = False
            self.gate_notes = ""
            return True
        own = self.closer(parent, child)
        verdict = own or self.asked_gate(pool, parent, child, request_id, index, views, max_output)
        if strong:
            kept = (verdict is None or verdict.gap > -LATE_DROP) and (least is None or self.outranks(parent, child, least))
            self.gate_notes = gate_notes(verdict.notes, kept) if least is not None and verdict is not None else ""
            return kept
        if verdict is None:
            self.gate_notes = ""
            self.cut = True
            return False
        gaps = verdict.gaps
        least = compare.KEEP_FROM if own else 0.0 if 0 < self.plan.strict_gate_from <= index else -JUDGE_DRAW
        kept = bool(gaps) and verdict.gap >= least
        if child.unfinished:
            kept = len(gaps) >= views and min(gaps) >= 0 and sum(gaps) > 0
        # Do not change either line before route selection.
        if (not own and index == 2 and request_id in (SELECT_ID + 30, SELECT_ID + 32)
                and self.plan.lines == 2):
            child.previous_notes = (gate_notes(verdict.notes, False)
                                    if kept and views == len(gaps) == 2 and verdict.gap < 0 else None)
        self.gate_notes = gate_notes(verdict.notes, kept)
        return kept

    def asked_gate(self, pool: ThreadPoolExecutor, parent: Candidate, child: Candidate, request_id: int, index: int,
                   views: int, max_output: int) -> compare.Verdict | None:
        if LOW_BUDGET:
            max_output = min(max_output, GATE_LOW_MAX_OUTPUT)
        p12 = LOW_BUDGET and self.p12_done
        if p12:
            max_output = min(max_output, P12_ASK_MAX_OUTPUT)
        asks = ((parent.shots[0], child.shots[0], GATE_ANGLES[0], True),
                (child.shots[1], parent.shots[1], GATE_ANGLES[1], False))[:views]
        calls = [self.gate_call(request_id + offset, first, second, angle, max_output)
                 for offset, (first, second, angle, _) in enumerate(asks)]
        if p12:
            for call in calls:
                call.reserve_output, call.p12 = call.max_output_tokens, True
            if not self.p12_fits([self.p12_cost(call) for call in calls]):
                return None
        late = bool(self.plan.finals) and index >= len(self.plan.steps)
        for call in calls:
            call.hard = late
        if late and not self.budget.allows_hard([self.worst(call, call.max_output_tokens) for call in calls]):
            for call in calls:
                call.max_output_tokens = LATE_ASK_OUTPUT
        if LOW_BUDGET and not p12 and not ((late or self.budget.allows([self.worst(call) for call in calls]))
                                           and self.budget.allows_hard([self.worst(call, call.max_output_tokens) for call in calls])):
            return None
        gaps = []
        notes = []
        for (_, _, angle, parent_first), reply in zip(asks, self.run_stage(pool, calls), strict=True):
            try:
                answer = json.loads(reply.output_text) if reply is not None else None
                one, two = float(answer["penalty_1"]), float(answer["penalty_2"])
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            gaps.append(one - two if parent_first else two - one)
            notes.append((f"from {angle}", parent_first, str(answer.get("issues", ""))))
        return compare.Verdict(tuple(gaps), tuple(notes))

    @staticmethod
    def expected_input(call: Call) -> int:
        text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
        return int(text_chars / CHARS_PER_TOKEN) + TOKENS_PER_IMAGE * sum(1 for c in call.content if c["type"] == "input_image")

    def worst(self, call: Call, output: int = 0) -> float:
        text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
        images = sum(1 for c in call.content if c["type"] == "input_image")
        if output or call.reserve_output:
            return exact_case(call.model, text_chars, images, output or min(call.reserve_output, call.max_output_tokens))
        return worst_case(call.model, text_chars, images, call.max_output_tokens)

    def fits(self, call: Call, held: tuple[float, ...] = (), asks: tuple[float, ...] = ()) -> bool:
        return self.budget.allows([*held, self.worst(call)], keep_calls=len(asks), keep_credits=sum(asks))

    def fits_hard(self, call: Call, full: tuple[float, ...] = ()) -> bool:
        return not LOW_BUDGET or self.budget.allows_hard([*full, self.worst(call, call.max_output_tokens)])

    def under_limit(self, calls: Sequence[Call]) -> tuple[bool, ...]:
        if not LOW_BUDGET:
            return (True,) * len(calls)
        full = []
        sendable = []
        for call in calls:
            cost = self.worst(call, call.max_output_tokens)
            sendable.append(self.budget.allows_hard([*full, cost]))
            if sendable[-1]:
                full.append(cost)
        return tuple(sendable)

    def run_stage(self, pool: ThreadPoolExecutor, calls: list[Call]) -> list[Response | None]:
        for call in calls:
            if call.model == SOL62 and SOL62 in self.lost_models:
                call.model = SOL61
            if call.model == ASTRA63 and ASTRA63 in self.lost_models:
                call.model = ASTRA62
            spared(call)
        admitted: list[Call | None] = []
        for call, sendable in zip(calls, self.under_limit(calls), strict=True):
            call.estimate = self.worst(call)
            if getattr(call, "p12", False):
                call.estimate = self.p12_cost(call)
                admitted.append(call if self.p12_reserve(call.estimate) else None)
                continue
            reserve = self.budget.reserve_hard if call.hard else self.budget.reserve
            admitted.append(call if sendable and reserve(call.estimate) else None)
        futures = [pool.submit(self._dispatch, call) if call is not None else None for call in admitted]
        replies: list[Response | None] = []
        spares: list[tuple[int, Call]] = []
        for index, future in enumerate(futures):
            try:
                replies.append(future.result() if future is not None else None)
            except LostCall:
                replies.append(None)
                spare = calls[index].spare
                if spare is not None:
                    spares.append((index, spare))
        if spares:
            chain = [spare for _, spare in spares]
            chain = [one if sendable or one.model != ASTRA62 else spare_of(one)
                     for one, sendable in zip(chain, self.under_limit(chain), strict=True)]
            for (index, _), reply in zip(spares, self.run_stage(pool, chain), strict=True):
                replies[index] = reply
        return replies

    def oc_cap(self, kind: str, cap: int) -> int:
        prev = self.oc_prev.get(kind)
        return cap if not prev else min(cap, max(OC_FLOOR, int(OC_SLOPE * prev + OC_MARGIN)))

    def _dispatch(self, call: Call) -> Response | None:
        usage = None
        lost = False
        params: dict[str, Any] = {
            "model": call.model,
            "store": False,
            "service_tier": "default",
            "reasoning": {"effort": call.effort},
            "max_output_tokens": min(call.max_output_tokens, WALL_CAP),
            "instructions": call.instructions,
            "input": cast(ResponseInputParam, [{"role": "user", "content": call.content}]),
        }
        if call.text is not None:
            params["text"] = call.text
        try:
            result = self._create(call, params)
            usage = result.usage
            if usage is None:
                raise CallFailed(f"call {call.request_id}: reply without usage")
            if hasattr(call, "oc_kind"):
                self.unseen_input = max(self.unseen_input, int(getattr(usage, "input_tokens", 0) or 0) - self.expected_input(call))
            if result.status == "incomplete" and getattr(result.incomplete_details, "reason", None) == "max_output_tokens":
                self.capped.add(call.request_id)
                if hasattr(call, "oc_kind"):
                    self.oc_prev.pop(call.oc_kind, None)
            elif hasattr(call, "oc_kind") and call.model == SOL and call.effort != "max":
                self.oc_prev[call.oc_kind] = int(getattr(usage, "output_tokens", 0) or 0)
            if call.numbered and call.request_id in self.capped and patch.finished_lines(result.output_text):
                return result
            return result if result.status == "completed" else None
        except LostCall:
            lost = True
            if call.patient:
                self.lost_models.add(call.model)
            if call.model == ASTRA63:
                with self.wall_lock:
                    self.astra63_losses += 1
                    if self.astra63_losses >= ASTRA63_LOSSES:
                        self.lost_models.add(ASTRA63)
            raise
        except APIConnectionError as error:
            raise
        except APIError as error:
            raise CallFailed(f"call {call.request_id}: {error}") from error
        except ValueError as error:
            if not any(sign in str(error).lower() for sign in CREDENTIAL_SIGNS):
                raise
            raise CallFailed(f"call {call.request_id}: {error}") from error
        finally:
            if lost:
                self.budget.release(call.estimate)
            else:
                self.budget.settle(call.estimate, call.model, usage,
                                   self.worst(call, call.max_output_tokens) if call.reserve_output else None)

    def _create(self, call: Call, params: dict[str, Any]) -> Response:
        waits = iter(LOSABLE_WAITS if call.losable and not call.patient else OVERLOAD_WAITS)
        joins = 0
        while True:
            try:
                return self.calls.create(request_id=call.request_id + self.salt, **params)
            except APITimeoutError:
                joins += 1
                if joins == JOIN_ATTEMPTS:
                    raise
            except APIError as error:
                if call.spare is not None and not call.patient and WALL in str(error):
                    if self.take_wall_retry():
                        continue
                    raise LostCall(f"call {call.request_id}: {error}") from error
                wait = next(waits, None)
                if wait is None or not any(sign in str(error) for sign in OVERLOADED):
                    if call.losable and recorded(error):
                        raise LostCall(f"call {call.request_id}: {error}") from error
                    raise
                time.sleep(wait)

    def take_wall_retry(self) -> bool:
        with self.wall_lock:
            if self.wall_retries <= 0:
                return False
            self.wall_retries -= 1
            return True

    def module_call(self, request_id: int, model: str, effort: str, extra: list[dict[str, Any]],
                    start: str = "plain") -> Call:
        target = prompts.TARGET_INVENTORY if start == "inventory" else prompts.TARGET_PROPORTIONS if start == "proportions" else prompts.TARGET
        content = [{"type": "input_text", "text": target}, self.target, *self.closeup, *extra]
        cap = LA_CAP if model == ASTRA62 and effort == "high" else self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
        if model == ASTRA62 and self.plan.astra63 and ASTRA63 not in self.lost_models:
            model = ASTRA63
            if effort == "high" and request_id < REDRAFT_ID:
                cap = LA63_FULL_MAX
        return Call(request_id, model, self.instructions, content, effort, cap)

    def pfm_fail(self) -> bool:
        if not hasattr(self, "_pfm_fail"):
            try:
                self._pfm_fail = measure_own.photo_mask(self.image) is None
            except Exception:
                self._pfm_fail = False
        return self._pfm_fail

    def mtg_focus(self, focus: str) -> str:
        if focus != "materials":
            return focus
        if not hasattr(self, "_mtg_fail"):
            try:
                self._mtg_fail = measure_own.photo_mask(self.image) is None
            except Exception:
                self._mtg_fail = False
        return "materials_m" if self._mtg_fail else focus

    def near_photo(self) -> list[dict[str, Any]]:
        if self.quarters is None:
            shown = [{"type": "input_image", "image_url": data_url(part), "detail": "high"} for part in object_quarters(self.image)]
            self.quarters = [{"type": "input_text", "text": prompts.QUARTERS_NOTE}, *shown] if shown else []
        return self.quarters

    def rewrite_call(self, request_id: int, model: str, effort: str, parent: Candidate, focus: str = "", extra: str = "",
                     patch_edit: bool = False, anew: bool = False, numbered: bool = False, close: bool = False) -> Call:
        painted = len(parent.paints) == len(parent.views) and bool(parent.paints)
        shown = parent.paints if painted else parent.views
        try:
            shown = [side_by_side(self.square, view) for view in shown]
            paired = True
        except Exception:
            paired = False
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in shown]
        note = (" These four close-ups are drawn on the photo's own background colour so that tones and pale parts compare "
                "directly with the photo; the judge's first stage shows the same views on white.") if painted else ""
        near = self.near_photo() if close else []
        extra += prompts.QUARTERS_FOCUS if near else ""
        call = self.module_call(request_id, model, effort, [
            *near,
            {"type": "input_text", "text": ("Your first attempt" if anew else "Current module") + ", in order: 30 degrees left, 30 degrees right, from slightly below, from above; then the second-stage grid." + note
             + (" In each of the four close-ups the target photo, cropped to the object, is on the left and the module from that camera is on "
                "the right at the same size, so compare them part by part." if paired else "")},
            *views,
            *([] if patch_edit else self.clay_part(parent)),
            {"type": "input_image", "image_url": data_url(parent.sides), "detail": "high"},
            {"type": "input_text", "text": prompts.SECOND_ATTEMPT.format(focus=extra) if anew
             else prompts.rewrite_template("lines" if numbered else "patch" if patch_edit else "full", self.plan.keep_dark).format(
                source=patch.numbered(parent.raw) if numbered else parent.raw, focus=prompts.REWRITE_FOCUS[self.mtg_focus(focus)] + extra)},
        ])
        if model == ASTRA62 and effort == "high" and not patch_edit:
            call.max_output_tokens = LA_FULL_CAP
        if patch_edit:
            call.instructions = (prompts.lines_instructions if numbered else prompts.patch_instructions)(self.instructions)
            call.numbered = numbered
        if call.model == ASTRA63 and effort in LA63_EFFORTS:
            call.max_output_tokens = astra63_cap(parent.raw, request_id, patch_edit)
        call.oc_kind = "patch" if patch_edit else "whole"
        if LOW_BUDGET and model == SOL and effort != "max":
            call.max_output_tokens = self.oc_cap(call.oc_kind, call.max_output_tokens)
        if LOW_BUDGET:
            call.reserve_output = sized_output(model, effort, patch_edit, len(parent.raw) / MODULE_CHARS_PER_TOKEN,
                                               call.max_output_tokens)
        return call

    def vertex_call(self, request_id: int, raw: str, count: int) -> Call:
        call = self.module_call(request_id, SOL, VERTEX_EFFORT, [
            {"type": "input_text", "text": prompts.vertex_repair(count, VERTEX_LIMIT, VERTEX_GOAL, raw)}])
        call.instructions = prompts.patch_instructions(self.instructions)
        return call

    def fixed_view_call(self, request_id: int, raw: str) -> Call:
        call = self.module_call(request_id, SOL, VERTEX_EFFORT, [
            {"type": "input_text", "text": prompts.FIXED_VIEW_REPAIR.format(source=raw)}])
        call.instructions = prompts.patch_instructions(self.instructions)
        return call

    def repair_call(self, call: Call, raw: str, errors: str) -> Call:
        if errors == FOLLOWS_CAMERA:
            return self.fixed_view_call(call.request_id + FIXED_VIEW_OFFSET, raw)
        if vertex_count(errors):
            return self.vertex_call(call.request_id + REPAIR_OFFSET, raw, vertex_count(errors))
        return self.module_call(call.request_id + REPAIR_OFFSET, SOL, call.effort, [
            {"type": "input_text", "text": prompts.REPAIR.format(errors=errors if self.organic else library_lines_removed(errors), source=raw)}])

    def render_module(self, name: str, source: str, raw: str = "") -> Candidate | tuple[str, str]:
        try:
            front = self.renderer.render(source, FRONT_JUDGE)
            if _empty(front):
                return source, EMPTY_RENDER
            views = zoomed_views(front)
            grid = to_jpeg(self.renderer.render(source, GRID_VIEW))
        except RenderRejected as rejection:
            return source, rejection.detail_json
        candidate = Candidate(name, source, view_sheet(views), grid, raw, views)
        if self.background and not self.renderer.over(CHAIN_ROOM + 6):
            try:
                painted = self.renderer.render(source, replace(FRONT_JUDGE, bg_color=self.background))
                candidate.paints = zoomed_views(front, paint=painted)
            except Exception:
                candidate.paints = []
        candidate.shots = judge_shots(front)
        return candidate

    def clay_part(self, candidate: Candidate) -> list[dict[str, Any]]:
        if not self.clay_on:
            return []
        if not candidate.clay and not self.renderer.over(CHAIN_ROOM + CLAY_ROOM):
            try:
                candidate.clay = view_sheet(zoomed_views(self.renderer.render(clay_source(candidate.source), FRONT_JUDGE)))
            except RenderRejected:
                candidate.clay = b""
        if not candidate.clay:
            return []
        return [{"type": "input_text", "text": prompts.CLAY_VIEWS},
                {"type": "input_image", "image_url": data_url(candidate.clay), "detail": "high"}]

    def without_broken_edits(self, name: str, base: str, reply: str, errors: str) -> Candidate | None:
        total = patch.finished_lines(reply)
        if total < 2 or "RENDER_TIMEOUT:" in errors or "RENDER_CAP" in errors:
            return None
        tries = 0

        def edited(keep: Sequence[int]) -> str:
            return fix_module(patch.apply_lines(base, reply, extract_source, set(keep)).code or "")

        def attempt(keep: list[int]) -> tuple[str, str]:
            nonlocal tries
            tries += 1
            raw = edited(keep)
            if not _EXPORT.search(raw):
                return "", "none"
            try:
                self.renderer.render(self.wrap(raw), FRONT_JUDGE)
                return raw, ""
            except RenderRejected as rejection:
                return raw, rejection.detail_json

        keep, raw, found = list(range(total)), "", errors
        for _ in range(RESCUE_POINTED):
            bad = patch.suspects(base, reply, keep, self.wrap(edited(keep)), found)
            if not bad or len(bad) >= len(keep):
                break
            keep = [i for i in keep if i not in bad]
            raw, found = attempt(keep)
            if not found:
                break
        if found:
            keep = []

            def grow(chunk: list[int]) -> None:
                nonlocal keep
                if tries >= RESCUE_TRIES or self.renderer.over(CHAIN_ROOM):
                    return
                if not attempt(keep + chunk)[1]:
                    keep = keep + chunk
                elif len(chunk) > 1:
                    half = len(chunk) // 2
                    grow(chunk[:half])
                    grow(chunk[half:])

            grow(list(range(total // 2)))
            grow(list(range(total // 2, total)))
            if not keep:
                return None
            raw = edited(keep)
        wide = patch.same_part(base, reply, set(range(total)) - set(keep))
        whole = [i for i in range(total) if i not in wide]
        if not whole:
            return None
        if len(whole) < len(keep):
            raw = edited(whole)
        outcome = self.render_module(name, self.wrap(raw), raw)
        if not isinstance(outcome, Candidate):
            return None
        outcome.notes = reply.split("```")[0].strip()[:2000]
        return outcome

    def rescued(self, name: str, base: str, reply: str, errors: str) -> Candidate | None:
        try:
            return self.without_broken_edits(name, base, reply, errors)
        except (ExchangePending, WitnessError, RenderUnavailable):
            raise
        except Exception:
            return None

    def modules(self, pool: ThreadPoolExecutor, calls: list[Call], names: list[str],
                bases: dict[int, str] | None = None, hold: list[float] | None = None,
                parents: list[Candidate] | None = None) -> list[Candidate | None]:
        results: list[Candidate | None] = [None] * len(calls)
        rejected: list[tuple[int, str, str]] = []
        waiting = []
        broken: dict[int, str] = {}
        for index, reply in enumerate(self.run_stage(pool, calls)):
            if reply is not None and bases is not None and index in bases:
                applied = (patch.apply_lines if calls[index].numbered else patch.apply)(bases[index], reply.output_text, extract_source)
                raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
                if raw is not None:
                    self.patch_ratios.append(1.0 if applied.full else _visible_tokens(reply) / max(1.0, len(bases[index]) / MODULE_CHARS_PER_TOKEN))
            else:
                raw = extract_source(reply.output_text) if reply is not None else None
            if raw is None:
                continue
            raw = fix_module(raw)
            outcome = self.render_module(names[index], self.wrap(raw), raw)
            if isinstance(outcome, Candidate):
                outcome.notes = reply.output_text.split("```")[0].strip()[:2000]
                outcome.unfinished = calls[index].request_id in self.capped
                results[index] = outcome
                if self.fixed_views < FIXED_VIEW_LIMIT and newly_follows(raw, parents[index] if parents else None):
                    self.fixed_views += 1
                    rejected.append((index, raw, FOLLOWS_CAMERA))
                else:
                    waiting += calls[index].asks
            else:
                rejected.append((index, raw, outcome[1]))
                if calls[index].numbered and calls[index].rescue:
                    broken[index] = reply.output_text
        for item in [one for one in rejected if one[0] in broken]:
            index, _, errors = item
            saved = None if self.renderer.over(CHAIN_ROOM) else self.rescued(names[index], bases[index], broken[index], errors)
            if saved is not None:
                saved.unfinished = calls[index].request_id in self.capped
                results[index] = saved
                waiting += calls[index].asks
                rejected.remove(item)
        if self.renderer.over(CHAIN_ROOM):
            rejected = []
        repairs = [self.repair_call(calls[index], raw, errors) for index, raw, errors in rejected]
        if LOW_BUDGET:
            held = [*waiting]
            sent = []
            for item, repair in zip(rejected, repairs, strict=True):
                repair.reserve_output = sized_output(repair.model, repair.effort, patched_repair(item[2]),
                                                     len(item[1]) / MODULE_CHARS_PER_TOKEN, repair.max_output_tokens)
                need = calls[item[0]].asks
                if self.fits(repair, tuple(held), need) and self.fits_hard(repair):
                    held += [self.worst(repair), *need]
                    sent.append((item, repair))
            rejected, repairs = [item for item, _ in sent], [repair for _, repair in sent]
        if hold is not None:
            admitted: list[tuple[tuple[int, str, str], Call]] = []
            for item, call in zip(rejected, repairs, strict=True):
                if self.budget.allows([*(estimate(c) for _, c in admitted), estimate(call), *hold], keep_calls=TAIL_KEEP_CALLS,
                                      keep_credits=self.end_reserve):
                    admitted.append((item, call))
            rejected, repairs = [item for item, _ in admitted], [call for _, call in admitted]
        for (index, rejected_raw, errors), reply in zip(rejected, self.run_stage(pool, repairs), strict=True):
            if reply is not None and patched_repair(errors):
                applied = patch.apply(rejected_raw, reply.output_text, extract_source)
                raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
            else:
                raw = extract_source(reply.output_text) if reply is not None else None
            if raw is not None:
                raw = fix_module(raw)
                if errors == FOLLOWS_CAMERA and follows_camera(raw):
                    continue
                outcome = self.render_module(names[index], self.wrap(raw), raw)
                if isinstance(outcome, Candidate):
                    if errors == FOLLOWS_CAMERA:
                        outcome.notes = results[index].notes
                    results[index] = outcome
        return results

    @staticmethod
    def parse_judgement(labels: dict[str, Candidate], replies: list[Response | None]) -> dict[str, Judgement]:
        scores: dict[str, list[float]] = {}
        fixes: dict[str, list[str]] = {}
        for reply in replies:
            if reply is None:
                continue
            try:
                entries = json.loads(reply.output_text)["candidates"]
            except (ValueError, KeyError, TypeError):
                continue
            seen = set()
            for entry in entries:
                label = entry.get("label")
                if label not in labels or label in seen:
                    continue
                seen.add(label)
                penalties = [entry[k] for k in ("front_left", "front_right", "front_below", "front_above")]
                score = sum(min(10, max(0, int(p))) for p in penalties) / 4
                if int(entry["garbage_sides"]) >= 3:
                    score += GARBAGE_PENALTY
                if "grid" in entry:
                    score += GRID_WEIGHT * min(10, max(0, int(entry["grid"])))
                scores.setdefault(label, []).append(score)
                fixes.setdefault(label, []).extend(str(f) for f in entry.get("fixes", [])[:6])
        return {
            labels[label].name: Judgement(sum(values) / len(values), list(dict.fromkeys(fixes[label]))[:8])
            for label, values in scores.items()
        }

    def scores(self, pool: ThreadPoolExecutor, candidates: list[Candidate], request_id: int,
               instructions: str = prompts.SELECT_CLOSE) -> dict[str, Judgement]:
        ordered = candidates.copy()
        random.Random(f"{self.seed}:{self.digest}:{request_id}").shuffle(ordered)
        labels = {chr(65 + i): candidate for i, candidate in enumerate(ordered)}
        maps = [labels, labels]
        sequences = [list(labels), list(reversed(labels))]
        calls = []
        for offset, (labels, order) in enumerate(zip(maps, sequences, strict=True)):
            content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
            for label in order:
                content += [
                    {"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"},
                    {"type": "input_image", "image_url": data_url(labels[label].front), "detail": "high"},
                    {"type": "input_text", "text": f"CANDIDATE {label} GRID:"},
                    {"type": "input_image", "image_url": data_url(labels[label].sides), "detail": "high"},
                ]
            calls.append(Call(request_id + offset, SOL, instructions, content, SELECT_EFFORT, SELECT_MAX_OUTPUT,
                              text=prompts.select_close_schema(list(labels))))
        replies = self.run_stage(pool, calls)
        judgements = self.parse_judgement(maps[0], replies)
        for candidate in candidates:
            if candidate.name in judgements:
                candidate.fixes = judgements[candidate.name].fixes
        return judgements

    def select(self, pool: ThreadPoolExecutor, candidates: list[Candidate], parents: set[str], keep: int,
               request_id: int) -> list[Candidate]:
        if len(candidates) <= keep:
            return candidates
        judgements = self.scores(pool, candidates, request_id)
        if not judgements and parents:
            return ([c for c in candidates if c.name in parents] + [c for c in candidates if c.name not in parents])[:keep]

        def rank(item: tuple[int, Candidate]) -> tuple[float, int]:
            index, candidate = item
            judgement = judgements.get(candidate.name)
            score = judgement.score if judgement else 99.0
            return (score + (PARENT_MARGIN if candidate.name in parents else 0.0), index)

        return [candidate for _, candidate in sorted(enumerate(candidates), key=rank)[:keep]]


    def read_text(self, pool: ThreadPoolExecutor) -> str:
        content = [{"type": "input_text", "text": prompts.TR_USER}, self.target, *self.closeup]
        first = [{"type": "input_text", "text": prompts.TR_USER + prompts.TR_KIND}, self.target, *self.closeup]
        call = Call(TEXT_READ_ID, SOL, prompts.TR_SYSTEM, first, "high", 16384, text=prompts.tr_kind_schema())
        try:
            reply = self.run_stage(pool, [call])[0]
            found = json.loads(reply.output_text) if reply is not None else {"texts": []}
            self.organic = found.get("kind") == "soft_or_organic"
            items = found["texts"]
        except (ValueError, TypeError, KeyError, AttributeError):
            return ""
        agreed = None
        if any(readable(item.get("text", "")) for item in items[:12]):
            check = Call(TEXT_CHECK_ID, SOL, prompts.TR_SYSTEM, content, "max", 16384, text=prompts.tr_schema())
            try:
                second = self.run_stage(pool, [check])[0]
                agreed = {text_key(c.get("text", "")) for c in json.loads(second.output_text)["texts"]} if second is not None else None
            except (ValueError, TypeError, KeyError, AttributeError):
                agreed = None
        lines = []
        for item in items[:12]:
            text = str(item.get("text", "")).strip()
            if agreed is not None and text_key(text) not in agreed:
                continue
            if readable(text):
                lines.append(f'- "{text}" on {item.get("where", "")}; colour: {item.get("colour", "")}; style: '
                             f'{item.get("style", "")}; size: {item.get("size", "")}')
        if not lines:
            return ""
        return ("\n\nVISIBLE TEXT IN THE PHOTO (read once from the photo, letter by letter): reproduce every item below exactly as "
                "written here, letter by letter (keep unusual spellings), in the same place, colour, style and size, and keep all "
                "of it in every version of the module; never drop text that another version had." + ("" if self.organic else " Draw each item in Latin letters, digits and common signs with the "
                "library's built-in font (other scripts by hand, as the photo shows them): `F.label` as the material map of the part that carries it, or `F.text` inside that "
                "part's `F.paint` texture (`F.paint(512, ...)` for long or small text; one 512 texture uses a quarter of the 4 MB texture memory), large enough to read in the four close-ups.") + "\n" + ("" if self.organic else LETTERING_NOTES) + "\n".join(lines))

    def routed_plan(self, plan: StagePlan) -> StagePlan:
        if self.slant_routed:
            return plan
        steps, *paths = (tuple(replace(step, nudge=step.nudge.replace(prompts.PLAYBOOK, "")) for step in path)
                         for path in (plan.steps, *plan.line_paths))
        return replace(plan, steps=steps, line_paths=tuple(paths))

    def first_drafts(self, pool: ThreadPoolExecutor, plan: StagePlan) -> list[Candidate]:
        nudge = [{"type": "input_text", "text": plan.draft_nudge}] if plan.draft_nudge else []
        calls = [self.module_call(DRAFT_ID + i, draft.model, draft.effort, nudge, draft.start)
                 for i, draft in enumerate(plan.drafts)]
        for call in calls:
            call.alone = plan.standby is not None and call.model == ASTRA63
        return [c for c in self.modules(pool, calls, [f"d{i}" for i in range(len(calls))]) if c is not None]

    def run_stages(self, plan: StagePlan) -> str:
        plan = self.routed_plan(plan)
        self.plan = plan
        self.renderer.cap = plan.render_cap
        self.wrapper = chain_wrapper(plan.fill)
        self.end_reserve = 2 * worst_case(SOL, 4000, 11, SELECT_MAX_OUTPUT)
        if LOW_BUDGET and plan.draft_keep <= 1:
            self.end_reserve = 0.0
        closeup = object_closeup(self.image)
        if closeup is not None:
            self.closeup = [{"type": "input_image", "image_url": data_url(closeup), "detail": "high"}]
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="miner404") as pool:
            block = self.read_text(pool)
            if self.organic:
                self.instructions = self.instructions.replace(prompts.FAC_DOC, "", 1)
            if block:
                self.instructions = self.instructions + block
            survivors = self.first_drafts(pool, plan)
            if not survivors and plan.standby is not None and self.astra63_losses:
                self.astra63_losses = 0
                plan = self.plan = self.routed_plan(plan.standby)
                survivors = self.first_drafts(pool, plan)
            routed = list(plan.steps)
            if not survivors:
                guard = [{"type": "input_text", "text": prompts.DRAFT_GUARD}]
                calls = [self.module_call(REDRAFT_ID + i, SOL, "high", guard, draft.start)
                         for i, draft in enumerate(plan.drafts[:3])]
                survivors = [c for c in self.modules(pool, calls, [f"e{i}" for i in range(len(calls))]) if c is not None]
            if not survivors:
                calls = [self.module_call(REDRAFT_ID + 5, SOL, "xhigh", guard, plan.drafts[0].start)]
                survivors = [c for c in self.modules(pool, calls, ["e5"]) if c is not None]
            if not survivors:
                return fallback_module(self.image)
            self.best_so_far = survivors[0].source
            drafts = survivors
            if plan.line_steps:
                survivors = self.run_finals(pool, self.run_lines(pool, survivors))
                return self.shipped(pool, survivors, drafts, plan)
            survivors = self.drafts_kept(pool, survivors, plan)
            kept = list(survivors)
            survivors = [self.merged_pick(pool, drafts, survivors[0]), *survivors[1:]]
            for round_index in range(1, plan.merge_rounds):
                merged = survivors[0]
                survivors[0] = self.merged_pick(pool, [merged, *drafts], merged, 20 * round_index)
            self.best_so_far = survivors[0].source
            self.face_on(pool, survivors[0])
            if plan.draft_review:
                self.gate_notes = self.draft_review_notes(pool, survivors[0])
            steps = list(routed)
            survivors = self.run_steps(pool, survivors, routed, steps, 0, len(steps))
            survivors = self.run_tail(pool, survivors)
            survivors = self.run_finals(pool, survivors)
            survivors = self.run_last_edits(pool, survivors)
            return self.shipped(pool, survivors, [*kept, *drafts], plan)

    def shipped(self, pool: ThreadPoolExecutor, survivors: list[Candidate], earlier: list[Candidate], plan: StagePlan) -> str:
        winner = self.select(pool, survivors, set(), 1, FINAL_SELECT_ID)[0]
        winner = self.unstretched(pool, winner)
        clean = self.unflagged(winner, [*survivors, *earlier])
        if clean is None:
            return fallback_module(self.image)
        winner = clean
        self.best_so_far = winner.source
        self.end_others = [*survivors, *earlier]
        with self.renderer.reserving(OPTIONAL_ROOM):
            winner = self.fixed_view(self.speed_guard(pool, winner, self.end_others))
            self.best_so_far = winner.source
            return self.fitted_last(winner, plan)

    def shown(self, source: str) -> bytes | None:
        try:
            front = self.renderer.render(source, LEAN_VIEW)
        except RenderRejected:
            return None
        return None if _empty(front) else front

    def with_rater(self, ask: Callable[[compare.Rater], Any]) -> Any:
        try:
            self.rater = self.rater or compare.WORTH(self.image)
            return ask(self.rater)
        except Exception as error:
            raise compare.RaterFailed(f"The rater failed: {error!r}") from error

    def rated_above(self, kind: str, one: Sequence[bytes], other: Sequence[bytes], least: float) -> bool:
        return self.with_rater(lambda rater: compare.above(rater, kind, one, other, least))

    def ratings_left(self, views: Sequence[bytes]) -> float:
        return self.with_rater(lambda rater: rater.left(views))

    def best_version(self, source: str | None) -> str | None:
        front = self.shown(source) if compare.WORTH is not None and source else None
        if front is None:
            return source
        shots = lru_cache(maxsize=32)(judge_shots)
        room = self.ratings_left(shots(front)) - BASE_RATINGS
        most = next((number for number in range(len(self.plan.fan), 0, -1) if number + 2 * min(number, chooser.GLANCE_KEPT) <= room), 0)
        luna = [(source, front)]
        versions = [(source, front), *self.fan(source, most, luna)]
        def select(pool, threshold):
            return chooser.chosen(pool, self.shown, lambda kind, one, other, least: self.rated_above(kind, shots(one), shots(other), least),
                                  lambda front: self.with_rater(lambda rater: rater.glance(shots(front))), self.runs_fast,
                                  lambda: not self.renderer.over(CHOICE_ROOM) and self.ratings_left(shots(front)) >= BASE_RATINGS, threshold)
        with compare.AT_ONCE:
            best = select(versions, 0.25)
            if best == source and len(luna) > 1 and not self.renderer.over(CHOICE_ROOM):
                def available(kind, one, other, least):
                    a, b = shots(one), shots(other)
                    if kind == "rate" and not self.with_rater(lambda rater: rater.fits_pair(a, b)):
                        return False
                    return self.rated_above(kind, a, b, least)
                best = chooser.chosen(luna, self.shown, available,
                                      lambda front: self.with_rater(lambda rater: rater.glance(shots(front))), self.runs_fast,
                                      lambda: not self.renderer.over(CHOICE_ROOM) and self.ratings_left(shots(front)) >= BASE_RATINGS, 0.10)
        if best != source:
            try:
                with Image.open(io.BytesIO(self.image)) as image:
                    if image.size == (1024, 1024) and not chooser.preserves_parts(source, best):
                        return source
            except (OSError, ValueError, TypeError):
                pass
        return source if _flagged(best) and not _flagged(source) else best

    def runs_fast(self, source: str) -> bool:
        parts = self.unwrapped(source)
        return parts is not None and light(parts[0])

    def unwrapped(self, source: str) -> tuple[str, str] | None:
        head, at = "" if self.organic else FACTORY_JS, source.rfind(WRAPPER[:33])
        raw, wrapper = source[len(head):at - 1].replace("function __asset404(", "export default function generate(", 1), source[at:]
        return (raw, wrapper) if at > 0 and self.wrap(raw, wrapper) == source else None

    def fan(self, source: str, most: int, luna: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
        parts = self.unwrapped(source) if most and not self.renderer.over(FAN_ROOM) else None
        if parts is None:
            return []
        raw, self.wrapper = parts
        parent = self.render_module("fan", source, raw)
        if not isinstance(parent, Candidate):
            return []
        waiting, made = list(enumerate(self.plan.fan[:most])), []
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="miner404") as pool:
            while waiting and not self.renderer.over(FAN_ROOM):
                calls: list[Call] = []
                for number, step in waiting:
                    call = self.rewrite_call(FAN_ID + number, *step.rewrites[0], parent, "", step.nudge, step.patch, numbered=step.numbered, close=step.close)
                    call.max_output_tokens = call.reserve_output = FAN_OUTPUT[call.model]
                    call.hard = call.alone = True
                    if not self.fits_hard(call, tuple(self.worst(one, one.max_output_tokens) for one in calls)):
                        break
                    calls.append(call)
                if not calls:
                    break
                waiting = waiting[len(calls):]
                for call, reply in zip(calls, self.run_stage(pool, calls), strict=True):
                    codes = [] if reply is None else self.fan_codes(parent.raw, reply.output_text)
                    child = next(filter(None, (self.fan_child(parent, code) for code in codes)), None)
                    if child is not None:
                        made.append(child)
                        if FAN_ID <= call.request_id < FAN_ID + 8:
                            luna.append(child)
        return made

    @staticmethod
    def fan_codes(raw: str, reply: str) -> Iterator[str]:
        found = lenient.blocks(raw, reply)
        largest = sorted(range(len(found)), key=lambda at: -sum(map(len, found[at][2])))
        for without in ([-1, *largest] if len(found) > 1 else [-1] * len(found))[:FAN_TRIES]:
            yield lenient.applied(raw, found, without)

    def fan_child(self, parent: Candidate, code: str) -> tuple[str, bytes] | None:
        raw = fix_module(code) if _EXPORT.search(code) else parent.raw
        if raw == parent.raw or _flagged(raw) or newly_follows(raw, parent) or self.renderer.over(CHOICE_ROOM):
            return None
        source = self.wrap(raw)
        front = self.shown(source)
        return None if front is None else (source, front)

    def fixed_view(self, winner: Candidate) -> Candidate:
        if not follows_camera(winner.raw):
            return winner
        raw = without_hooks(winner.raw)
        return Candidate(f"{winner.name}.fixed", self.wrap(raw), b"", b"", raw, parent=winner)

    def run_lines(self, pool: ThreadPoolExecutor, drafts: list[Candidate]) -> list[Candidate]:
        self.face_on(pool, drafts[0])
        apart = self.plan.line_steps or len(self.plan.steps)
        pending = self.fo_pending
        # Preserve the original Sol output limits until both paths finish. Release the hold before local comparison.
        if compare.COMPARER is None and not self.plan.own_edits:
            views = range(len(PICK_ANGLES)) if self.plan.terra_picks else PICK_VIEWS
            self.pick_hold = tuple(self.worst(self.pick_call(0, b"", b"", view)) for view in views) * 2 * (self.plan.lines - 1)
            if self.plan.last_pick:
                self.pick_hold = self.last_hold(len(PICK_ANGLES) * (self.plan.lines + 1))
        lines, notes = [], []
        paths = self.plan.line_paths or (self.plan.steps[:apart],) * self.plan.lines
        numbers = self.plan.line_numbers or range(self.plan.lines)
        for line, draft, path in zip(numbers, (drafts * self.plan.lines)[:self.plan.lines], paths, strict=True):
            if lines and not self.late_edit_fits(next(step for step in path if step.rewrites), draft):
                break
            self.fo_pending = pending
            self.gate_notes = self.draft_review_notes(pool, draft, line)
            survivors = [draft]
            for index, step in enumerate(path):
                guarded = step.rewrites and (line or self.plan.own_edits)
                if self.renderer.over(CHAIN_ROOM) or (guarded and not self.late_edit_fits(step, survivors[0])):
                    break
                survivors = self.advance(pool, survivors, step, index, line)
            lines.append(survivors[0])
            notes.append((self.gate_notes, self.fo_pending))
            self.best_so_far = lines[0].source
        self.pick_hold = ()
        moved = [number for number, end in enumerate(lines) if end is not drafts[0]] or [0]
        if self.plan.own_edits:
            chosen, *others = moved
            self.other_line = (lines[others[0]], notes[others[0]][0]) if others else None
        else:
            chosen = moved[self.picked_line(pool, [lines[number] for number in moved])]
            if (chosen == 0 and len(lines) == 2 and 1 in moved and not lines[1].unfinished
                    and self.first_edit is not None and self.first_edit_warning(*self.first_edit)):
                chosen = 1
        self.gate_notes, self.fo_pending = notes[chosen]
        current = lines[chosen]
        previous = current.parent
        if (len(lines) == 2 and not self.plan.own_edits and not self.fo_pending
                and current.previous_notes is not None and previous is not None
                and not current.unfinished and not previous.unfinished
                and self.first_edit_warning(previous, current, reserve_pair=True)
                and self.prefer_previous_views(previous, current)):
            lines[chosen] = previous
            self.gate_notes = current.previous_notes
        self.best_so_far = lines[chosen].source
        return self.run_steps(pool, [lines[chosen]], list(self.plan.steps), list(self.plan.steps), apart, len(self.plan.steps))

    def picked_line(self, pool: ThreadPoolExecutor, lines: list[Candidate]) -> int:
        if self.plan.terra_picks and not self.plan.last_pick and len(lines) == 2:
            if compare.WORTH is None:
                return 0
            shown = [self.shown(line.source) for line in lines]
            if any(front is None for front in shown):
                return 0
            versions = [(line.source, front) for line, front in zip(lines, shown, strict=True)]
            shots = lru_cache(maxsize=2)(judge_shots)
            with compare.AT_ONCE:
                source, _ = chooser.better(
                    versions,
                    lambda kind, one, other, least: self.rated_above(kind, shots(one), shots(other), least),
                    lambda front: self.with_rater(lambda rater: rater.glance(shots(front))),
                    lambda source: True,
                )
            return int(source != lines[0].source)
        if self.plan.last_pick:
            return self.last_choice(pool, lines)
        chosen = 0
        for rival in range(1, len(lines)):
            if self.line_gap(pool, lines[chosen], lines[rival], LINE_PICK_ID + 20 * (rival - 1)) > 0:
                chosen = rival
        return chosen

    def last_choice(self, pool: ThreadPoolExecutor, finals: list[Candidate]) -> int:
        if len(finals[0].shots) < len(PICK_ANGLES):
            return 0
        shown = self.last_gaps(pool, [(finals[0], other) for other in finals[1:]], LINE_PICK_ID + 1, 0, 2 * len(PICK_ANGLES))
        rated = sorted([(0.0, 0), *((-sum(gaps) / len(gaps), number) for number, gaps in enumerate(shown, 1) if gaps)])
        if len(rated) < 2:
            return 0
        best = rated[0][1]
        one, two = sorted(number for _, number in rated[:2])
        gaps = [] if one else list(shown[two - 1])
        for turn in (0, 1) if one else (1,):
            gaps += self.last_gaps(pool, [(finals[one], finals[two])], LINE_PICK_ID + 81, turn, 0)[0]
        total = sum(gaps)
        return two if total > 0 else one if total < 0 else best

    def last_gaps(self, pool: ThreadPoolExecutor, pairs: Sequence[tuple[Candidate, Candidate]], request_id: int, turn: int,
                  later: int) -> list[list[float]]:
        if compare.COMPARER is not None:
            return [[self.closer(one, two).gap] for one, two in pairs]
        gaps: list[list[float]] = [[] for _ in pairs]
        for view in range(len(PICK_ANGLES)):
            turned = (view in LAST_TURNED) != bool(turn)
            calls = [self.last_ask(request_id + 10 * number + 2 * view + turn, first.shots[view], second.shots[view], view)
                     for number, (first, second) in enumerate(pair[::-1] if turned else pair for pair in pairs)]
            if not self.budget.allows_hard([*self.last_hold(later),
                                            *(self.worst(call, call.max_output_tokens) for call in calls)]):
                break
            for known, gap in zip(gaps, map(shown_gap, self.run_stage(pool, calls)), strict=True):
                if gap is not None:
                    known.append(-gap if turned else gap)
        return gaps

    def line_gap(self, pool: ThreadPoolExecutor, first: Candidate, second: Candidate, request_id: int) -> float:
        if first.source == second.source or min(len(first.shots), len(second.shots)) < len(PICK_ANGLES):
            return 0.0
        own = self.closer(first, second)
        if own is not None:
            return own.gap
        if self.plan.terra_picks:
            gaps = self.view_gaps(pool, first, second, request_id, range(len(PICK_ANGLES)), TERRA)
            return sum(gaps) / len(gaps) if gaps else 0.0
        quick = self.view_gaps(pool, first, second, request_id, PICK_VIEWS, TERRA)
        careful = [gap for view in range(len(PICK_ANGLES))
                   for gap in self.view_gaps(pool, first, second, request_id + 10, (view,), SOL)]
        return sum(sum(gaps) / len(gaps) for gaps in (quick, careful) if gaps)

    def view_gaps(self, pool: ThreadPoolExecutor, first: Candidate, second: Candidate, request_id: int, views: Sequence[int],
                  model: str) -> list[float]:
        calls = [self.pick_call(request_id + 2 * view + turn, one.shots[view], two.shots[view], view, model)
                 for view in views for turn, (one, two) in enumerate(((first, second), (second, first)))]
        if not (self.budget.allows([self.worst(call) for call in calls])
                and self.budget.allows_hard([self.worst(call, call.max_output_tokens) for call in calls])):
            return []
        shown = [shown_gap(reply) for reply in self.run_stage(pool, calls)]
        return [(straight - turned) / 2 for straight, turned in zip(shown[::2], shown[1::2], strict=True)
                if straight is not None and turned is not None]

    def run_steps(self, pool: ThreadPoolExecutor, survivors: list[Candidate], routed: list[Step], steps: list[Step],
                  start: int, stop: int) -> list[Candidate]:
        plan = self.plan
        for index in range(start, stop):
            if self.renderer.over(CHAIN_ROOM):
                break
            if index:
                steps[index:] = self.fit_rest(list(routed), index, survivors[0])
            step = steps[index]
            if plan.clay_review and index == min(ROUND_REVIEWS):
                self.clay_on = True
            if plan.clay_review and plan.draft_review and index in ROUND_REVIEWS and "gate" in step.info and not self.p12_done:
                self.gate_notes += self.draft_review_notes(pool, survivors[0], ROUND_REVIEWS[index], True)
            if index in plan.review_steps and step.rewrites and "gate" in step.info and not self.p12_done:
                self.gate_notes += self.draft_review_notes(pool, survivors[0], ROUND_REVIEW_OFFSET + 10 * index, True)
            survivors = self.advance(pool, survivors, step, index)
            self.best_so_far = survivors[0].source
        return survivors

    def run_tail(self, pool: ThreadPoolExecutor, survivors: list[Candidate]) -> list[Candidate]:
        if LOW_BUDGET and self.cut:
            return survivors
        for number, step in enumerate(self.plan.tail):
            index = len(self.plan.steps) + number
            if self.renderer.over(CHAIN_ROOM) or any(_flagged(candidate.raw) for candidate in survivors):
                break
            calls: list[Call] = []
            bases: dict[int, str] = {}
            for position, parent in enumerate(survivors):
                request_id = REWRITE_BASE * (index + 1) + 10 * position
                extra = (self.gate_notes if "gate" in step.info else "") + step.nudge
                call = self.rewrite_call(request_id, *step.rewrites[0], parent, "", extra, step.patch)
                call.max_output_tokens = TAIL_MAX_OUTPUT
                if step.fallback and not (self.fits(call) and self.fits_hard(call)):
                    call = self.rewrite_call(request_id, *step.fallback, parent, "", extra, step.patch)
                    call.max_output_tokens = TAIL_MAX_OUTPUT
                if step.patch:
                    bases[position] = parent.raw
                calls.append(call)
            asks = [estimate(self.ask_call(0, b"", b"", angle, TAIL_ASK_MAX_OUTPUT))
                    for _ in survivors for angle in GATE_ANGLES[:step.gate_views]]
            if not self.budget.allows([*(estimate(call) for call in calls), *asks], keep_calls=TAIL_KEEP_CALLS,
                                      keep_credits=self.end_reserve):
                break
            if LOW_BUDGET and not self.budget.allows_hard([*(self.worst(call, call.max_output_tokens) for call in calls), *asks]):
                break
            children = self.modules(pool, calls, [f"r{index}.{position}.0" for position in range(len(survivors))],
                                    bases if step.patch else None, hold=asks, parents=survivors)
            kept = list(survivors)
            for position, child in enumerate(children):
                if child is None:
                    continue
                child.parent = survivors[position]
                if not _flagged(child.raw) and not newly_follows(child.raw, survivors[position]) and \
                        self.judge_pick(pool, survivors[position], child, SELECT_ID + 10 * (index + 1) + 2 * position, index,
                                        step.gate_views, TAIL_ASK_MAX_OUTPUT):
                    kept[position] = child
                self.history.append((index, child.notes, kept[position] is child))
                self.changes.append((index, code_changes(survivors[position].raw, child.raw), kept[position] is child))
            survivors = kept
            self.best_so_far = survivors[0].source
        return survivors

    def run_whole(self, pool: ThreadPoolExecutor, survivors: list[Candidate]) -> list[Candidate]:
        done = len(self.plan.steps)
        self.plan = self.routed_plan(self.plan.whole)
        steps = list(self.plan.steps)
        return self.run_tail(pool, self.run_steps(pool, survivors, list(steps), steps, done, len(steps)))

    def run_finals(self, pool: ThreadPoolExecutor, survivors: list[Candidate]) -> list[Candidate]:
        self.plan = replace(self.plan, gate_by=self.plan.late_gate_by)
        edited = asked = False
        for number, step in enumerate(self.plan.finals):
            index = len(self.plan.steps) + number
            if self.renderer.over(CHAIN_ROOM) or (edited and step.only_first):
                break
            if number == 0:
                edit = self.rewrite_call(0, *step.rewrites[0], survivors[0], "", self.gate_notes + step.nudge, step.patch, numbered=step.numbered)
                self.edit_need = (self.worst(edit, SHEET_EDIT_ROOM), *self.gate_reserve(step.gate_views, LATE_ASK_OUTPUT),
                                  *self.next_edits(survivors[0], 0, NEXT_EDIT_ROOMS[2]), *self.fan_reserve(survivors[0]))
                survivors = [self.as_shipped(pool, survivors[0]), *survivors[1:]]
                self.edit_need = ()
            rival = parent = survivors[0]
            if number and self.other_line is not None:
                parent, step = self.other_start(parent, step)
            hold = (*self.choice_hold(len(self.finished) + 1), *self.fan_reserve(parent))
            alone = () if asked or not self.plan.own_edits else (call_credits(ASTRA63, max(0, FIRST_EDIT_UNSEEN - self.unseen_input), 0),)
            seen = [(room, True) for room in NEXT_EDIT_ROOMS[:2]] if step.close else []
            for output, near in (*seen, *((room, False) for room in (STRONG_ROOMS if self.plan.strong_edits else NEXT_EDIT_ROOMS))):
                ahead = self.next_edits(parent, number, output)
                call = self.final_call(REWRITE_BASE * (index + 1), step, parent, (*hold, *(ahead or alone)), later=number > 0 and not step.only_first, followed=bool(ahead), close=near)
                if not (ahead or near) or (call is not None and call.effort == step.rewrites[0][1]):
                    break
            if call is None and number == 0 and self.plan.whole is not None:
                return self.run_whole(pool, survivors)
            if call is None:
                continue
            asked = True
            child = self.modules(pool, [call], [f"r{index}.0.0"], {0: parent.raw} if step.patch else None, parents=[parent])[0]
            if child is None:
                continue
            edited = True
            child.parent = parent
            follows = newly_follows(child.raw, parent)
            kept = not follows and self.judge_pick(pool, rival, child, SELECT_ID + 10 * (index + 1), index, step.gate_views,
                                                   strong=step.rewrites[0][0] != SOL, least=step.least)
            self.history.append((index, child.notes, kept))
            self.changes.append((index, code_changes(parent.raw, child.raw), kept))
            if not follows and choosable(child):
                self.finished.append(child)
            if kept:
                survivors = [child, *survivors[1:]]
                self.best_so_far = child.source
        return survivors

    def other_start(self, kept: Candidate, step: Step) -> tuple[Candidate, Step]:
        other, notes = self.other_line
        self.other_line = None
        source = self.wrap(other.raw)
        shown = other if source == other.source else self.render_module(other.name, source, other.raw)
        if not isinstance(shown, Candidate):
            return kept, step
        self.gate_notes = notes
        first = self.plan.finals[0]
        return other if shown is other else reshown(other, shown), replace(step, nudge=first.nudge, close=first.close)

    def as_shipped(self, pool: ThreadPoolExecutor, parent: Candidate) -> Candidate:
        if (self.fo_pending or not parent.raw or _TILT not in self.wrapper or _TILT not in parent.source
                or self.renderer.over(CHAIN_ROOM + LEAN_ROOM) or not lean.from_above(self.image)):
            return parent
        try:
            tilt = self.tilt_as_photo(pool, parent.source.replace(_TILT, "", 1))
            if not tilt:
                return parent
            wrapper = chain_wrapper(self.plan.fill, True).replace(_TILT, f"  root.rotation.x = {tilt} * Math.PI / 180;\n", 1)
            shown = self.render_module(parent.name, self.wrap(parent.raw, wrapper), parent.raw)
        except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
            raise
        except Exception:
            return parent
        if not isinstance(shown, Candidate):
            return parent
        self.wrapper, self.best_so_far, self.lean_seen = wrapper, shown.source, tilt
        return reshown(parent, shown)

    def choices(self, kept: Candidate) -> list[Candidate]:
        if not self.plan.last_pick:
            return [kept]
        others = [one for one in self.finished if one is not kept]
        return [kept, *others[:1], *others[1:][2 - LAST_FINALS:]]

    def run_last_edits(self, pool: ThreadPoolExecutor, survivors: list[Candidate]) -> list[Candidate]:
        if not (self.plan.last_edits or self.plan.last_pick):
            return survivors
        parent, index = survivors[0], len(self.plan.steps) + len(self.plan.finals)
        finals, waiting = self.choices(parent), list(enumerate(self.plan.last_edits))
        while waiting and not self.renderer.over(CHAIN_ROOM):
            calls, sent, bases = [], [], {}
            for number, step in waiting:
                hold = (*(self.worst(call, call.max_output_tokens) for call in calls),
                        *self.last_hold(len(PICK_ANGLES) * (len(finals) + len(calls) + 2)))
                call = self.final_call(REWRITE_BASE * (index + 1) + number, step, parent, hold)
                if call is not None:
                    if step.patch:
                        bases[len(calls)] = parent.raw
                    calls.append(call)
                    sent.append(number)
            if not calls:
                break
            waiting = [(number, step) for number, step in waiting if number not in sent]
            children = self.modules(pool, calls, [f"r{index}.0.{number}" for number in sent], bases, [CREDIT_LIMIT],
                                    [parent] * len(calls))
            for child in children:
                if child is not None and choosable(child) and not newly_follows(child.raw, parent):
                    child.parent = parent
                    finals.append(child)
        if self.fo_pending:
            finals = [one for one in finals if self.stands(one.source)] or finals
            self.fo_pending = False
        winner = finals[self.last_choice(pool, finals)]
        self.best_so_far = winner.source
        return [winner]

    def final_call(self, request_id: int, step: Step, parent: Candidate, hold: tuple[float, ...] = (), later: bool = False,
                   followed: bool = False, close: bool = False) -> Call | None:
        extra = (self.gate_notes if "gate" in step.info else "") + step.nudge
        asks = self.gate_reserve(step.gate_views, LATE_ASK_OUTPUT)
        held = (*self.after_late_edit(step.gate_views), *hold)
        tokens = len(parent.raw) / MODULE_CHARS_PER_TOKEN
        for model, effort in (step.rewrites[0], *((step.fallback,) if step.fallback and not close else ())):
            call = self.rewrite_call(request_id, model, effort, parent, step.focus[0] if step.focus else "", extra, step.patch,
                                     numbered=step.numbered, close=close)
            most, least = lines_room(model, effort, tokens) if step.numbered else final_room(step.patch, effort, tokens)
            if later and effort == "high":
                least = min(least, NEXT_EDIT_LEAST)
            if followed:
                most = min(most, FIRST_EDIT_MOST)
            call.hard, call.rescue = True, step.rescue
            for cap in range(most, least - 1, -500):
                call.max_output_tokens = call.reserve_output = cap
                if self.fits_hard(call, held):
                    call.asks = asks
                    return told_room(call, FIRST_EDIT_TEXT if followed else LATE_TEXT)
        return None

    def unstretched(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        if not stretches_whole_object(winner.raw):
            return winner
        for request_id, text in ((9790, 'In this step change only how the proportions are made. The module scales the whole object, or the group that holds it, by different amounts along different axes. Remove that scale and build the same proportions into the parts by changing the numbers that define them: the size arguments of each geometry (widths, heights, depths, radii, lengths), the points of profiles, shapes and paths, and the positions of the parts. Do not move the stretch into another scale: no scale.set, scale.x, scale.y, scale.z or geometry.scale with different values along different axes for this. Keep every other part, color and material as it is.'), (9791, "This step has one job. The module stretches the whole object, or the group that holds all of it, with a scale that differs between the axes (a scale.set with unequal values, or a scale.x, scale.y or scale.z set on that object). Remove that scale and give the object the same final proportions through the parts themselves:\n1. Work out the factor the stretch applies along X, along Y and along Z.\n2. Change every part's own size parameters by those factors: widths, heights and depths, radii and lengths, profile and path points, extrusion depths.\n3. Move every part by the same factors: multiply each position along X, Y and Z, nested groups and instances included.\n4. For a rotated part, apply the factors along the object's axes, not along the part's own axes.\n5. Use no scale call with different values along different axes for this, on any object or geometry.\nThen check the renders against the target: the overall width, height and depth must match it as before. Keep every color, material, texture, count and detail, and the structure of the code, exactly as they are; change only the numbers this needs.")):
            call = self.rewrite_call(request_id, SOL, "xhigh", winner, "", " " + text)
            if LOW_BUDGET:
                call.reserve_output, call.hard = call.max_output_tokens, True
                if not self.budget.allows_hard([self.worst(call)], keep_calls=2):
                    break
            else:
                text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
                images = sum(1 for c in call.content if c["type"] == "input_image")
                if not self.budget.allows([worst_case(call.model, text_chars, images, call.max_output_tokens)], keep_calls=2):
                    break
            fixed = self.modules(pool, [call], [f"fx{request_id}"], parents=[winner])[0]
            if fixed is not None and not stretches_whole_object(fixed.raw) and not stretches_by_edits(fixed.raw) and \
                    _nonuniform_scales(fixed.raw) <= _nonuniform_scales(winner.raw):
                fixed.parent = winner.parent
                return fixed
        clean = winner.parent
        while clean is not None and (stretches_whole_object(clean.raw) or stretches_by_edits(clean.raw)):
            clean = clean.parent
        return clean if clean is not None else winner

    @staticmethod
    def unflagged(winner: Candidate, others: list[Candidate]) -> Candidate | None:
        seen: set[int] = set()
        for start in (winner, *others):
            node = start
            while node is not None and id(node) not in seen:
                seen.add(id(node))
                if not stretches_whole_object(node.raw) and not stretches_by_edits(node.raw):
                    return node
                node = node.parent
        return None

    def speed_guard(self, pool: ThreadPoolExecutor, winner: Candidate, others: list[Candidate]) -> Candidate:
        if not winner.raw:
            return winner
        work = texcost.texture_work(winner.raw)
        if work is None or work.ms < texcost.LIMIT_MS:
            cost = geocost.geometry_work(winner.raw)
            return winner if cost is None or cost.ms < geocost.LIMIT_MS else self.lighter(winner, others) or winner
        return self.speed_repair(pool, winner, work) or self.lighter(winner, others) or winner

    @staticmethod
    def lighter(winner: Candidate, others: list[Candidate]) -> Candidate | None:
        checked = 0
        for node in lineage(winner, others):
            if checked >= SPEED_FALLBACKS:
                return None
            if node.raw and not _flagged(node.raw):
                checked += 1
                if light(node.raw):
                    return node
        return None

    def speed_repair(self, pool: ThreadPoolExecutor, winner: Candidate, work: texcost.Work) -> Candidate | None:
        call = self.module_call(SPEED_REPAIR_ID, SOL, "high", [
            {"type": "input_text", "text": prompts.speed_repair(work.heaviest(SPEED_HINTS), winner.raw)}])
        call.instructions = prompts.patch_instructions(self.instructions)
        call.max_output_tokens = TAIL_MAX_OUTPUT
        if LOW_BUDGET:
            call.reserve_output, call.hard = call.max_output_tokens, True
            if not self.budget.allows_hard([self.worst(call)]):
                return None
        elif not self.budget.allows([self.worst(call)]):
            return None
        reply = self.run_stage(pool, [call])[0]
        if reply is None:
            return None
        applied = patch.apply(winner.raw, reply.output_text, extract_source)
        raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
        raw = fix_module(raw) if raw is not None else None
        if raw is None or _flagged(raw) or _nonuniform_scales(raw) > _nonuniform_scales(winner.raw):
            return None
        if not light(raw):
            return None
        source = self.wrap(raw)
        try:
            self.renderer.render(source, FRONT_JUDGE)
        except RenderRejected:
            return None
        return Candidate(f"{winner.name}.fast", source, b"", b"", raw, parent=winner)

    def fitted_last(self, winner: Candidate, plan: StagePlan) -> str:
        if not winner.raw:
            return winner.source
        wrapper = chain_wrapper(plan.fill, True)
        fitted, late = self.fitted(winner, wrapper)
        return self.walked_back(winner, wrapper) if late else fitted

    def fitted(self, winner: Candidate, wrapper: str) -> tuple[str, bool]:
        exceeded = self.renderer.exceeded
        source = self.wrap(winner.raw, wrapper)
        try:
            self.renderer.render(source, FRONT_JUDGE)
        except RenderRejected:
            return winner.source, self.renderer.exceeded > exceeded
        shipped = self.angled(source)
        return shipped, self.renderer.exceeded > exceeded

    def walked_back(self, winner: Candidate, wrapper: str) -> str:
        tried = {winner.raw}
        for node in lineage(winner, self.end_others):
            if len(tried) > WALK_RENDERS:
                break
            if not node.raw or node.raw in tried or _flagged(node.raw) or follows_camera(node.raw) or not light(node.raw):
                continue
            tried.add(node.raw)
            shipped, late = self.fitted(node, wrapper)
            if not late:
                return shipped
        return winner.source

    def angled(self, source: str) -> str:
        try:
            best, _ = angle.best_angle(self.image, source, lambda s: self.renderer.render(s, LEVEL_VIEW))
            if best == angle.DEFAULT:
                return source
            turned = angle.with_angle(source, best)
            self.renderer.render(turned, FRONT_JUDGE)
            return turned
        except (ExchangePending, WitnessError, RenderUnavailable):
            raise
        except Exception:
            return source

    def face_on(self, pool: ThreadPoolExecutor, draft: Candidate) -> bool:
        try:
            if self.slant_routed or prompts.FO_OLD not in self.instructions or _TILT not in draft.source:
                return False
            level = draft.source.replace(_TILT, "", 1)
            boxes = []
            saved = (set(self.renderer.rendered), self.renderer.give_ups, self.renderer.refused)
            try:
                for theta in (0, 90):
                    png = self.renderer.render(level, replace(LEVEL_VIEW, thetas=(theta,)))
                    rgb = Image.open(io.BytesIO(png)).convert("RGB").resize((measure_own.S, measure_own.S), Image.BILINEAR)
                    mask = measure_own.render_mask(np.asarray(rgb).astype(np.float32))
                    if mask.sum() <= 20:
                        return False
                    ys, xs = np.nonzero(mask)
                    boxes.append((int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))
            except Exception:
                return False
            finally:
                self.renderer.rendered, self.renderer.give_ups, self.renderer.refused = saved
            (h0, w0), (h90, w90) = boxes
            if max(h0, h90) >= FO_FLAT * max(w0, w90):
                return False
            rgb = measure_own.rgb256(self.image)
            bg, noise, band = measure_own._plane(rgb)
            outline = None
            for k in (1.0, 0.75, 0.5):
                outline = measure_own._seg(rgb, bg, noise, band, k)
                if outline is not None:
                    break
            if outline is None or 1.0 / measure_own.aspect(outline) < FO_PHOTO:
                return False
            ask = Call(FACE_ON_ID, SOL, prompts.FO_SYSTEM, [{"type": "input_text", "text": prompts.FO_USER}, self.target],
                       "high", GATE_LOW_MAX_OUTPUT, text=prompts.fo_schema())
            reply = self.run_stage(pool, [ask])[0]
            if reply is None or json.loads(reply.output_text).get("answer") != "yes":
                return False
        except (ExchangePending, WitnessError, RenderUnavailable):
            raise
        except Exception:
            return False
        self.instructions = self.instructions.replace(prompts.FO_OLD, prompts.FO_NEW, 1)
        self.fo_pending = True
        return True

    def stands(self, source: str) -> bool:
        try:
            level = source.replace(_TILT, "", 1)
            boxes = []
            saved = (set(self.renderer.rendered), self.renderer.give_ups, self.renderer.refused)
            try:
                for theta in (0, 90):
                    png = self.renderer.render(level, replace(LEVEL_VIEW, thetas=(theta,)))
                    rgb = Image.open(io.BytesIO(png)).convert("RGB").resize((measure_own.S, measure_own.S), Image.BILINEAR)
                    mask = measure_own.render_mask(np.asarray(rgb).astype(np.float32))
                    if mask.sum() <= 20:
                        return False
                    ys, xs = np.nonzero(mask)
                    boxes.append((int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))
            finally:
                self.renderer.rendered, self.renderer.give_ups, self.renderer.refused = saved
            (h0, w0), (h90, w90) = boxes
            return max(h0, h90) >= FO_STAND * max(w0, w90)
        except (ExchangePending, WitnessError, RenderUnavailable):
            raise
        except Exception:
            return False

    def drafts_kept(self, pool: ThreadPoolExecutor, drafts: list[Candidate], plan: StagePlan) -> list[Candidate]:
        ordered = self.select(pool, drafts, set(), len(drafts) - 1 if len(drafts) > plan.draft_keep else plan.draft_keep, SELECT_ID)
        if len(drafts) <= plan.draft_keep:
            return ordered
        kept, starts = [], set()
        for draft in ordered:
            start = plan.drafts[int(draft.name[1:])].start
            if start not in starts:
                starts.add(start)
                kept.append(draft)
        kept += [draft for draft in ordered if draft not in kept]
        return kept[:plan.draft_keep]

    def prefer_previous_views(self, previous: Candidate, current: Candidate) -> bool:
        """Require a strict majority of the existing views to support rollback."""
        if len(previous.shots) != 4 or len(current.shots) != 4:
            return False
        try:
            target = likeness.photo_shot(self.image)
            if target is None:
                return False

            def measurements(candidate: Candidate) -> np.ndarray:
                rows = []
                size = (likeness.FRAME, likeness.FRAME)
                for data in candidate.shots:
                    with Image.open(io.BytesIO(data)) as im:
                        rgb = np.asarray(im.convert("RGB").resize(size, Image.Resampling.BOX))
                    shot = likeness.Shot(rgb, rgb.min(2) < 248)
                    if not shot.ok:
                        raise ValueError("Empty view")
                    rows.append(likeness.measures(shot, target))
                return np.asarray(rows)

            gains = likeness.gains(0, measurements(current), measurements(previous))
            return (len(gains) == 4 and np.isfinite(gains).all()
                    and sum(gain > 0 for gain in gains) > len(gains) // 2)
        except (OSError, ValueError, ArithmeticError):
            return False

    def first_edit_warning(self, parent: Candidate, child: Candidate, *, reserve_pair: bool = False) -> bool:
        if (self.plan.lines < 2 or compare.WORTH is None or parent.source == child.source
                or len(parent.shots) != 4 or len(child.shots) != 4):
            return False
        try:
            with Image.open(io.BytesIO(self.image)) as image:
                if image.size != (1024, 1024):
                    return False
            a, b = parent.shots, child.shots
            with compare.AT_ONCE:
                # Price the screen at the more expensive set of views. Leave
                # room for the planned fan, shortlist, incumbent and pose pair.
                count = len(self.plan.fan)
                later = count + 2 * min(count, chooser.GLANCE_KEPT) + 3 * BASE_RATINGS
                if reserve_pair:
                    # Reserve two fully scored finalists, the incumbent and the pose pair.
                    count = min(count, 2)
                    later = count + 2 * min(count, chooser.GLANCE_KEPT) + 3 * BASE_RATINGS
                extra = 2 * BASE_RATINGS if reserve_pair else 2
                if min(self.ratings_left(a), self.ratings_left(b)) < later + extra:
                    return False
                return (self.with_rater(lambda r: r.fits_pair(a, b))
                        and self.rated_above("glance", a, b, 0.10)
                        and self.rated_above("rate", a, b, 0.10))
        except (compare.RaterFailed, OSError, ValueError):
            return False

    def advance(self, pool: ThreadPoolExecutor, survivors: list[Candidate], step: Step, index: int, line: int = 0) -> list[Candidate]:
        if self.p12_done:
            self.cut = True
            return survivors
        select_id = SELECT_ID + 10 * (index + 1)
        calls, names, owners = [], [], []
        made: list[tuple[Candidate, str, str]] = []
        bases: dict[int, str] = {}
        asks = (*self.gate_reserve(step.gate_views), *self.pick_hold) if LOW_BUDGET else ()
        held = []
        full = []
        for position, parent in enumerate(survivors):
            focus = step.focus[position % len(step.focus)] if step.focus else ""
            for number, (model, effort) in enumerate(step.rewrites):
                request_id = REWRITE_BASE * (index + 1) + 10 * (line + position) + number
                extra = ((self.gate_notes if "gate" in step.info else "")
                         + (PFG if index in PFG_STEPS and self.pfm_fail() else "")
                         + step.nudge)
                call = self.rewrite_call(request_id, model, effort, parent, focus, extra, step.patch, step.anew, step.numbered)
                if step.fallback and not (self.fits(call, tuple(held), asks) and self.fits_hard(call, tuple(full))):
                    call = self.rewrite_call(request_id, *step.fallback, parent, focus, extra, step.patch, numbered=step.numbered)
                if LOW_BUDGET:
                    whole = max(TC_FLOOR, int(len(parent.raw) / MODULE_CHARS_PER_TOKEN * 1.1) + 4000)
                    floor = call.max_output_tokens if call.model == ASTRA63 else TC_FLOOR_PATCH if step.patch else whole
                    while (floor < call.max_output_tokens
                           and not (self.fits(call, tuple(held), asks) and self.fits_hard(call, tuple(full)))):
                        call.max_output_tokens = max(floor, call.max_output_tokens - 1000)
                    if not (self.fits(call, tuple(held), asks) and self.fits_hard(call, tuple(full))):
                        continue
                    if step.patch and index == P12_STEP and not self.p12_done:
                        call = self.p12_swap(call, request_id, parent, focus, extra, len(asks), tuple(full))
                    held += [self.worst(call), *asks]
                    full.append(self.worst(call, call.max_output_tokens))
                    call.asks = asks
                if step.patch:
                    bases[len(calls)] = parent.raw
                calls.append(call)
                names.append(f"r{index}.{line + position}.{number}")
                made.append((parent, focus, extra))
                owners.append(position)
        if any(getattr(one, "p12", False) for one in calls):
            self.p12_done = True
        sent = self.budget.calls
        parents = [survivors[owner] for owner in owners]
        children = self.modules(pool, calls, names, bases if step.patch else None, parents=parents)
        if self.p12_done and all(child is None for child, one in zip(children, calls, strict=True) if getattr(one, "p12", False)):
            self.p12_done = False
        if LOW_BUDGET and step.rewrites and (self.budget.calls == sent or any((one.model, one.effort) not in self.plan.steps[index].rewrites
                                                             for one in calls)):
            self.cut = True
        for k, call in enumerate(calls):
            if (children[k] is not None or call.request_id not in self.capped or call.effort != "max" or step.patch
                    or not step.fallback or step.fallback[1] == "max"):
                continue
            parent, focus, extra = made[k]
            again = self.rewrite_call(call.request_id + WALL_RESEND_OFFSET, *step.fallback, parent, focus, extra, step.patch)
            if LOW_BUDGET:
                waiting = tuple(ask for child, one in zip(children, calls, strict=True) if child is not None for ask in one.asks)
                if not (self.fits(again, waiting, asks) and self.fits_hard(again)):
                    continue
                again.asks = asks
                self.cut = True
            children[k] = self.modules(pool, [again], [names[k]], parents=[parent])[0]
        for owner, child in zip(owners, children, strict=True):
            if child is not None:
                child.parent = survivors[owner]
        kept = list(survivors)
        for owner, child in zip(owners, children, strict=True):
            if child is not None:
                if not newly_follows(child.raw, survivors[owner]) and \
                        self.judge_pick(pool, survivors[owner], child, select_id + 2 * (line + owner), index, step.gate_views):
                    if line == 0 and index == 1 and owner == 0:
                        self.first_edit = (survivors[owner], child)
                    kept[owner] = child
                self.history.append((index, child.notes, kept[owner] is child))
                self.changes.append((index, code_changes(survivors[owner].raw, child.raw), kept[owner] is child))
        return kept

    def p12_swap(self, call: Call, request_id: int, parent: Candidate, focus: str, extra: str, views: int,
                 full: tuple[float, ...]) -> Call:
        astra = self.rewrite_call(request_id, ASTRA62, P12_EFFORT, parent, focus, extra, True)
        if astra.model == ASTRA63 or not self.plan.late_drops:
            if astra.model != ASTRA63:
                astra.max_output_tokens = P12_MAX_OUTPUT
            astra.reserve_output, astra.p12 = astra.max_output_tokens, True
            asks = [self.p12_estimate(self.ask_call(0, b"", b"", angle, P12_ASK_MAX_OUTPUT))
                    for angle in GATE_ANGLES[:views]]
            return astra if self.p12_fits([*full, self.p12_estimate(astra), *asks]) else call
        astra.max_output_tokens = P12_MAX_OUTPUT
        astra.reserve_output, astra.p12 = P12_MAX_OUTPUT, True
        asks = [self.ask_call(0, b"", b"", angle, P12_ASK_MAX_OUTPUT) for angle in GATE_ANGLES[:views]]
        if not self.p12_fits([*full, self.p12_estimate(astra), *map(self.p12_estimate, asks)]):
            return call
        held = [*full, *map(self.p12_cost, asks)]
        cap = self.p12_cap(astra, held)
        if cap < P12_MIN_OUTPUT:
            return call
        astra.max_output_tokens = astra.reserve_output = cap
        return astra if self.p12_fits([*held, self.p12_cost(astra)]) else call

    def p12_cap(self, call: Call, others: Sequence[float]) -> int:
        call.max_output_tokens = P12_MAX_OUTPUT
        cost = self.p12_cost(call) + sum(others)
        with self.budget._lock:
            over = self.budget.credits + self.budget._reserved_credits + cost - (CREDIT_LIMIT - P12_ROOM)
        if over <= 0:
            return P12_MAX_OUTPUT
        weights = PRICING["models"][call.model]
        return P12_MAX_OUTPUT - math.ceil(over / min(weights["output_credits_per_token"],
                                                     weights["long_output_credits_per_token"]))

    def p12_estimate(self, call: Call) -> float:
        text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
        images = sum(1 for c in call.content if c["type"] == "input_image")
        return call_credits(call.model, int(text_chars / P12_CHARS_PER_TOKEN) + images * P12_TOKENS_PER_IMAGE,
                            call.max_output_tokens)

    def p12_cost(self, call: Call) -> float:
        return max(self.p12_estimate(call), self.worst(call, call.max_output_tokens))

    def p12_fits(self, estimates: Sequence[float]) -> bool:
        with self.budget._lock:
            return (self.budget.calls + self.budget._reserved_calls + len(estimates) <= CALL_LIMIT
                    and self.budget.credits + self.budget._reserved_credits + sum(estimates) <= CREDIT_LIMIT - P12_ROOM)

    def p12_reserve(self, estimate: float) -> bool:
        with self.budget._lock:
            if (self.budget.calls + self.budget._reserved_calls + 1 > CALL_LIMIT
                    or self.budget.credits + self.budget._reserved_credits + estimate > CREDIT_LIMIT - P12_ROOM):
                return False
            self.budget._reserved_calls += 1
            self.budget._reserved_credits += estimate
            return True

    @staticmethod
    def best(candidates: list[Candidate], judgements: dict[str, Judgement]) -> Candidate:
        def key(item: tuple[int, Candidate]) -> tuple[float, int]:
            index, candidate = item
            judgement = judgements.get(candidate.name)
            return (judgement.score if judgement else 99.0, index)

        return min(enumerate(candidates), key=key)[1]


def by_camera(pipeline: Pipeline, source: str | None, image: bytes) -> str | None:
    try:
        level = lean.at_angle(source, 0) if source and lean.from_above(image) else None
        if level is None:
            return None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="miner404") as pool:
            tilt = pipeline.tilt_as_photo(pool, level)
        if tilt is None:
            return None
        picked = lean.at_angle(source, tilt)
        pipeline.renderer.render(picked, FRONT_JUDGE)
        return picked
    except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
        raise
    except Exception:
        return None


def approve_pose(pipeline: Pipeline, before: bytes, after: bytes) -> bool:
    rater = getattr(pipeline, "rater", None)
    if rater is None or lean.same(before, after):
        return True
    try:
        with compare.AT_ONCE:
            first, second = judge_shots(before), judge_shots(after)
            if not rater.fits_pair(first, second):
                return True
            return not (rater.rate(first) - rater.rate(second) > 0.1)
    except (compare.RaterFailed, ArithmeticError, ValueError):
        return True


def lean_pick(pipeline: Pipeline, source: str | None, image: bytes) -> str | None:
    def pose(source: str | None) -> str | None:
        # A camera pass may already have replaced the conditional tilt with a constant.
        # Rebuild only the generated wrapper. Keep the delivered source as the fallback.
        template = source
        fixed = None
        if source and lean.at_angle(source, 0) is None:
            at = source.rfind(lean.BAKE)
            begin = source.rfind(_TILT.splitlines()[0], 0, at)
            if at < 0 or begin < 0:
                return source
            tail = source[begin + len(_TILT.splitlines()[0]):at].strip()
            match = re.fullmatch(r"root\.rotation\.x = (\d+) \* Math\.PI / 180;", tail)
            if tail and not match:
                return source
            fixed = int(match[1]) if match else 0
            template = source[:begin] + _TILT + "  " + source[at:]
        try:
            level = lean.at_angle(template, 0) if source else None
            if level is None:
                return source
            size_sheet = pipeline.renderer.render(level, LEAN_SIZE_VIEW)
            above = lean.from_above(image)
            if above and lean.kind(size_sheet) == "mid":
                if not lean.same(pipeline.renderer.render(source, LEAN_VIEW), pipeline.renderer.render(level, LEAN_VIEW)):
                    return source
                picked = lean.at_angle(template, lean.MID_ABOVE)
                pipeline.renderer.render(picked, FRONT_JUDGE)
                return picked
            options = lean.angles(size_sheet)
            if not options:
                return source
            modules = {a: lean.at_angle(template, a) for a in options}
            sheets = {a: pipeline.renderer.render(modules[a], LEAN_VIEW) for a in lean.order(source, options)}
            shipped = pipeline.renderer.render(source, LEAN_VIEW)
            base = next((a for a, sheet in sheets.items() if lean.same(shipped, sheet)), None)
            if fixed is not None and base is None and tuple(options) == lean.LOW_ANGLES:
                options = [a for a in options if a >= fixed]
            else:
                options = lean.upward(options, base)
            options = lean.order(source, options)
            if len(options) < 2:
                pipeline.lean_asked = base
                return source
            top = 15 if 0 in options and base == 0 else 30
            ask = Call(LEAN_ID, SOL, lean.SYSTEM, lean.content(image, [sheets[a] for a in options]), "high", LEAN_MAX_OUTPUT,
                       text=lean.schema(len(options)), hard=True)
            if not pipeline.fits_hard(ask):
                ask.max_output_tokens = LEAN_LOW_MAX_OUTPUT
            if not pipeline.fits_hard(ask):
                return source
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="miner404") as pool:
                reply = pipeline.run_stage(pool, [ask])[0]
            if reply is None:
                return source
            picked = modules[pitch_view.choose(lean, reply.output_text, options, top)]
            proposed = next(a for a in options if modules[a] == picked)
            if not approve_pose(pipeline, shipped, sheets[proposed]):
                return source
            pipeline.renderer.render(picked, FRONT_JUDGE)
            return picked
        except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
            raise
        except Exception:
            return source

    return check_elevation(pipeline, pose(source), image)

def check_elevation(pipeline: Pipeline, final: str | None, image: bytes) -> str | None:
    if not final or pipeline.renderer.over(2):
        return final
    best = final
    try:
        from . import picker, compare
        from .elevations import variants
        choices = variants(final)
        if len(choices) < 2:
            return final
        with compare.AT_ONCE:
            if pipeline.rater is None:
                pipeline.rater = picker.rater(image)
            rater = pipeline.rater
            current = judge_shots(pipeline.renderer.render(final, FRONT_JUDGE))
            peak = None
            for angle, proposal in choices.items():
                if angle == "keep":
                    continue
                if pipeline.renderer.over(1):
                    break
                try:
                    shots = judge_shots(pipeline.renderer.render(proposal, FRONT_JUDGE))
                except RenderRejected:
                    continue
                if shots == current:
                    continue
                if not rater.fits_pair(current, shots):
                    break
                if rater.glance(shots) <= rater.glance(current):
                    continue
                if peak is None:
                    peak = rater.rate(current) + 0.10
                value = rater.rate(shots)
                if math.isfinite(value) and value > peak:
                    best, peak = proposal, value
    except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
        raise
    except Exception:
        return best
    return best


def prepare_source(pipeline: Pipeline, image: bytes, plan: StagePlan) -> str | None:
    try:
        source = pipeline.run_stages(plan)
    except RendersGivenUp:
        shipped = pipeline.best_so_far
        if shipped is None or stretches_whole_object(shipped) or stretches_by_edits(shipped):
            raise
        return without_hooks(shipped) if follows_camera(shipped) else shipped
    except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable, compare.RaterFailed):
        raise
    except Exception:
        shipped = pipeline.best_so_far
        if shipped and not stretches_whole_object(shipped) and not stretches_by_edits(shipped):
            return without_hooks(shipped) if follows_camera(shipped) else shipped
        return fallback_module(image)
    posed = by_camera(pipeline, source, image)
    if posed is not None:
        return pipeline.best_version(posed)
    source = add_mid_tilt(source, image, lambda untilted: pipeline.renderer.render(untilted, MID_TILT_VIEW),
                          (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable))
    return pipeline.best_version(source)


def run(image: bytes, seed: int, calls: ModelCalls, renderer: Renderer, plan: StagePlan) -> str | None:
    pipeline = Pipeline(image, seed, calls, renderer)
    hold = pipeline.lean_hold()
    reserved = pipeline.budget.reserve_hard(hold)
    try:
        source = prepare_source(pipeline, image, plan)
    finally:
        if reserved:
            pipeline.budget.release(hold)
    return lean_pick(pipeline, source, image)




ROUND_COST = {("gpt-6-astra", "high"): (494, 10313), ("gpt-6.2-sol", "xhigh"): (10712, 9125), ("gpt-6.2-sol", "high"): (748, 9575)}
SELECT_CALL_CREDITS = 15731
MODULE_GROWTH = 1.15


MODULE_CHARS_PER_TOKEN = 2.85
PATCH_FLOOR = 0.4
PATCH_PRIOR = 0.6


def readable(text: object) -> bool:
    text = str(text).strip()
    return bool(text) and "illegible" not in text.lower() and not (text.startswith("[") and text.endswith("]"))


def text_key(text: object) -> str:
    return "".join(str(text).split()).casefold()


def shown_gap(reply: Response | None) -> float | None:
    try:
        answer = json.loads(reply.output_text) if reply is not None else None
        return float(answer["penalty_1"]) - float(answer["penalty_2"])
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def reshown(kept: Candidate, shown: Candidate) -> Candidate:
    return replace(kept, source=shown.source, front=shown.front, sides=shown.sides, views=shown.views, shots=shown.shots, paints=shown.paints, clay=b"")


def judge_shots(front: bytes) -> list[bytes]:
    image = Image.open(io.BytesIO(front)).convert("RGB")
    width, height = image.size
    shots = []
    for x, y in ((0, 0), (width // 2, 0), (0, height // 2), (width // 2, height // 2)):
        buffer = io.BytesIO()
        image.crop((x, y, x + width // 2, y + height // 2)).save(buffer, "PNG")
        shots.append(buffer.getvalue())
    return shots


def gate_notes(asks: Sequence[tuple[str, bool, str]], kept_child: bool) -> str:
    other = "the version before it" if kept_child else "a rewrite the judge rejected"
    lines = []
    for where, parent_first, issues in asks:
        issues = issues.strip()
        if not issues:
            continue
        current = 1 if parent_first != kept_child else 2
        lines.append(f"- {where}: Model {current} is the current module, Model {3 - current} is {other}. {issues[:900]}")
    return prompts.GATE_NOTES.format(notes="\n".join(lines)) if lines else ""


def _visible_tokens(reply: object) -> int:
    usage = getattr(reply, "usage", None)
    if usage is None:
        return 0
    get = (lambda obj, key: obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None))
    out = get(usage, "output_tokens") or 0
    details = get(usage, "output_tokens_details")
    reasoning = (get(details, "reasoning_tokens") or 0) if details is not None else 0
    return max(0, int(out) - int(reasoning))


def code_changes(old: str, new: str, limit: int = 10) -> str:
    lines = [line for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
             if line[:1] in "+-" and not line.startswith(("+++", "---")) and line[1:].strip()]
    shown = [f"  {line[0]} {line[1:].strip()[:110]}" for line in lines[:limit]]
    if len(lines) > limit:
        shown.append(f"  ... and {len(lines) - limit} more changed lines")
    return "\n".join(shown) if shown else "  (no code change)"


def vertex_count(errors: str) -> int:
    try:
        found = json.loads(errors)
        rules = {str(failure["rule"]) for failure in found["failures"]}
        count = (found.get("metrics") or {}).get("vertices")
        if not isinstance(count, int):
            count = int(str(found["failures"][0]["detail"]).split(">")[0].strip())
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        return 0
    return count if rules == {"VERTEX_LIMIT_EXCEEDED"} and count > VERTEX_LIMIT else 0


def estimate(call: Call) -> float:
    text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
    images = sum(1 for c in call.content if c["type"] == "input_image")
    return worst_case(call.model, text_chars, images, call.max_output_tokens)


def lineage(winner: Candidate, others: list[Candidate]) -> Iterator[Candidate]:
    seen = {id(winner)}
    for start in (winner.parent, *others):
        node = start
        while node is not None and id(node) not in seen:
            seen.add(id(node))
            yield node
            node = node.parent


def light(raw: str) -> bool:
    work = texcost.texture_work(raw)
    if work is None or work.ms >= texcost.LIMIT_MS:
        return False
    cost = geocost.geometry_work(raw)
    return cost is None or cost.ms < geocost.LIMIT_MS


def _flagged(raw: str) -> bool:
    return stretches_whole_object(raw) or stretches_by_edits(raw)


def choosable(one: Candidate) -> bool:
    return len(one.shots) >= len(PICK_ANGLES) and not _flagged(one.raw)


def newly_follows(raw: str, parent: Candidate | None) -> bool:
    return follows_camera(raw) and not (parent is not None and follows_camera(parent.raw))


def patched_repair(errors: str) -> bool:
    return errors == FOLLOWS_CAMERA or bool(vertex_count(errors))
