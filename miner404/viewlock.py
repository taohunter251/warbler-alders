from __future__ import annotations

import re
from functools import lru_cache

from .stretch import _STRINGS, _mask, _pairs, _template_end

_SHADER = re.compile(r"(?<![\w$])onBeforeCompile(?![\w$])")
_CALLBACK = re.compile(r"(?<![\w$])on(?:Before|After)Render(?![\w$])")
_HOOKS = re.compile(r"(?<![\w$])on(BeforeCompile|BeforeRender|AfterRender)(?![\w$])")
_NAMED = re.compile(r"\[\s*['\"`]on(?:Before|After)Render['\"`]\s*\]")
_QUOTE = re.compile(r"['\"`]")
_GLSL = re.compile(r"[;{}=]|\b(?:float|vec[234]|mat[34]|varying|uniform)\b")
_REMARK = re.compile(r"//[^\n]*|/\*.*?\*/|^[ \t]*#[^\n]*", re.S | re.M)
_WORD = re.compile(r"[A-Za-z_]\w*|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?[fFuU]?|[-+*/%]=|[=!<>]=|&&|\|\||\^\^|\+\+|--|\S")
_BILLBOARD = re.compile(r"\b(?:gl_Position|mvPosition)\s*\+?=[^;]*?modelViewMatrix\s*(?:\[\s*3\s*\]|\*\s*vec4\s*\(\s*(?:vec3\s*\(\s*)?0?\.?0*\s*[,)])")
_HANDLER = re.compile(r"\s*[=:]\s*(?:async\s+)?(?:function\b[^(]*\(|\(|(?P<name>[A-Za-z_$][\w$]*(?:\s*\.\s*[A-Za-z_$][\w$]*)*))")
_SHADES = re.compile(r"\.\s*(?:opacity|emissiveIntensity|envMapIntensity|roughness|metalness|clearcoat|clearcoatRoughness)\s*=(?!=)")
_MOVES = re.compile(r"\.\s*(?:offset|center|repeat|rotation|quaternion|position|scale|matrix(?!World)\w*|uniforms|value|visible|needsUpdate|map|geometry)\b"
                    r"(?:\s*\.\s*\w+)*\s*(?:[-+*/]?=(?!=)|\.\s*\w+\s*\()"
                    r"|\.\s*(?:lookAt|setXYZW?|setXY|set[XYZ]|rotate\w+|translate\w+)\s*\(")

_TYPES = frozenset("float int uint bool void vec2 vec3 vec4 ivec2 ivec3 ivec4 mat2 mat3 mat4 sampler2D samplerCube".split())
_LEADS = frozenset("varying uniform attribute const in out inout flat smooth highp mediump lowp precision invariant centroid".split())
_SKIPS = frozenset("{ } ; ) , else do break continue discard default".split())
_SETS = frozenset("= += -= *= /= %=".split())
_BINDS = {"?": 1, "||": 2, "^^": 2, "&&": 3, "==": 4, "!=": 4, "<": 5, ">": 5, "<=": 5, ">=": 5, "+": 6, "-": 6, "*": 7, "/": 7, "%": 7}

EVEN, FREE, ORIGIN, POINT, FRAMED = "even", "free", "origin", "point", "framed"
PLACE, GAZE, CENTRE, OFFSET = "place", "gaze", "centre", "offset"
TURN, BACK, WORLD, SIDE, EDGE = "turn", "back", "world", "side", "edge"
EYE, AXIS, SPAN, EYE_PART, AXIS_PART = "eye", "axis", "span", "eye part", "axis part"
RAY, STEP, RAY_PART = "ray", "step", "ray part"
_AXES = frozenset((EYE, AXIS, SPAN, EYE_PART, AXIS_PART))
_RAYS = frozenset((RAY, STEP, RAY_PART))
_PARTS = frozenset((EYE_PART, AXIS_PART, RAY_PART))
_CAMERA = _AXES | _RAYS
_MATRICES = frozenset((TURN, BACK, WORLD))
_ORDER = (EVEN, FREE, PLACE, CENTRE, GAZE, OFFSET, EDGE, SIDE, WORLD, BACK, TURN, STEP, RAY_PART, EYE_PART, AXIS_PART, SPAN, AXIS, EYE, RAY)
_NAMES = {"viewMatrix": TURN, "modelViewMatrix": TURN, "normalMatrix": TURN, "modelMatrix": WORLD, "cameraPosition": EYE,
          "vViewPosition": GAZE, "mvPosition": GAZE, "geometryViewDir": GAZE, "geometryPosition": GAZE, "isOrthographic": EVEN,
          "position": PLACE, "transformed": PLACE, "true": EVEN, "false": EVEN}
_PLACED = frozenset(("transformed", "gl_Position"))
_ANGLES = frozenset("sin cos tan asin acos atan radians".split())
_WEIGHTS = frozenset("smoothstep step exp exp2 lessThan greaterThan lessThanEqual greaterThanEqual equal notEqual any all not length distance".split())
_KEEPERS = frozenset("abs sign min max clamp saturate sqrt inversesqrt pow pow2 pow3 pow4 log log2".split())
_LOOKUPS = frozenset("floor fract mod ceil texture2D texture textureLod texture2DLodEXT textureGrad texture2DGradEXT texture2DProj".split())
_PLAIN = {ORIGIN: EVEN, POINT: FREE, FRAMED: FREE}
_PASSES = 4
_DEPTH = 12


@lru_cache(maxsize=256)
def follows_camera(raw: str) -> bool:
    if not _HOOKS.search(raw):
        return False
    try:
        code = _mask(raw)
        if _NAMED.search(raw) or _moved_by_callback(code):
            return True
        text = "\n".join(_shader_texts(raw, code)) if _SHADER.search(raw) else ""
        return bool(_BILLBOARD.search(text)) or _Flow(text).turned
    except Exception:
        return True


def without_hooks(raw: str) -> str:
    return _HOOKS.sub(r"unused\1", raw)


def _moved_by_callback(code: str) -> bool:
    pairs = None
    for found in _CALLBACK.finditer(code):
        pairs = pairs or _pairs(code)
        body = _handler(code, found.end(), pairs)
        if body is None or _MOVES.search(body) or not _SHADES.search(body):
            return True
    return False


def _handler(code: str, start: int, pairs: dict[int, int]) -> str | None:
    if re.match(r"\s*\(", code[start:]):
        return _body(code, code.index("(", start), pairs)
    found = _HANDLER.match(code, start)
    if found is None:
        return None
    if not found["name"]:
        return _body(code, found.end() - 1, pairs)
    if re.match(r"\s*=>", code[found.end():]):
        return _tail(code, code.index("=>", found.end()) + 2, pairs)
    name = re.escape(re.split(r"\s*\.\s*", found["name"])[-1])
    for spot in re.finditer(r"\bfunction\s+" + name + r"\s*\(|(?<![\w$.])" + name + r"\s*[=:]\s*(?:function\b[^(]*)?\("
                            r"|(?<![\w$.])" + name + r"\s*\((?=[^()]*\)\s*\{)", code):
        body = _body(code, spot.end() - 1, pairs)
        if body is not None:
            return body
    return None


def _body(code: str, opened: int, pairs: dict[int, int]) -> str | None:
    closed = pairs.get(opened)
    if closed is None:
        return None
    arrow = re.match(r"\s*(?:=>)?\s*", code[closed + 1:])
    return _tail(code, closed + 1 + arrow.end(), pairs)


def _tail(code: str, start: int, pairs: dict[int, int]) -> str | None:
    start += len(code[start:]) - len(code[start:].lstrip())
    if code[start:start + 1] == "{":
        return code[start:pairs[start]] if start in pairs else None
    end = code.find(";", start)
    return code[start:end if end > 0 else len(code)]


def _shader_texts(raw: str, code: str) -> list[str]:
    texts = []
    for found in _QUOTE.finditer(code):
        start, quote = found.start(), found.group()
        if quote == "`":
            text, inner = _filled(raw[start + 1:_template_end(raw, start) - 1])
            for piece in inner:
                texts += _shader_texts(piece, _mask(piece))
        else:
            match = _STRINGS[quote].match(raw, start)
            text = raw[start + 1:match.end() - 1].replace("\\n", "\n").replace("\\t", " ") if match else ""
        if _GLSL.search(text):
            texts.append(_REMARK.sub(" ", text))
    return texts


def _filled(text: str) -> tuple[str, list[str]]:
    out, inner, k = [], [], 0
    while True:
        start = text.find("${", k)
        if start < 0:
            return "".join(out) + text[k:], inner
        end, depth = start + 2, 1
        while end < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        out += [text[k:start], " 1.0 "]
        inner.append(text[start + 2:end - 1])
        k = end


def _plain(kind: str) -> str:
    return _PLAIN.get(kind, kind)


def _loose(kind: str) -> str:
    return FREE if kind == PLACE else _plain(kind)


def _strongest(*kinds: str) -> str:
    return max(map(_plain, kinds), key=_ORDER.index)


class _Flow:
    def __init__(self, text: str) -> None:
        self.functions: dict[str, tuple[list[str], list[str]]] = {}
        self.shared: dict[str, str] = {}
        main = self.lifted(_WORD.findall(text))
        self.turned = False
        for _ in range(_PASSES):
            before = dict(self.shared)
            self.turned = False
            self.known: dict[tuple[str, tuple[str, ...]], str] = {}
            self.run(main, {}, 0)
            if self.shared == before:
                break

    def lifted(self, words: list[str]) -> list[str]:
        out, k, n = [], 0, len(words)
        while k < n:
            if words[k] in _TYPES and k + 2 < n and words[k + 2] == "(" and words[k + 1].isidentifier():
                close = self.closing(words, k + 2)
                if close is not None and words[close + 1:close + 2] == ["{"]:
                    if words[k + 1] == "main":
                        k = close + 2
                        continue
                    end = self.closing(words, close + 1)
                    if end is not None:
                        names = [part[-1] for part in self.parted(words[k + 3:close]) if part]
                        self.functions[words[k + 1]] = (names, words[close + 2:end])
                        k = end + 1
                        continue
            out.append(words[k])
            k += 1
        return out

    @staticmethod
    def closing(words: list[str], opened: int) -> int | None:
        opens, shuts, depth = words[opened], {"(": ")", "{": "}"}[words[opened]], 0
        for k in range(opened, len(words)):
            depth += (words[k] == opens) - (words[k] == shuts)
            if depth == 0:
                return k
        return None

    @staticmethod
    def parted(words: list[str]) -> list[list[str]]:
        parts: list[list[str]] = [[]]
        for word in words:
            if word == ",":
                parts.append([])
            elif word not in ("[", "]") and not word[0].isdigit():
                parts[-1].append(word)
        return parts

    def run(self, words: list[str], env: dict[str, str], depth: int) -> str:
        frame = _Frame(self, words, env, depth)
        while frame.k < len(words):
            before = frame.k
            frame.statement()
            if frame.k == before:
                frame.k += 1
        return frame.returned

    def flagged(self) -> str:
        self.turned = True
        return FREE

    @staticmethod
    def weight(*kinds: str) -> str:
        return EVEN if all(kind == EVEN or kind in _AXES for kind in kinds) else FREE

    def call(self, name: str, kinds: list[str], depth: int) -> str:
        placed = PLACE in kinds and all(_plain(kind) in (PLACE, EVEN) for kind in kinds)
        if placed and name in ("vec2", "vec3", "vec4", "normalize", "abs"):
            return PLACE
        if name in self.functions and depth < _DEPTH:
            return self.followed(name, tuple(kinds), depth + 1)
        kinds = [_loose(kind) for kind in kinds]
        held = set(kinds)
        if name in ("vec2", "vec3", "vec4", "float", "int"):
            return self.packed(name, kinds)
        if name in ("mat2", "mat3", "mat4"):
            if len(kinds) == 1:
                return kinds[0]
            if held & _PARTS:
                return self.flagged()
            return TURN if held == {SIDE} else BACK if held == {AXIS} else FREE
        if name in ("transpose", "inverse") and kinds:
            return {TURN: BACK, BACK: TURN}.get(kinds[0], kinds[0])
        if name == "normalize" and kinds:
            return {STEP: RAY, EYE: AXIS}.get(kinds[0], kinds[0])
        if name == "dot" and len(kinds) == 2:
            return self.projected(*kinds)
        if name == "cross" and len(kinds) == 2:
            return self.flagged() if held & _AXES or held & _RAYS and held <= _RAYS | {EVEN} else FREE
        if name == "mix" and len(kinds) == 3:
            return self.mixed(*kinds[:2])
        if name in _ANGLES:
            return self.flagged() if held & (_AXES | {RAY_PART}) else self.weight(*kinds)
        if name in _LOOKUPS:
            return self.flagged() if held & _AXES else self.weight(*kinds)
        if name in _WEIGHTS:
            return self.weight(*kinds)
        if name in _KEEPERS:
            return _strongest(*kinds) if held <= _PARTS | {EVEN} else self.weight(*kinds)
        if name in ("inverseTransformDirection", "transformDirection") and len(kinds) == 2:
            return self.times(kinds[0], kinds[1]) if name[0] == "i" else self.times(kinds[1], kinds[0])
        return FREE

    def followed(self, name: str, kinds: tuple[str, ...], depth: int) -> str:
        if (name, kinds) not in self.known:
            self.known[name, kinds] = FREE
            names, body = self.functions[name]
            self.known[name, kinds] = self.run(body, dict(zip(names, kinds)), depth)
        return self.known[name, kinds]

    def packed(self, name: str, kinds: list[str]) -> str:
        held = set(kinds)
        if held & _PARTS:
            if not held <= _PARTS | {EVEN}:
                return self.flagged() if held & _AXES else FREE
            if len(kinds) == 1 or name == "vec2":
                return _strongest(*kinds)
            return RAY if RAY_PART in held else EYE if EYE_PART in held else AXIS
        if name == "vec4" and len(kinds) == 2 and kinds[1] == EVEN:
            return kinds[0]
        return _strongest(*kinds) if kinds else EVEN

    @staticmethod
    def projected(a: str, b: str) -> str:
        for one, two in ((a, b), (b, a)):
            if one == SIDE:
                return {GAZE: RAY_PART, CENTRE: EYE_PART, EVEN: AXIS_PART, SIDE: EVEN}.get(two, FREE)
            if two in (EVEN, EDGE) and one in _CAMERA:
                return RAY_PART if one in _RAYS else AXIS_PART
        return EVEN if a == b == EVEN else FREE

    def mixed(self, a: str, b: str) -> str:
        pair = {a, b}
        if pair & _AXES and not pair & _RAYS and not pair <= _AXES | {EVEN}:
            return self.flagged()
        if pair & _RAYS and not pair <= _CAMERA | {EVEN}:
            return FREE
        return _strongest(a, b)

    def field(self, kind: str, name: str) -> str:
        kind = _plain(kind)
        if name in ("xyz", "rgb", "stp", "xyzw", "rgba", "stpq"):
            return kind
        if name in ("w", "a", "q"):
            return FREE if kind == FREE else EVEN
        if kind in _AXES or kind == SIDE:
            return AXIS_PART
        if kind in _RAYS:
            return RAY_PART
        if kind == OFFSET:
            return FREE if name in ("z", "b") else self.flagged()
        return EVEN if kind == EDGE else kind

    def item(self, kind: str, index: str) -> str:
        last = index == "3"
        if kind == TURN:
            return CENTRE if last else SIDE
        if kind == BACK:
            return EYE if last else AXIS
        if kind == WORLD:
            return EVEN if last else EDGE
        return self.field(kind, "w" if last else "z")

    def plus(self, a: str, b: str, minus: bool = False) -> str:
        if {a, b} <= {SPAN, FRAMED}:
            return FRAMED
        if PLACE in (a, b) and {_plain(a), _plain(b)} <= {PLACE, EVEN, FREE}:
            return PLACE
        a, b = _loose(a), _loose(b)
        pair = {a, b}
        if pair == {GAZE, CENTRE} or OFFSET in pair and pair <= {OFFSET, GAZE, EVEN, FREE}:
            return OFFSET
        if pair & _RAYS:
            return _strongest(a, b) if pair <= _CAMERA | {EVEN} else RAY if RAY in pair else FREE
        if pair & _AXES:
            if pair <= _AXES | {EVEN}:
                return _strongest(a, b)
            if minus and a in (EYE, AXIS) or EYE in pair:
                return RAY
            return self.flagged()
        if CENTRE in pair and FREE in pair:
            return GAZE
        if pair & {SIDE, EDGE} and FREE in pair:
            return FREE
        return _strongest(a, b)

    def times(self, a: str, b: str) -> str:
        if a in _MATRICES and b in _MATRICES:
            return TURN if TURN in (a, b) else BACK if BACK in (a, b) else WORLD
        for matrix, vector, back in ((a, b, a == BACK), (b, a, b == TURN)):
            if matrix not in _MATRICES:
                continue
            if matrix == WORLD:
                return vector if vector in _CAMERA else {EVEN: EDGE, ORIGIN: EVEN}.get(vector, FREE)
            if back:
                return vector if vector in _CAMERA else {GAZE: RAY, CENTRE: EYE, ORIGIN: EYE, EVEN: AXIS}.get(vector, FREE)
            return GAZE if vector in _CAMERA else {EVEN: SIDE, ORIGIN: CENTRE, POINT: GAZE, PLACE: OFFSET}.get(vector, FREE)
        return self.scaled(a, b)

    @staticmethod
    def scaled(a: str, b: str, divided: bool = False) -> str:
        if PLACE in (a, b) and {_plain(a), _plain(b)} <= {PLACE, EVEN}:
            return PLACE
        a, b = _loose(a), _loose(b)
        pair = {a, b}
        if pair & _RAYS or pair & _AXES and GAZE in pair:
            return RAY_PART if pair & _PARTS and not pair & (_CAMERA - _PARTS) else STEP if FREE in pair and not divided else RAY
        if pair & _AXES:
            if pair <= _PARTS | {EVEN}:
                return _strongest(a, b)
            if pair & _PARTS and not pair & {EYE, AXIS, SPAN}:
                return AXIS_PART
            if divided:
                return a
            return AXIS if pair <= {EYE, AXIS, EYE_PART, AXIS_PART, EVEN} else SPAN
        if pair & {SIDE, EDGE}:
            return (a if a in (SIDE, EDGE) else b) if divided or len(pair) > 1 and pair <= {SIDE, EDGE, EVEN} else FREE
        return _strongest(a, b)


class _Frame:
    def __init__(self, flow: _Flow, words: list[str], env: dict[str, str], depth: int) -> None:
        self.flow, self.words, self.env, self.depth = flow, words, env, depth
        self.k, self.returned, self.target, self.part = 0, EVEN, "", ""

    def peek(self, ahead: int = 0) -> str:
        return self.words[self.k + ahead] if self.k + ahead < len(self.words) else ""

    def take(self) -> str:
        word = self.peek()
        self.k += 1
        return word

    def pass_over(self, word: str) -> None:
        if self.peek() == word:
            self.k += 1

    def lookup(self, name: str) -> str:
        return self.env.get(name) or self.flow.shared.get(name) or _NAMES.get(name, FREE)

    def store(self, name: str, kind: str) -> None:
        if name in self.flow.shared:
            self.flow.shared[name] = _strongest(self.flow.shared[name], kind)
        else:
            self.env[name] = kind

    def statement(self) -> None:
        word = self.peek()
        if word in _SKIPS:
            self.k += 1
        elif word in ("if", "while", "switch"):
            self.k += 1
            self.pass_over("(")
            self.expression()
            self.pass_over(")")
        elif word == "for":
            self.k += 1
            self.pass_over("(")
        elif word == "return":
            self.k += 1
            if self.peek() != ";":
                self.returned = _strongest(self.returned, self.expression())
        else:
            lead = ""
            while self.peek() in _LEADS:
                lead = lead if lead in ("varying", "uniform", "in", "out") else self.peek()
                self.k += 1
            if self.peek() in _TYPES and self.peek(1).isidentifier():
                self.k += 1
                self.declaration(lead)
            else:
                self.expression()

    def declaration(self, lead: str) -> None:
        while self.peek().isidentifier():
            name = self.take()
            while self.peek() == "[":
                while self.k < len(self.words) and self.take() != "]":
                    continue
            if lead in ("varying", "in", "out"):
                if name not in _NAMES:
                    self.flow.shared.setdefault(name, EVEN)
            elif self.peek() == "=":
                self.k += 1
                self.env.pop(name, None)
                self.store(name, self.expression())
            elif name not in _NAMES:
                self.env[name] = EVEN
            if self.peek() != ",":
                break
            self.k += 1

    def expression(self, least: int = 0) -> str:
        kind = self.unary()
        while True:
            sign = self.peek()
            if sign in _SETS and least <= 1:
                kind = self.assigned(kind, sign)
                continue
            bind = _BINDS.get(sign)
            if bind is None or bind < least:
                return kind
            self.k += 1
            if sign == "?":
                one = self.expression()
                self.pass_over(":")
                kind = _strongest(one, self.expression(1))
                continue
            other = self.expression(bind + 1)
            if sign in "+-":
                kind = self.flow.plus(kind, other, sign == "-")
            elif sign == "*":
                kind = self.flow.times(kind, other)
            elif sign in "/%":
                kind = kind if kind in _MATRICES else self.flow.scaled(kind, other, True)
            else:
                kind = self.flow.weight(kind, other)

    def assigned(self, held: str, sign: str) -> str:
        name, part = self.target, self.part
        self.k += 1
        value = self.expression(1)
        if not name:
            return value
        if name in _PLACED and value in _CAMERA:
            self.flow.flagged()
        if sign in ("+=", "-="):
            value = self.flow.plus(held, value, sign == "-=")
        elif sign != "=":
            value = self.flow.times(held, value) if sign == "*=" else self.flow.scaled(held, value, True)
        if part:
            whole = self.lookup(name)
            if value in _PARTS and whole not in _CAMERA | {EVEN}:
                value = self.flow.flagged() if value in _AXES else FREE
            elif value in _PARTS:
                value = RAY if value == RAY_PART or whole in _RAYS else AXIS
            value = _strongest(whole, value)
        self.store(name, value)
        return value

    def unary(self) -> str:
        word = self.take()
        if word in ("-", "+", "!", "++", "--"):
            return self.unary()
        name = part = ""
        if word == "(":
            kind = self.expression()
            self.pass_over(")")
        elif word[:1].isdigit() or word[:1] == "." and word[1:2].isdigit():
            kind = EVEN
        elif word.isidentifier():
            if self.peek() == "(":
                self.k += 1
                kinds = []
                while self.peek() not in (")", ""):
                    before = self.k
                    kinds.append(self.expression())
                    self.pass_over(",")
                    if self.k == before:
                        self.k += 1
                self.k += 1
                kind = self.flow.call(word, kinds, self.depth)
                if word == "vec4" and kind in (EVEN, FREE, PLACE) and self.peek(-2) in ("1.0", "1.", "1"):
                    kind = ORIGIN if kind == EVEN else POINT
            else:
                name, kind = word, self.lookup(word)
        else:
            if word in (")", ";", "}", ",", "]", ":"):
                self.k -= 1
            return FREE
        while self.peek() in (".", "[", "++", "--"):
            sign = self.take()
            if sign == ".":
                field = self.take()
                kind = self.flow.field(kind, field)
                part = part or field
            elif sign == "[":
                index = self.peek()
                self.expression()
                self.pass_over("]")
                kind = self.flow.item(kind, index)
                part = part or index
        self.target, self.part = name, part
        return kind
