from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from functools import cmp_to_key

from . import lean
from .compare import UNSURE

LEAN_STEPS, MOST_LEAN = (4, 8, 12), 38
STEP_PRICE, OTHER_LEAST, GLANCE_KEPT = 0.09 / 65, 0.1, 4
_BAKED = f"  {lean.BAKE}\n"
_LEAN = re.compile(r"  root\.rotation\.x = (-?[\d.]+) \* Math\.PI / 180;\n")

Look = Callable[[str], bytes | None]
Above = Callable[[str, bytes, bytes, float], bool]
Glance = Callable[[bytes], float]
More = Callable[[], bool]
Version = tuple[str, bytes]


def split(source: str) -> tuple[str, str]:
    at = source.rfind("export default")
    return source[:at], source[at:]


def leaned(source: str) -> float | None:
    end = split(source)[1]
    found = _LEAN.findall(end)
    if end.count(_BAKED) != 1 or end.count("root.rotation.x") != len(found) or len(found) > 1:
        return None
    return float(found[0]) if found else 0.0


def with_lean(source: str, angle: int) -> str:
    body, end = split(source)
    end = _LEAN.sub("", end)
    return body + (end.replace(_BAKED, f"  root.rotation.x = {angle} * Math.PI / 180;\n{_BAKED}") if angle else end)


def ranked(versions: Sequence[Version], above: Above, kind: str) -> list[Version]:
    return sorted(versions, key=cmp_to_key(lambda one, other: above(kind, other[1], one[1], 0) - above(kind, one[1], other[1], 0)))


def hopeful(others: Sequence[Version], kept: Version, above: Above, glance: Glance) -> list[Version]:
    ahead = sorted(((glance(one[1]) - glance(kept[1]), one) for one in others), key=lambda pair: -pair[0])
    if len(ahead) > GLANCE_KEPT and ahead[GLANCE_KEPT - 1][0] >= UNSURE + max(0.0, ahead[GLANCE_KEPT][0]):
        return [one for _, one in ahead[:GLANCE_KEPT]]
    higher = [one for one in others if above("glance", one[1], kept[1], 0)]
    return higher if len(higher) <= GLANCE_KEPT else ranked(higher, above, "glance")[:GLANCE_KEPT]


def better(versions: Sequence[Version], above: Above, glance: Glance, sound: Callable[[str], bool], threshold: float = OTHER_LEAST) -> Version:
    kept, *others = versions
    for other in ranked([one for one in hopeful(others, kept, above, glance) if above("rate", one[1], kept[1], threshold)], above, "rate"):
        if sound(other[0]):
            return other
    return kept


def preserves_parts(before: str, after: str) -> bool:
    """Check the proposed edit against the current module."""
    if before == after:
        return True
    def counts(source: str) -> dict[str, int]:
        hits: dict[str, int] = {}
        for name in re.findall(r"(?m)^[ \t]*([a-zA-Z_$][\w$]*(?:\.[\w$]+)*)[ \t]*\(", source):
            if name not in {"if", "while", "for", "switch", "catch"}:
                hits[name] = hits.get(name, 0) + 1
        return hits
    original, proposed = split(before)[0], split(after)[0]
    kept = counts(proposed)
    return all(n - kept.get(name, 0) < 2 for name, n in counts(original).items())


def chosen(versions: Sequence[Version], look: Look, above: Above, glance: Glance, sound: Callable[[str], bool], more: More, threshold: float = OTHER_LEAST) -> str:
    source, front = better(versions, above, glance, sound, threshold)
    now = leaned(source)
    if now is None:
        return source
    best, best_front, paid = source, front, 0.0
    for step in LEAN_STEPS:
        if round(now) + step > MOST_LEAN:
            continue
        if not more():
            break
        tried = with_lean(source, round(now) + step)
        seen = look(tried)
        if seen is None:
            continue
        price = STEP_PRICE * step * step
        if above("glance", seen, front, price) and above("rate", seen, best_front, price - paid):
            best, best_front, paid = tried, seen, price
    return best
