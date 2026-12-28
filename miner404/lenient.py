from __future__ import annotations

import re
from difflib import SequenceMatcher

BLOCK = re.compile(r"^<{5,9}[ \t]*LINES?[ \t]+(\d+)(?:[ \t]*[-–:][ \t]*(\d+))?([^\n]*)\n(.*?)^={5,9}[^\n]*\n(.*?)^>{5,9}", re.S | re.M)
NUMBER = re.compile(r"^ *\d+\| ?")
QUIET = re.compile(r"/\*.*?\*/|//[^\n]*|'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\"|`(?:[^`\\]|\\.)*`", re.S)
NAME = re.compile(r"^(\s*)(?:const|let|class|function)\s+([A-Za-z_$][\w$]*)")
NEAR, SURE, SAME = 10, 0.7, 0.6

Block = tuple[int, int, list[str]]


def _bare(text: str) -> str:
    text = NUMBER.sub("", text).strip()
    return NUMBER.sub("", text[1:-1]).strip() if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'`" else text


def _alike(want: str, line: str) -> float:
    line = line.strip()
    if not want:
        return 1.0 if not line else 0.0
    return 1.0 if line.startswith(want) else SequenceMatcher(None, want, line[:len(want)], autojunk=False).ratio()


def _place(lines: list[str], number: int, want: str) -> tuple[float, int]:
    spots = [number - 1 + step for step in range(-NEAR, NEAR + 1) if 0 <= number - 1 + step < len(lines)]
    return max(((_alike(want, lines[at]) - 0.01 * abs(at - number + 1), at) for at in spots), default=(0.0, -1))


def _depth(text: str) -> tuple[int, ...]:
    text = QUIET.sub("", text)
    return tuple(text.count(one) - text.count(two) for one, two in ("()", "[]", "{}"))


def _twice(lines: list[str], start: int, stop: int, new: list[str]) -> bool:
    fresh = [found.groups() for line in new if (found := NAME.match(line))]
    gone = {found.groups() for line in lines[start:stop] if (found := NAME.match(line))}
    for pad, name in fresh:
        if (pad, name) in gone:
            continue
        for walk in (range(start - 1, -1, -1), range(stop, len(lines))):
            for at in walk:
                if lines[at].strip() and len(lines[at]) - len(lines[at].lstrip()) < len(pad):
                    break
                if (found := NAME.match(lines[at])) and found.groups() == (pad, name):
                    return True
    return len(set(fresh)) < len(fresh)


def _span(lines: list[str], first: int, last: int, quotes: list[str]) -> tuple[int, int] | None:
    near, start = _place(lines, first, quotes[0])
    if near < SURE or last < first:
        return None
    if last == first:
        return start, start + 1
    same = start + last - first
    sure, stop = _place(lines, last, quotes[-1]) if len(quotes) > 1 else (0.0, -1)
    if same < len(lines) and (len(quotes) < 2 or _alike(quotes[-1], lines[same]) >= min(SAME, sure)):
        stop = same
    elif sure < SURE:
        return None
    return start, stop + 1


def blocks(raw: str, reply: str) -> list[Block]:
    lines, out = raw.split("\n"), []
    for found in BLOCK.finditer(reply):
        quotes = [_bare(line) for line in found[4].rstrip("\n").split("\n")]
        if not any(quotes) and found[3].strip():
            quotes = [_bare(found[3])]
        span = _span(lines, int(found[1]), int(found[2] or found[1]), quotes)
        if span is None:
            continue
        start, stop = span
        new = found[5][:-1].split("\n") if found[5].strip() else []
        if new and all(NUMBER.match(line) for line in new if line.strip()):
            new = [NUMBER.sub("", line, count=1) for line in new]
        if stop <= start or [line.strip() for line in lines[start:stop]] == [line.strip() for line in new]:
            continue
        if _depth("\n".join(lines[start:stop])) != _depth("\n".join(new)) or _twice(lines, start, stop, new):
            continue
        if all(stop <= a or start >= b for a, b, _ in out):
            out.append((start, stop, new))
    return sorted(out)


def applied(raw: str, found: list[Block], without: int = -1) -> str:
    lines = raw.split("\n")
    for at in range(len(found) - 1, -1, -1):
        if at != without:
            start, stop, new = found[at]
            lines[start:stop] = new
    return "\n".join(lines)
