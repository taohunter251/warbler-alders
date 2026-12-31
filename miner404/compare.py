from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass


class RaterFailed(RuntimeError):
    pass


@dataclass(frozen=True)
class Verdict:
    gaps: tuple[float, ...]
    notes: tuple[tuple[str, bool, str], ...] = ()

    @property
    def gap(self) -> float:
        return sum(self.gaps) / len(self.gaps) if self.gaps else 0.0


Views = Sequence[bytes]


@dataclass(frozen=True)
class Rater:
    glance: Callable[[Views], float]
    rate: Callable[[Views], float]
    exact: Callable[[str, Views, Views], float] | None = None
    left: Callable[[Views], float] = lambda views: math.inf
    fits_pair: Callable[[Views, Views], bool] = lambda first, second: False


def above(rater: Rater, kind: str, one: Views, other: Views, least: float) -> bool:
    gap = getattr(rater, kind)(one) - getattr(rater, kind)(other)
    if rater.exact is not None and abs(gap - least) < UNSURE and tuple(one) != tuple(other):
        gap = rater.exact(kind, one, other)
    return gap > least


Comparer = Callable[[bytes, Sequence[bytes], Sequence[bytes]], Verdict]
COMPARER: Comparer | None = None
WORTH: Callable[[bytes], Rater] | None = None
AT_ONCE = threading.BoundedSemaphore(4)
KEEP_FROM = 0.0
UNSURE = 1e-4
