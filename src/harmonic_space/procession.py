"""Procession from one collection to another (§3).

All comparisons use absolute coordinates in a shared prime basis and
exclude unsounded ghost tones. Casting to ordinal position would discard
the location of each collection.
"""

from __future__ import annotations

# Thin wrapper over NumPy-based core functions; see core.py for the rationale.
# mypy: disable-error-code="assignment, operator, index, arg-type, return-value, union-attr"
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import core
from .collection import Collection

# Motion types (structural — named by the containment relation of the target's
# virtual root to the source's).
STATIC = "static"
CONTAINED = "contained"
CONTAINING = "containing"
AMBIGUOUS = "ambiguous"


def _check_frame(source: Collection, target: Collection) -> None:
    if (not np.array_equal(source.primes, target.primes)
            or source.origin_hz != target.origin_hz):
        raise ValueError("Use the same ordered prime basis and origin frequency for both collections")


def motion(source: Collection, target: Collection) -> str:
    """Classify motion by virtual-root displacement (paper §3.1)."""
    _check_frame(source, target)
    a, b = source.virtual_root, target.virtual_root
    if np.array_equal(a, b):
        return STATIC
    rel = core.containment_relationship(a, b)
    # containment_relationship(A, B): 1 if A contains B, 2 if B contains A, 0 none
    return {1: CONTAINED, 2: CONTAINING, 0: AMBIGUOUS}[rel]


def displacement(source: Collection, target: Collection) -> np.ndarray:
    """Per-prime displacement of the virtual root from ``source`` to ``target``."""
    _check_frame(source, target)
    return target.virtual_root - source.virtual_root


def shared_tones(source: Collection, target: Collection) -> np.ndarray:
    """Absolute coordinates of tones sounding in both collections (§3.2)."""
    _check_frame(source, target)
    shared = set(map(tuple, source.sounding)) & set(map(tuple, target.sounding))
    return np.array(sorted(shared), dtype=int).reshape(-1, source.dims)


def shared_tone_proportion(source: Collection, target: Collection) -> float:
    """Number of shared tones divided by the number of distinct tones in the union (§3.2)."""
    n = len(shared_tones(source, target))
    return n / (len(source.sounding) + len(target.sounding) - n)


motion_vector = displacement
overlap = shared_tone_proportion


def step_distance(source: Collection, target: Collection) -> int:
    """Fewest lattice steps from a tone in the source to one in the target (§3.3)."""
    _check_frame(source, target)
    distances = np.abs(source.sounding[:, None, :] - target.sounding[None, :, :])
    return int(distances.sum(axis=-1).min())


def reinterpreted_tones(source: Collection, target: Collection, *,
                        entirely: bool = False) -> np.ndarray:
    """Shared tones that gain or lose a root (§3.5).

    Set entirely=True to count only tones retaining none of their former roots.
    Root identities are compared in absolute coordinates.
    """
    _check_frame(source, target)
    before, after = source.roots_by_tone, target.roots_by_tone
    shared = before.keys() & after.keys()
    if entirely:
        changed = [t for t in shared if before[t].isdisjoint(after[t])]
    else:
        changed = [t for t in shared if before[t] != after[t]]
    return np.array(sorted(changed), dtype=int).reshape(-1, source.dims)


def reinterpretation_proportion(source: Collection, target: Collection, *,
                                entirely: bool = False) -> float | None:
    """Fraction of all shared tones reinterpreted, undefined if there are none (§3.5)."""
    n = len(shared_tones(source, target))
    return len(reinterpreted_tones(source, target, entirely=entirely)) / n if n else None


@dataclass
class Transition:
    """One step from a source collection to a target collection."""

    source: Collection
    target: Collection

    @property
    def motion(self) -> str:
        return motion(self.source, self.target)

    @property
    def displacement(self) -> np.ndarray:
        return displacement(self.source, self.target)

    motion_vector = displacement

    @property
    def shared_tones(self) -> np.ndarray:
        return shared_tones(self.source, self.target)

    @property
    def shared_tone_proportion(self) -> float:
        return shared_tone_proportion(self.source, self.target)

    overlap = shared_tone_proportion

    @property
    def step_distance(self) -> int:
        return step_distance(self.source, self.target)

    @property
    def center_of_gravity_change(self) -> np.ndarray:
        """Change in the center of gravity, distinct from virtual-root displacement."""
        _check_frame(self.source, self.target)
        return self.target.center_of_gravity - self.source.center_of_gravity

    @property
    def reinterpreted_tones(self) -> np.ndarray:
        return reinterpreted_tones(self.source, self.target)

    @property
    def entirely_reinterpreted_tones(self) -> np.ndarray:
        return reinterpreted_tones(self.source, self.target, entirely=True)

    @property
    def reinterpretation_proportion(self) -> float | None:
        return reinterpretation_proportion(self.source, self.target)

    @property
    def entire_reinterpretation_proportion(self) -> float | None:
        return reinterpretation_proportion(self.source, self.target, entirely=True)


@dataclass
class Procession:
    """A succession of collections in harmonic space."""

    collections: list[Collection]

    @classmethod
    def from_piece(cls, data: dict | str | Path) -> Procession:
        """Build a Procession from a piece encoding (a dict, or a path to JSON).

        Format::

            {"primes": [3, 5, 7], "origin_hz": 261.6,
             "collections": [["1/1", "3/2", "5/4"], ["3/2", "9/8"], ...]}

        Each collection is a list of interval ratios relative to the piece's 1/1.
        ``data`` may be a dict, a path to a JSON file, or a raw JSON string.
        """
        if isinstance(data, str) and data.lstrip().startswith("{"):
            data = json.loads(data)                       # raw JSON string
        elif isinstance(data, (str, Path)):
            data = json.loads(Path(data).read_text())     # path to a JSON file
        primes = data.get("primes", (3, 5, 7))
        origin = data.get("origin_hz", 1.0)
        items = data["collections"] if "collections" in data else data["sonorities"]
        return cls([Collection.from_ratios(s, primes=primes, origin_hz=origin)
                    for s in items])

    def __len__(self) -> int:
        return len(self.collections)

    def transitions(self) -> list[Transition]:
        """The source -> target steps between successive collections."""
        return [Transition(a, b) for a, b in
                zip(self.collections[:-1], self.collections[1:], strict=True)]

    def motions(self) -> list[str]:
        """The motion type of each transition."""
        return [t.motion for t in self.transitions()]

    def series(self, attr: str | Callable[[Collection], float]) -> list:
        """A per-collection time series of a descriptor — a Collection attribute
        name (e.g. ``"mean_root_distance"``, ``"gap_size"``) or a callable."""
        fn = attr if callable(attr) else (lambda c: getattr(c, attr))
        return [fn(c) for c in self.collections]


# Earlier versions called a procession a progression.
Progression = Procession
