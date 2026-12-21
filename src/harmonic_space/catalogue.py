"""Enumeration of unique collections in harmonic space.

Generates the catalogue of unique
*branches* (single-root connected collections) of a given size — by enumerating all
connected lattice shapes and reducing them to canonical (ordinal) form.

The shape generator enumerates connected n-point lattice sets up to translation
(equivalently, fixed polycubes). As a correctness anchor, the 3-D counts match
OEIS A001931 (number of fixed 3-D polycubes): 1, 3, 15, 86, 534, 3481, ...
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .core import are_roots, ordinal_form

__all__ = [
    "connected_shapes",
    "enumerate_chords",
    "count_chords",
    "enumerate_collections",
    "enumerate_branches",
    "count_branches",
    "count_collections",
]


def connected_shapes(n: int, dims: int = 3) -> list[frozenset[tuple[int, ...]]]:
    """All connected ``n``-point lattice sets in ``dims`` dimensions, canonical
    up to translation (each set translated so its per-axis minimum is 0).

    These are the "fixed polycubes" of size ``n``; in 3-D their counts are
    OEIS A001931.
    """
    frontier: set[frozenset[tuple[int, ...]]] = {frozenset({(0,) * dims})}
    for _ in range(n - 1):
        nxt: set[frozenset[tuple[int, ...]]] = set()
        for shape in frontier:
            pts = set(shape)
            candidates = set()
            for p in pts:
                for d in range(dims):
                    for step in (-1, 1):
                        nbr = list(p)
                        nbr[d] += step
                        q = tuple(nbr)
                        if q not in pts:
                            candidates.add(q)
            for q in candidates:
                grown = pts | {q}
                mins = [min(c[i] for c in grown) for i in range(dims)]
                nxt.add(frozenset(
                    tuple(c[i] - mins[i] for i in range(dims)) for c in grown))
        frontier = nxt
    return list(frontier)


def _unique_by_ordinal(shapes: Iterator[np.ndarray]) -> list[np.ndarray]:
    seen: dict[tuple[tuple[int, ...], ...], np.ndarray] = {}
    for pts in shapes:
        canon = ordinal_form(pts)
        seen.setdefault(tuple(map(tuple, canon.tolist())), canon)
    return list(seen.values())


def enumerate_collections(n: int, dims: int = 3) -> list[np.ndarray]:
    """Unique connected collections of ``n`` tones, in ordinal position (any root count)."""
    shapes = (np.array(sorted(s)) for s in connected_shapes(n, dims))
    return _unique_by_ordinal(shapes)


def enumerate_branches(n: int, dims: int = 3) -> list[np.ndarray]:
    """Unique branches (single-root connected collections) of ``n`` tones, ordinal position."""
    def branch_shapes() -> Iterator[np.ndarray]:
        for s in connected_shapes(n, dims):
            pts = np.array(sorted(s))
            if are_roots(pts).sum() == 1:
                yield pts
    return _unique_by_ordinal(branch_shapes())


def count_branches(n: int, dims: int = 3) -> int:
    """Number of unique branches of ``n`` tones in ``dims`` dimensions."""
    return len(enumerate_branches(n, dims))


def count_collections(n: int, dims: int = 3) -> int:
    """Number of unique connected collections of ``n`` tones in ``dims`` dimensions."""
    return len(enumerate_collections(n, dims))


# Compatibility with the original catalogue API.
enumerate_chords = enumerate_collections
count_chords = count_collections
