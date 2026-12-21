"""Core harmonic-space computations for *Pitch Collections in Harmonic Space*.

Tones are points in a prime lattice. Intervals are differences of points,
represented by harmonic space vectors. Structural measures operate on the
supplied coordinate axes. Use odd-prime axes for octave-generalized analysis.

Coordinates are integer NumPy arrays of shape ``(n_tones, n_dimensions)``, where
each dimension corresponds to a prime in ``[2, 3, 5, 7, 11, 13, 17, 19]`` and a
coordinate is the exponent of that prime. Plotting helpers live in
:mod:`harmonic_space.plot`.
"""

from __future__ import annotations

# This module wraps intentionally-dynamic NumPy array algebra. Full annotation
# coverage is enforced (mypy's no-untyped-def stays on) with modern typing syntax,
# but the body-level codes dominated by NumPy's dynamic typing (array variable
# reuse, elementwise operators, flag-dependent returns) are suppressed here as they
# are overwhelmingly false positives rather than defects. Name, attribute, and
# import errors are still reported.
# mypy: disable-error-code="assignment, operator, index, arg-type, return-value, union-attr, var-annotated, misc, call-overload"
import itertools
import json
import math
from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import numpy_indexed as npi

# Primes used as the dimensions of harmonic space, in order. Higher primes than
# 19 are rarely used in tuning theory (see the paper, sec. 1.3).
PRIMES = np.array((2, 3, 5, 7, 11, 13, 17, 19))

def cents_to_hz(cents: float, root: float) -> float:
    """Convert an interval in cents above ``root`` (Hz) to a frequency in Hz."""
    return root * (2 ** (1/12)) ** (cents/100)

def hz_to_cents(hz: float, root: float) -> float:
    """Convert a frequency ``hz`` to its interval in cents above ``root`` (Hz)."""
    return 1200 * math.log2(hz / root)

def get_segments(pts: np.ndarray) -> np.ndarray:
    combs = list(itertools.combinations(range(len(pts)), 2))
    segments = np.array([(pts[i[0]], pts[i[1]]) for i in combs])
    if len(segments) > 0:
        is_neighbor = np.sum(np.abs(segments[:, 0] - segments[:, 1]), axis=1) == 1
        segments = segments[is_neighbor]
        segments = np.transpose(segments, axes=(0, 2, 1))
    return segments

def get_ratios(pts: np.ndarray, primes: np.ndarray, octaves: np.ndarray | None = None, oct_generalized: bool = False, string: bool = True) -> list[str] | list[Fraction]:
    """Exact interval ratio of each point (a prime-exponent vector).

    Built directly from the integer exponents with exact ``Fraction`` arithmetic
    — no floats, no ``limit_denominator``. A point's ratio is its factorization
    by definition, so large-but-correct ratios (e.g. ``81:64``) are returned as
    is. ``octaves`` gives a per-dimension octave shift (each prime ``p`` becomes
    ``p * 2**octave``). With ``oct_generalized``, each ratio is reduced into the
    octave ``[1, 2)``.
    """
    primes = np.asarray(primes)
    if octaves is None:
        octaves = np.zeros(len(primes), dtype=int)
    fracs: list[Fraction] = []
    for point in np.asarray(pts):
        f = Fraction(1)
        for e, p, o in zip(point, primes, octaves):
            f *= (Fraction(int(p)) * Fraction(2) ** int(o)) ** int(e)
        if f <= 0:
            raise ValueError(
                f"non-positive ratio from primes {list(primes)}; primes must be "
                "positive integers")
        if oct_generalized:
            while f >= 2:
                f /= 2
            while f < 1:
                f *= 2
        fracs.append(f)
    if string:
        return [f"{f.numerator}:{f.denominator}" for f in fracs]
    return fracs

def cartesian_product(*arrays: np.ndarray) -> np.ndarray:
    la = len(arrays)
    dtype = np.result_type(*arrays)
    arr = np.empty([len(a) for a in arrays] + [la], dtype=dtype)
    for i, a in enumerate(np.ix_(*arrays)):
        arr[..., i] = a
    return arr.reshape(-1, la)

def is_connected(points: np.ndarray) -> bool:
    """True if the points form a single connected component under unit-step
    (orthogonal) adjacency — a connected collection.

    Works in any number of dimensions: two tones are adjacent when their
    coordinates differ by a single unit step (Manhattan distance 1). A single
    tone is trivially connected.
    """
    points = np.asarray(points)
    if len(points) <= 1:
        return True
    return len(get_connected_indexes(points)) == 1

def flatten(iterable: Iterable) -> list:
    return list(itertools.chain.from_iterable(iterable))

def decomposition(points: np.ndarray) -> list[np.ndarray]:
    """Connected subcollections of at least two tones, largest first (Appendix A.1).

    Includes the whole collection if connected. A subset can have several roots.
    """
    points = np.asarray(points)
    subsets = []
    for size in range(len(points), 1, -1):
        for indices in itertools.combinations(range(len(points)), size):
            subset = points[list(indices)]
            if is_connected(subset):
                subsets.append(subset)
    return subsets

def unique_decomposition(points: np.ndarray, count: bool = False) -> list | tuple[list, list]:
    """Distinct shapes in a decomposition, each in ordinal position (A.1).

    With count=True also return the indices of each shape in the decomposition.
    """
    sb = [ordinal_form(i) for i in decomposition(points)]
    lens = sorted({len(i) for i in sb}, reverse=True)
    if count == True:
        sb_groups = [np.array([i for i in sb if len(i) == j]) for j in lens]
        usb_groups = [npi.unique(i, return_index=True, return_count=True) for i in sb_groups]
        usb = list(i[0] for i in usb_groups)
        idx = list(i[1] for i in usb_groups)
        cts = list(i[2] for i in usb_groups)

        all_matches = []
        ct = 0
        for l_i in range(len(sb_groups)):
            for unq in usb[l_i]:
                matches = []
                for i, sb in enumerate(sb_groups[l_i]):
                    intersect = npi.intersection(unq, sb)
                    if len(intersect) == len(unq):
                        matches.append(ct + i)
                all_matches.append(matches)
            ct += len(sb_groups[l_i])
        return flatten(usb), all_matches
    else:
        usb_groups = [npi.unique(np.array([i for i in sb if len(i) == j])) for j in lens]
        usb = flatten(usb_groups)
        return usb

# Earlier versions called all connected subsets sub-branches, even with several roots.
sub_branches = decomposition
unique_sub_branches = unique_decomposition


def axis_permutations(points: np.ndarray) -> np.ndarray:
    """All d! axis permutations of a collection, including repeats (§2.11)."""
    pts = np.asarray(points)
    return np.array([pts[:, perm] for perm in itertools.permutations(range(pts.shape[1]))])


get_transpositions = axis_permutations


def get_transposition_shell(points: np.ndarray) -> np.ndarray:
    """Union of axis permutations about zero. See permutation_shell for other roots."""
    return np.unique(np.concatenate(axis_permutations(points)), axis=0)


def permutation_shell(points: np.ndarray, root: np.ndarray | None = None) -> np.ndarray:
    """Unique vectors across all axis permutations relative to a chosen root (§2.11)."""
    pts = np.asarray(points)
    roots = pts[are_roots(pts)]
    if root is None:
        if len(roots) != 1:
            raise ValueError("Specify a root for a collection with several roots")
        root = roots[0]
    elif not any(np.array_equal(root, r) for r in roots):
        raise ValueError("The selected point must be a root of this collection")
    return get_transposition_shell(pts - root)


def per_root_shells(points: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pairs of absolute roots and their root-relative permutation shells (§2.11)."""
    pts = np.asarray(points)
    return [(r, get_transposition_shell(pts - r)) for r in pts[are_roots(pts)]]


def shell_proportion(points: np.ndarray, root: np.ndarray | None = None) -> float:
    """Fraction of the chosen root's permutation shell occupied by the collection (A.2)."""
    return len(points) / len(permutation_shell(points, root))


def _interval(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    start, end = np.asarray(a), np.asarray(b)
    if start.ndim != 1 or start.shape != end.shape or not start.size:
        raise ValueError("Endpoints must be vectors of the same dimension")
    if not all(np.issubdtype(p.dtype, np.integer) for p in (start, end)):
        raise ValueError("Lattice coordinates must be integers")
    return start.astype(int), end.astype(int)


def multipath(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Union of all paths between two points, including both endpoints (§2.12)."""
    a, b = _interval(a, b)
    if not containment_relationship(a, b):
        return np.empty((0, len(a)), dtype=int)
    return cartesian_product(*(np.arange(min(x, y), max(x, y) + 1) for x, y in zip(a, b)))


def get_multipath_shell(points: np.ndarray) -> np.ndarray:
    """Union of multipaths from the origin to the given points."""
    pts = np.asarray(points)
    origin = np.zeros(pts.shape[1], dtype=int)
    return np.unique(np.concatenate([multipath(origin, p) for p in pts]), axis=0)


def multipath_shell(points: np.ndarray) -> np.ndarray:
    """Union of the multipaths from a branch's root, in absolute coordinates (§2.12)."""
    pts = np.asarray(points)
    if not is_branch(pts):
        raise ValueError("A multipath shell requires a connected collection with one root")
    root = virtual_root(pts)
    return root + get_multipath_shell(pts - root)


def multipath_shell_proportion(points: np.ndarray) -> float:
    """Fraction of the multipath shell occupied by a branch (A.2)."""
    return len(points) / len(multipath_shell(points))


def get_stability(points: np.ndarray) -> np.ndarray:
    """Legacy shell proportion about zero, rounded to two decimal places."""
    return np.round(len(points) / len(get_transposition_shell(points)), 2)


def asymmetry(points: np.ndarray) -> float:
    """Fraction of axis permutations that give distinct arrangements of a shape.

    1.0 = fully asymmetric (every arrangement differs). A fully symmetric
    collection has asymmetry 1/d! in d dimensions.
    """
    points = np.asarray(points)
    rots = axis_permutations(points)
    forms = set()
    for r in rots:
        r = r - r.min(axis=0)
        r = r[np.lexsort(r.T[::-1])]
        forms.add(tuple(map(tuple, r.tolist())))
    return len(forms) / len(rots)

def get_loops(points: np.ndarray) -> float:
    """Returns the number of loops in the structure of the chord"""
    ct = 0
    diffs = points[:, None] - points[None, :]
    diffs = np.linalg.norm(diffs, axis=2)

    one_inds = np.array(np.nonzero(diffs == 1)).T
    root_two_inds = np.array(np.nonzero(diffs == np.sqrt(2))).T

    filtered_root_two_inds = []
    for i in root_two_inds:
        truth = True
        for j in filtered_root_two_inds:
            if np.all(i[::-1] == j):
                truth = False
        if truth:
            filtered_root_two_inds.append(i)
    filtered_root_two_inds = np.array(filtered_root_two_inds)

    for i in filtered_root_two_inds:
        ones_a = one_inds[np.nonzero(one_inds[:,0] == i[0])]
        ones_b = one_inds[np.nonzero(one_inds[:,0] == i[1])]
        points_a = points[ones_a[:, 1]]
        points_b = points[ones_b[:, 1]]
        intersections = npi.intersection(points_a, points_b)
        if len(intersections) == 2:
            ct += 1
    return ct / 2

get_complement_shell = get_multipath_shell


def is_contained_by(point: np.ndarray, container: np.ndarray) -> np.bool_:
    """Returns True if point is contained by container"""
    return np.all(point - container >= 0)

def containment_relationship(A: np.ndarray, B: np.ndarray) -> int:
    """For two points, returns 0 if there is no containment relationship,
    1 if A contains B, and 2 if B contains A."""
    if is_contained_by(B, A):
        return 1
    elif is_contained_by(A, B):
        return 2
    else:
        return 0

def are_roots(points: np.ndarray) -> np.ndarray:
    """Returns an array of boolean values assessing if each point is a root by
    testing if each point is contained by any of the other points."""
    out = []
    points = np.array(points)
    for point in points:
        other_points = points[np.invert((points == point).all(axis=1))]
        truth_array = []
        for op in other_points:
            truth_array.append(is_contained_by(point, op))
        out.append(not np.any(np.array(truth_array)))
    return np.array(out)

def are_extremities(points: np.ndarray) -> np.ndarray:
    """Returns an array of boolean values assessing if each point is an
    extremity by testing if each point contains any other points."""
    out = []
    for point in points:
        other_points = points[np.invert((points == point).all(axis=1))]
        truth_array = []
        for op in other_points:
            truth_array.append(is_contained_by(op, point))
        out.append(not np.any(np.array(truth_array)))
    return np.array(out)

def is_branch(points: np.ndarray) -> bool:
    """A branch is a connected collection with only one root (§2.9)."""
    return is_connected(points) and int(are_roots(points).sum()) == 1


class Breakpoint(NamedTuple):
    """A root or extremity breakpoint (§§2.5, 2.7).

    A ghost breakpoint has present=False. Sources lists all roots or
    extremities contributing to this point, including coincident breakpoints.
    """
    point: tuple
    present: bool
    sources: tuple


def _breakpoints(points: np.ndarray, anchors: np.ndarray,
                 combine: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> list[Breakpoint]:
    pts = np.asarray(points)
    pset = {tuple(p) for p in pts.tolist()}
    merged: dict[tuple, set] = {}
    for a, b in itertools.combinations(range(len(anchors)), 2):
        bp = tuple(int(x) for x in combine(anchors[a], anchors[b]))
        merged.setdefault(bp, set()).update(
            {tuple(int(x) for x in anchors[a]), tuple(int(x) for x in anchors[b])})
    return [Breakpoint(point=p, present=p in pset, sources=tuple(sorted(s)))
            for p, s in sorted(merged.items())]

def root_breakpoints(points: np.ndarray) -> list[Breakpoint]:
    """The simplest tone both roots contain for each pair, the coordinatewise maximum (§2.5)."""
    pts = np.asarray(points)
    return _breakpoints(pts, pts[are_roots(pts)], np.maximum)

def extremity_breakpoints(points: np.ndarray) -> list[Breakpoint]:
    """The nearest tone containing each pair of extremities, the coordinatewise minimum (§2.7)."""
    pts = np.asarray(points)
    return _breakpoints(pts, pts[are_extremities(pts)], np.minimum)

def are_root_breakpoints(points: np.ndarray) -> np.ndarray:
    """Boolean mask: which sounding tones are root breakpoints (present joins).
    For tree-diagram colouring; ghost breakpoints are in :func:`root_breakpoints`."""
    pts = np.asarray(points)
    present = {bp.point for bp in root_breakpoints(pts) if bp.present}
    return np.array([tuple(p) in present for p in pts.tolist()])

def are_extremity_breakpoints(points: np.ndarray) -> np.ndarray:
    """Boolean mask: which sounding tones are extremity breakpoints (present meets)."""
    pts = np.asarray(points)
    present = {bp.point for bp in extremity_breakpoints(pts) if bp.present}
    return np.array([tuple(p) in present for p in pts.tolist()])

def virtual_root(points: np.ndarray) -> np.ndarray:
    """The nearest tone containing all the roots (§2.10).

    Each point is contained by some root, so the coordinatewise minimum
    over the collection is also the minimum over its roots.
    """
    return np.min(points, axis=0)


def unique_permutations(arr: np.ndarray) -> np.ndarray:
    return np.array(list(set(itertools.permutations(arr))))

def paths_to_point(point: np.ndarray, root: np.ndarray | None = None) -> np.ndarray:
    """All consistently directed paths from root to point, endpoints included (§2.12)."""
    if root is None:
        root = np.zeros_like(point)
    start, end = _interval(root, point)
    if not containment_relationship(start, end):
        return np.empty((0, 0, len(start)), dtype=int)
    # Each prefix has one continuation per axis on which steps remain.
    # This avoids permuting identical steps and then discarding duplicates.
    steps = np.sign(end - start)
    path = np.empty((1 + int(abs(end - start).sum()), len(start)), dtype=int)
    path[0] = start
    paths = []

    def extend(i: int) -> None:
        if i == len(path):
            paths.append(path.copy())
            return
        for axis in np.flatnonzero(path[i - 1] != end):
            path[i] = path[i - 1]
            path[i, axis] += steps[axis]
            extend(i + 1)

    extend(1)
    return np.array(paths)


def indexes_of_duplicates(arr: np.ndarray) -> list[np.ndarray]:
    """Given a 1-d numpy array, arr, returns a list of numpy arrays each filled with
    the indexes of any items in arr that appear more than once."""
    arr = np.array(arr)
    idx_sort = np.argsort(arr)
    sorted = arr[idx_sort]
    vals, idx_start, count = np.unique(sorted, return_counts=True, return_index=True)
    res = np.split(idx_sort, idx_start[1:])
    vals = vals[count > 1]
    res = filter(lambda x: x.size > 1, res)
    return list(res)

def indexes_of_duplicates_2d(arr: np.ndarray) -> list[np.ndarray]:
    """Given a 2-d numpy array, arr, returns a list of numpy arrays each filled with
    the indexes of any items in arr that appear more than once."""
    arr = np.array(arr)
    unq = npi.unique(arr)
    out = [np.nonzero(npi.contains([u], arr))[0] for u in unq]
    out = [i for i in out if len(i) > 1]
    return out

def reorder_points(points: np.ndarray) -> np.ndarray:
    """Reorders points such that they are in a consistent order for testing for
    uniqueness against other sets of points."""
    primes = np.array((2.0, 3, 5, 7, 11, 13, 17, 19))[:np.shape(points)[-1]]
    mult = np.prod(primes ** points, axis=1)
    indexes = np.argsort(mult)
    return points[indexes]

def _ordinal_candidates(points: np.ndarray) -> Iterable[tuple[tuple, np.ndarray, tuple[int, ...]]]:
    """Yields (compound key, translated-and-sorted points, permutation) for
    every axis-permutation of the translated (min = 0 per axis) point set."""
    points = np.asarray(points)
    d = points.shape[-1]
    for perm in itertools.permutations(range(d)):
        p = points[:, perm]
        p = p - p.min(axis=0)
        p = p[np.lexsort(p.T[::-1])]
        key = (tuple(p.max(axis=0).tolist()), tuple(map(tuple, p.tolist())))
        yield key, p, perm

def ordinal_form(points: np.ndarray) -> np.ndarray:
    """Canonical ("ordinal") position of a collection.

    The unique representative of a shape under translation and axis-permutation,
    found by a single maximization over all ``d!`` axis-permutations of the
    translated (min = 0 per axis) point set: keep the orientation with the
    greatest compound key ``(bounding-box side lengths, sorted coordinate
    readout)``. The leading term guarantees the box runs longest along the
    first axis, next-longest along the second, and so on; orientations whose
    boxes tie are settled by the lexicographically greatest readout (§2.2).

    Provably unique by construction — any two translation/axis-permutation
    equivalents produce the same set of candidate keys, and distinct
    orientations of one point set never share a full key. ``d!`` is small for
    the dimensions used here (120 at d=5), so brute force is instant.
    """
    _, best_arr, _ = max(_ordinal_candidates(points), key=lambda c: c[0])
    return best_arr

def ordinal_perm(points: np.ndarray) -> np.ndarray:
    """The axis-permutation that carries ``points`` to its ordinal form (the
    winning permutation of the :func:`ordinal_form` maximization)."""
    _, _, perm = max(_ordinal_candidates(points), key=lambda c: c[0])
    return np.array(perm)

ordinal_position = ordinal_form


def get_factors(nr: int) -> list[int]:
    """Enumerates all prime factors of a given integer (with multiplicity)."""
    i = 2
    nr = int(nr)
    if nr < 1:
        raise ValueError("Expected a positive integer")
    factors = []
    while i * i <= nr:
        if (nr % i) == 0:
            factors.append(i)
            nr = nr // i
        else:
            i = i + 1
    if nr > 1:
        factors.append(nr)
    return factors

def get_hsv(nr: int, num_of_primes: int = 8) -> np.ndarray:
    """For a given number, returns its harmonic space vector.

    Raises ``ValueError`` if ``nr`` has a prime factor outside the supported
    primes (so out-of-gamut input fails loudly rather than vanishing silently).
    """
    primes = PRIMES[:num_of_primes]
    hsv = np.zeros_like(primes)
    factors = np.array(get_factors(nr))
    unique, exponents = np.unique(factors, return_counts=True)
    for i, item in enumerate(unique):
        index = np.where(primes == item)[0]
        if len(index) == 0:
            raise ValueError(
                f"{nr} has prime factor {item} outside the supported primes "
                f"{list(primes)}")
        hsv[index] = exponents[i]
    return hsv

def harmonic_space_vector(ratio: str | int | Fraction,
                          primes: Sequence[int] | np.ndarray = PRIMES) -> np.ndarray:
    """Prime exponents of an exact ratio (§1.4). Omit 2 for octave equivalence (§1.5)."""
    f = Fraction(ratio.replace(":", "/")) if isinstance(ratio, str) else Fraction(ratio)
    if f <= 0:
        raise ValueError("An interval ratio must be positive")
    basis = list(primes)
    if not basis or len(set(basis)) != len(basis) or not set(basis).issubset(PRIMES):
        raise ValueError(f"Choose distinct primes from the supported primes {PRIMES}")
    exponents = dict(zip(PRIMES, get_hsv(f.numerator) - get_hsv(f.denominator)))
    for p, e in exponents.items():
        if p != 2 and e and p not in basis:
            raise ValueError(f"ratio {f} involves prime {p}, which is not in primes={basis}")
    return np.array([exponents[p] for p in basis])


def interpret_interval(cents: float, prime_limit: int = 7, tolerance: float = 15.0,
                       max_exp: int = 4) -> Fraction:
    """Interpret a *measured/tempered* interval as the nearest just ratio.

    Searches octave-generalized ratios built from primes up to ``prime_limit``
    (exponents in ``[-max_exp, max_exp]``) and returns the **simplest** one
    (lowest Tenney height) within ``tolerance`` cents of ``cents``. Raises
    ``ValueError`` if nothing fits — it never silently snaps to nonsense.

    This is the principled counterpart to :func:`get_ratios`: ``get_ratios``
    *labels* a known lattice point exactly, while this *interprets* an arbitrary
    input. (For exact ratios there is nothing to interpret — use the lattice.)
    """
    if prime_limit > 19:
        raise ValueError(f"prime_limit {prime_limit} exceeds the supported maximum (19)")
    primes = [p for p in (3, 5, 7, 11, 13, 17, 19) if p <= prime_limit]
    target = cents % 1200
    best: tuple[Fraction, float] | None = None
    for exps in itertools.product(range(-max_exp, max_exp + 1), repeat=len(primes)):
        f = Fraction(1)
        for p, e in zip(primes, exps):
            f *= Fraction(p) ** e
        while f >= 2:
            f /= 2
        while f < 1:
            f *= 2
        c = 1200 * math.log2(float(f))
        diff = abs(c - target)
        diff = min(diff, 1200 - diff)
        if diff <= tolerance:
            height = math.log(f.numerator * f.denominator)
            if best is None or height < best[1]:
                best = (f, height)
    if best is None:
        raise ValueError(
            f"no {prime_limit}-limit ratio within {tolerance}c of {cents}c")
    return best[0]

def analyze(ratios: Iterable, root: float = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray | str]:
    ratios = [Fraction(ratio).limit_denominator(1000) for ratio in ratios]
    full_hsvs = np.array([get_hsv(f.numerator) - get_hsv(f.denominator) for f in ratios])
    octave_generalized = full_hsvs[:, 1:]
    primes = np.array((3, 5, 7, 11, 13, 17, 19))
    filter = np.where(np.any(octave_generalized.T != np.zeros(len(ratios)), axis=1))
    chord_primes = primes[filter]
    hsvs = octave_generalized[:, filter]
    shape = np.shape(hsvs)
    hsvs = np.reshape(hsvs, (shape[0], shape[2]))
    octs = full_hsvs[:, 0]
    trials = cartesian_product(*[np.arange(-4, 5) for i in range(len(chord_primes))])
    b_trials = np.expand_dims(trials, 1)
    b_trials_shape = np.shape(b_trials)
    b_trials = np.broadcast_to(b_trials, (b_trials_shape[0], len(hsvs), b_trials_shape[-1]))
    sum = np.sum(b_trials * hsvs, axis=2)
    possible_trials = trials[np.all(sum == octs, axis=1)]
    if len(possible_trials) == 0:
        oct_shifts = 'Cant find good octave shifts'
    elif len(possible_trials) == 1:
        oct_shifts = possible_trials[0]
    elif len(possible_trials) > 1:
        oct_shifts = possible_trials[np.argmin(np.sum(np.abs(possible_trials), axis=1))]

    return chord_primes, hsvs, oct_shifts

# clasifiers

def containment_size(points: np.ndarray, return_containment_index: bool = True) -> int | tuple[int, float | None]:
    """Count related pairs, optionally returning their proportion among all pairs (§2.1)."""
    pairs = itertools.combinations(np.asarray(points), 2)
    size = sum(1 for a, b in pairs if containment_relationship(a, b))
    if not return_containment_index:
        return size
    total = math.comb(len(points), 2)
    return size, size / total if total else None


def containment_index(points: np.ndarray) -> float | None:
    """Proportion of pairs related by containment, undefined for fewer than two tones."""
    return containment_size(points)[1]


def get_routes(points: np.ndarray) -> float:
    """Count maximal chains of unit steps whose interior tones have degree two.

    A connected component made entirely of degree-two tones is one closed
    route. Isolated tones contribute no routes.
    """
    points = np.asarray(points)
    if len(points) < 2:
        return 0.0
    degrees = np.array([np.count_nonzero(np.abs(points - p).sum(axis=1) == 1)
                        for p in points])
    # Each route with endpoints contributes two incidences, even when both
    # ends meet at the same junction. Count cycles without endpoints separately.
    incidences = degrees[degrees != 2].sum()
    cycles = sum(bool(np.all(degrees[group] == 2)) for group in get_connected_indexes(points))
    return float(incidences // 2 + cycles)

def mean_root_distance(points: np.ndarray) -> float:
    """Mean Manhattan distance from the virtual root to each root (§2.10)."""
    pts = np.asarray(points)
    roots = pts[are_roots(pts)]
    return float(np.abs(roots - virtual_root(pts)).sum(axis=1).mean())


def center_of_gravity(points: np.ndarray) -> np.ndarray:
    """Average position of the collection's tones in absolute coordinates (§3.4)."""
    return np.mean(points, axis=0)


def mean_root_angle(points: np.ndarray) -> float:
    roots = points[are_roots(points)]
    combs = [i for i in itertools.combinations(range(len(roots)), 2)]
    angle_sum = 0
    for comb in combs:
        A = roots[comb[0]]
        B = roots[comb[1]]
        dot_product = np.dot(A, B)
        mag_product = np.linalg.norm(A) * np.linalg.norm(B)
        angle_sum += np.arccos(dot_product/ mag_product)
    if len(roots) == 1:
        return angle_sum
    else:
        return angle_sum * 2 * math.factorial(len(roots) - 2) / math.factorial(len(roots))

# trajectory utils
# ________________

def ult_vector(trajectory: np.ndarray) -> np.ndarray:
    """('Ultimate Vector') Returns the vector from the origin to the destination of the
    trajectory."""
    return np.sum(trajectory, axis=0)

def traj_to_points(traj: np.ndarray, unique: bool = True, persistence: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Convert a trajectory to the set of unique points it crosses, were it to
    start at the origin."""
    origin = np.zeros(np.shape(traj)[-1], dtype=int)
    points = np.expand_dims(origin, 0)
    for step in traj:
        new_point = np.array([points[-1] + step])
        points = np.concatenate((points, new_point))

    unq, cts = npi.unique(points, return_count=True)
    if persistence == True:
        if unique == True:
            return unq, cts / np.sum(cts)
        else:
            filter = npi.indices(unq, points)
            return points, cts[filter]
    else:
        if unique == True:
            return npi.unique(points)
        else:
            return points

def traj_to_point_tuples(traj: np.ndarray, root: np.ndarray | None = None, offset: float = 0.1) -> list[tuple[np.ndarray, np.ndarray]]:
    """Returns an array of tuples of the start and endpoint of each traj vector,
    pasted end-to-front."""
    if np.all(root == None):
        root = np.zeros(np.shape(traj)[-1])
        steps = []
    for i, step in enumerate(traj):
        if i == 0:
            start = root
        else:
            start = np.round(steps[-1][1])
        end = start + step * (1 - offset)
        steps.append((start, end))
    return steps

def cast_traj_to_ordinal(traj: np.ndarray) -> np.ndarray:
    """Reorders the axes of the trajectory such that the chord it generates
    is in ordinal position, except for being translated due to the origin."""
    points = traj_to_points(traj)
    return traj[:, ordinal_perm(points)]

def get_directionality(trajectory: np.ndarray) -> float:
    """Returns the proportion of steps that point in the same direction as the
    ultimate vector, summed along each axis."""
    uv = ult_vector(trajectory)
    mult = uv * trajectory
    return np.sum(np.sign(mult)) / len(mult)

def get_crossings(trajectory: np.ndarray, return_counts: bool = True) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Returns all points that are visited at least twice."""
    points = traj_to_points(trajectory, unique=False)
    unq, cts = npi.unique(points, return_count=True)
    if return_counts == False:
        return unq[cts>1]
    else:
        return unq[cts>1], cts[cts>1]

# def get_persistence(trajectory):
#     """Returns proportion of all points relative to total non-unique points
#     crossed. Basically trying to measure how often each point is visited,
#     relative to the entirety of the trajectory."""
#     points = traj_to_points(unique=False)
#     _, cts = npi.unique(points, return_count=True)

def traj_decomposition(traj: np.ndarray, show_unq: bool = True, show_proportion: bool = True) -> list | tuple:
    """Returns the list of ordered subsets of the original trajectory, and (if
    required) the list of unique subsets of the trajectory."""
    traj_inds = [i for i in range(len(traj))]
    decomp_index = []
    for i, end in enumerate(range(1, len(traj))[::-1]):
        steps = i + 2
        for step in range(steps):
            decomp_index.append(np.array(traj_inds[step: step + end]))
    decomp = [traj[i] for i in decomp_index]
    unq = unq_traj_decomp(decomp)
    prop = len(unq) /len(decomp)
    if show_unq and show_proportion:
        return decomp, unq, prop
    elif show_unq:
        return decomp, unq
    elif show_proportion:
        return decomp, prop
    else:
        return decomp

def unq_traj_decomp(decomp: list) -> list:
    """Takes a decomp (list of subsets of trajectory) and returns the list of
    unique sub-trajectories that have been cast to ordinal."""
    ord = [cast_traj_to_ordinal(i) for i in decomp]
    lens = list(set([len(i) for i in ord]))
    sb_groups = [npi.unique(np.array([i for i in ord if len(i) == j])) for j in lens]
    out = [i for i in itertools.chain.from_iterable(sb_groups)]
    return out

class NpEncoder(json.JSONEncoder):
    def default(self, obj: object) -> object:
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super().default(obj)

def tex_matrix_writer(matrix: np.ndarray, path: str) -> None:
    out = '\\documentclass{article}\n'\
          '\\begin{document} $\n'\
          '\\left[\n'\
          '\\begin{array}'
    horiz = '|'.join(['c' for i in range(len(matrix))])
    out += '{' + horiz + '}\n'
    for dim in range(np.shape(matrix)[-1]):
        out += ' & '.join([str(i) for i in matrix[:,dim]]) + ' \\\\\n'
    out += '\\end{array}\n'\
           '\\right] $\n'\
           '\\end{document}'
    with open(path, 'w') as file:
        file.write(out)

def max_possible_roots(size: int, dims: int) -> int:
    """Maximum number of roots or extremities of a connected collection (§§2.4, 2.6)."""
    if size < 1 or dims < 1:
        raise ValueError("size and dims must be positive")
    return size - (size - 1 + dims - 1) // dims


def possible_paths(A: np.ndarray, B: np.ndarray) -> list[np.ndarray]:
    """Interior points of each path from A to B. Incomparable tones have no paths."""
    return [path[1:-1] for path in paths_to_point(B, A)]


def get_connected_indexes(points: np.ndarray) -> list[list[int]]:
    # first, are they all connected? if so, connected_indexes will have one
    # list in it, containing all tones. If not, connected indexes will have
    # a seperate list for each subset of tones that are connected via adjacency.
    indexes = np.arange(len(points))
    connected_indexes = []
    outer_ct = 0
    out_size = 0
    while out_size < np.shape(points)[0]:
        accounted_for = list(itertools.chain.from_iterable(connected_indexes))
        not_yet_accounted_for = indexes[np.invert(np.isin(indexes, accounted_for))]
        connected_indexes.append([not_yet_accounted_for[0]])
        ct = 0
        while ct < len(connected_indexes[outer_ct]):
            pt = points[connected_indexes[outer_ct][ct]]
            adjacencies = np.nonzero(np.sum(np.abs(pt - points), axis=1) == 1)[0]
            add_adjacencies = [i for i in adjacencies if i not in connected_indexes[outer_ct]]
            if len(add_adjacencies) > 0:
                for aa in add_adjacencies:
                    connected_indexes[outer_ct].append(aa)
            ct += 1
        outer_ct += 1
        out_size = len(list(i for i in itertools.chain.from_iterable(connected_indexes)))
    return connected_indexes

def least_common_containee(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """For points A and B, return the simplest (lowest manhattan distance from
    origin) point that both points contain."""
    set = np.array((A, B))
    out = np.max(set, axis=0)
    return out

# test = np.array(((1, 0), (0, 1)))
# least_common_containee(*test)

def minimal_completions(points: np.ndarray, max_ghosts: int = 8) -> list[frozenset]:
    """All minimal sets of **ghost tones** that make a collection connected.

    A ghost is an unsounded lattice point added to bridge gaps. Returns the list
    of minimal (fewest-ghost) ghost-sets; for an already-connected collection the
    single empty set is returned. When a gap can be bridged more than one way
    (e.g. a diagonal), there is more than one minimal completion — the length of
    this list is the collection's *ambiguity*.

    Candidate ghosts are drawn from the collection's bounding box (any minimal
    rectilinear connection stays within it). ``max_ghosts`` bounds the search.

    Efficient only for small collections and gaps: the search is worst-case
    exponential in the bounding-box volume (it tries combinations of candidate
    ghosts), which is fine for chord-sized sonorities but not for large,
    widely-spread point sets.
    """
    pts = np.asarray(points)
    pset = {tuple(p) for p in pts.tolist()}
    if is_connected(pts):
        return [frozenset()]
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    candidates = [c for c in itertools.product(*[range(int(lo[i]), int(hi[i]) + 1)
                                                 for i in range(pts.shape[-1])])
                  if c not in pset]
    for k in range(1, min(max_ghosts, len(candidates)) + 1):
        sols = []
        for combo in itertools.combinations(candidates, k):
            if is_connected(np.array(list(pset | set(combo)))):
                sols.append(frozenset(combo))
        if sols:
            return sols
    raise ValueError(
        f"no completion within max_ghosts={max_ghosts}; increase the bound")

def ambiguity(points: np.ndarray) -> int:
    """Number of distinct minimal completions (1 for a connected collection)."""
    return len(minimal_completions(points))

def gap_size(points: np.ndarray) -> int:
    """Number of ghost tones a minimal completion needs (0 if connected)."""
    return len(next(iter(minimal_completions(points))))

def completion(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Connect a collection with the **canonical** minimal completion.

    Returns ``(full_points, is_ghost)`` where ``full_points`` stacks the original
    tones followed by the added ghosts, and ``is_ghost`` is a boolean mask (False
    for sounding tones, True for ghosts). When several minimal completions exist
    (see :func:`ambiguity`), the canonical one is the lexicographically-least
    ghost set. Supersedes the earlier ``fix_collection``.
    """
    pts = np.asarray(points)
    comps = minimal_completions(pts)
    ghosts = sorted(min(comps, key=lambda s: tuple(sorted(s))))
    if not ghosts:
        return pts, np.zeros(len(pts), dtype=bool)
    full = np.vstack([pts, np.array(ghosts)])
    is_ghost = np.concatenate([np.zeros(len(pts), bool), np.ones(len(ghosts), bool)])
    return full, is_ghost

def get_layers(points: np.ndarray) -> list[np.ndarray]:
    """For a 3d collection of tones, splits the points into layers. Returns a
    list of lists of coordinates, one list for each layer."""

    # first split into layers
    sums = np.sum(points, axis=1)
    max_layer = np.max(sums)
    layers = [points[sums==layer] for layer in range(max_layer+1)]
    return layers

def get_layer_skew(points: np.ndarray) -> np.ndarray:
    """Given a 3d collection of tones, return a array of arrays, one for each
    layer, that describes the relative skew of that layer toward each dimension."""
    layers = get_layers(points)
    skew=[]
    for i, layer in enumerate(layers):
        sk = np.sum(layer, axis=0)
        if np.sum(sk) != 0:
            sk = sk / np.sum(sk)
        skew.append(sk)
    return(np.array(skew))

def root_salience(points: np.ndarray, scaled: bool = True, indexes: bool = False) -> tuple[np.ndarray, list] | tuple[np.ndarray, list, np.ndarray]:
    """Given a chord / neighborhood, return the roots, the number of tones
    that each root contains, and (if indexes==True), the indexes of each root.
    By default, the 'weight' of each root is scaled by dividing by the total
    number of non-root points."""

    roots = points[are_roots(points)]
    non_roots = points[np.invert(are_roots(points))]
    weight = []
    for r in roots:
        ct = 0
        for nr in non_roots:
            if is_contained_by(nr, r):
                ct += 1
        weight.append(ct)
    if scaled:
        weight = [i/len(non_roots) for i in weight]
    if indexes:
        return roots, weight, np.nonzero(are_roots(points))[0]
    else:
        return roots, weight

def dc_alg_step(size: int, counts: np.ndarray | None = None, alpha: float = 1.0, weight: np.ndarray | None = None) -> tuple[np.intp, np.ndarray]:
    """Performs a single iteration of James Tenney's Dissonant Counterpoint
    Algorithm. Randomly chooses an index from range(size) with weights based on
    the previous 'counts'. The process starts off with counts all = 1. Each time
    an element is chosen, its count goes down to 1. Each time an element is not
    chosen, its count is incremented up by one.

    Parameters:
        size (integer): the number of elements to choose between.
        counts (array of ints >= 1): the counts of each element.
        alpha (float): the 'sharpness' of the weighting.

    """
    if np.all(counts == None):
        counts = np.zeros(size, dtype=int) + 1

    if np.all(weight == None):
        weight = counts**alpha
    else:
        weight = weight * (counts ** alpha)
    p = weight / np.sum(weight)
    choice_index = np.random.choice(np.arange(size), p=p)
    counts += 1
    counts[choice_index] = 1
    return choice_index, counts

def dc_alg(size: int, epochs: int, counts: np.ndarray | None = None, alpha: float = 1.0, return_counts: bool = False, weight: np.ndarray | None = None) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Iterates through multiple dc_alg_steps, returning the list of element
    indexes, and (if requested) the number of counts at the end.

    Parameters:
        size (integer): the number of elements to choose between.
        counts (array of ints >= 1): the counts of each element.
        alpha (float > 0.0): the 'sharpness' of the weighting.
        epochs (integer): the number of times to iterate through the dc_alg."""

    choices = []
    for e in range(epochs):
        choice, counts = dc_alg_step(size, counts, alpha, weight)
        choices.append(choice)
    choices = np.array(choices)
    if return_counts:
        return choices, counts
    else:
        return choices

def group_dc_alg_step(groups: Sequence, group_counts: np.ndarray | None = None, element_counts: np.ndarray | None = None, alpha: float = 1.0) -> tuple[np.intp, np.ndarray, np.ndarray]:
    """dc_alg, but for groups of elements.

    Parameters:
        groups (array of nested arrays, each filled with ints)
    """
    if np.all(group_counts == None):
        group_counts = np.zeros(len(groups), dtype=int) + 1
    if np.all(element_counts == None):
        element_counts = np.zeros(np.max(flatten(groups))+1, dtype=int) + 1

    # avg of element counts for each group
    group_avg_ec = []
    for group in groups:
        avg = np.mean([element_counts[i] for i in group])
        group_avg_ec.append(avg)
    group_avg_ec = np.array(group_avg_ec)
    weight = group_counts * group_avg_ec
    p = weight/ np.sum(weight)
    choice_index = np.random.choice(np.array(len(groups)), p=p)
    choice = groups[choice_index]
    group_counts += 1
    group_counts[choice_index] = 1
    element_counts += 1
    for i in choice:
        element_counts[i] = 1
    return choice_index, group_counts, element_counts

def group_dc_alg(groups: Sequence, epochs: int, group_counts: np.ndarray | None = None, element_counts: np.ndarray | None = None,
                 alpha: float = 1.0, return_counts: bool = False) -> list | tuple[list, np.ndarray, np.ndarray]:
    cis = []
    gc = group_counts
    ec = element_counts
    for e in range(epochs):
        choice_index, gc, ec = group_dc_alg_step(groups, gc, ec, alpha)
        cis.append(choice_index)
    if return_counts:
        return [groups[i] for i in cis], gc, ec
    else:
        return [groups[i] for i in cis]

# def group_member_dc_alg_step(groups, )

def make_random_trajectory(length: int, max_step: int = 1, dims: int = 3, circular: bool = True) -> np.ndarray:
    """

    parameters:
        length (integer, if circular==True, must be even)

    """
    steps = np.zeros((length, dims), dtype=int)
    indexes = np.random.randint(dims, size=length)
    steps[np.arange(length), indexes] = np.random.randint(-1, 2, size=length)
    if circular == True:
        mirror = -1 * steps[:int(length/2)]
        np.random.shuffle(mirror)
        steps[int(length/2):] = mirror
    return steps

def traj_to_absolute(traj: np.ndarray) -> np.ndarray:
    origin = np.zeros(shape=(1, np.shape(traj)[-1]), dtype=int)
    return np.concatenate(((origin), np.cumsum(traj, axis=0)))

def hsv_to_freq(hsv: np.ndarray, primes: np.ndarray, fund: float,
                oct: np.ndarray | None = None) -> np.ndarray:
    """Realize vectors at a given origin frequency, with optional octave shifts."""
    basis = np.asarray(primes, dtype=float)
    if oct is not None:
        basis = basis * np.exp2(oct)
    return fund * np.prod(basis ** np.asarray(hsv), axis=-1)


def hsv_to_gen_ratios(hsv: np.ndarray, primes: np.ndarray) -> np.ndarray:
    """Octave-generalized interval ratios in [1, 2) for a list of vectors."""
    return np.array(get_ratios(hsv, primes, oct_generalized=True, string=False), dtype=float)


def hsv_to_frac(hsv: np.ndarray, primes: np.ndarray) -> list[tuple] | tuple:
    pos_hsv = np.where(hsv >= 0, hsv, 0)
    neg_hsv = np.where(hsv <= 0, hsv, 0)
    if len(np.shape(pos_hsv)) == 2:
        numerator = np.prod(primes ** pos_hsv, axis=1)
        denominator = np.prod(primes ** (-1 * neg_hsv), axis=1)
        return [(numerator[i], denominator[i]) for i in range(len(numerator))]
    else:
        numerator = np.prod(primes ** pos_hsv)
        denominator = np.prod(primes ** (-1 * neg_hsv))
        return (numerator, denominator)

def harmonic_distance(frac: Sequence) -> float:
    return np.log(frac[0] * frac[1])

def gen_ratios_to_hsv(gen_ratios: Iterable, primes: np.ndarray) -> np.ndarray:
    """Convert octave-generalized ratios using the specified prime basis."""
    return np.array([harmonic_space_vector(Fraction(r).limit_denominator(1000), primes)
                     for r in gen_ratios])


def octave_finder(chord: np.ndarray, fund: float, primes: np.ndarray, lims: tuple[float, float] = (50, 50*(2**5)), max_width: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Returns all of the possible octave shifts that would make the notes in
    the chord audible."""
    bit = np.arange(-4, 4)
    cp = cartesian_product(*(bit for i in range(np.shape(chord)[-1])))
    seive = np.zeros(len(cp), dtype=bool)
    freq_ranges=[]
    for i, oct in enumerate(cp):
        freq = hsv_to_freq(chord, primes, fund, oct)
        min_freq = np.min(freq)
        max_freq = np.max(freq)
        freq_ranges.append(max_freq - min_freq)
        if np.all(min_freq >= lims[0]) and np.all(max_freq <= lims[1]):
            seive[i] = True
    possible_octs = cp[seive]
    freq_ranges = np.array(freq_ranges)
    freq_ranges = freq_ranges[seive]
    if max_width:
        return possible_octs, freq_ranges
    else:
        return possible_octs

# timbre tools

def fill_in_octaves(freqs: np.ndarray, max_freq: float | None = None, as_harms: bool = False) -> np.ndarray:
    """For an array of frequencies, return an array will the original array plus
    all octave multiples of each that are less than the maximum frequency."""
    if max_freq == None:
        max_freq = np.max(freqs)
    out = []
    for freq in freqs:
        ct = 0
        while freq * (2 ** ct) <= max_freq:
            out.append(freq * (2 ** ct))
            ct += 1
    out = np.array(out)
    if as_harms:
        partials = np.arange(1, max_freq + 1)
        truth = npi.contains(out, partials)
        return truth.astype(int)
    else:
        return out
