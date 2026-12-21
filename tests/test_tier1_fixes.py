"""Regression tests for the Tier-1 correctness fixes.

Each test encodes a concrete bug found in the pre-paper review, so the fixes
can't silently regress.
"""

import itertools

import numpy as np
import pytest

from harmonic_space import core

# --- get_ratios: exact, no float snapping, no hang -------------------------

def test_get_ratios_exact_negative_exponent() -> None:
    # 5**-5 used to collapse to "0:1" via Fraction(float).limit_denominator(1000)
    assert core.get_ratios(np.array([[0, -5]]), np.array([2, 5])) == ["1:3125"]


def test_get_ratios_octave_generalized_does_not_hang() -> None:
    # the same input with oct_generalized used to loop forever on Fraction(0)
    assert core.get_ratios(np.array([[0, -5]]), np.array([2, 5]),
                           oct_generalized=True) == ["4096:3125"]


def test_get_ratios_exact_large_prime_power() -> None:
    # 19**13 exceeds 2**53, so the old float path was off by 3
    assert core.get_ratios(np.array([[0, 13]]), np.array([2, 19])) == \
        ["42052983462257059:1"]


def test_get_ratios_matches_old_simple_cases() -> None:
    pts = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert core.get_ratios(pts, np.array([2, 3, 5]), oct_generalized=True) == \
        ["1:1", "3:2", "5:4"]


# --- connectivity: any dimension, true graph-connectivity ------------------

def test_is_connected_rejects_disjoint_components() -> None:
    two_dominoes = np.array([[0, 0, 0], [1, 0, 0], [0, 3, 0], [1, 3, 0]])
    assert core.is_connected(two_dominoes) is False


def test_is_connected_adjacent_pair_in_2d_and_4d() -> None:
    # old hard-coded "== 2 zero-axes" check returned False off 3-D
    assert core.is_connected(np.array([[0, 0], [1, 0]])) is True
    assert core.is_connected(np.array([[0, 0, 0, 0], [1, 0, 0, 0]])) is True


def test_sub_branches_returns_no_disconnected_subset() -> None:
    path5 = np.array([[i, 0, 0] for i in range(5)])
    bad = [s for s in core.sub_branches(path5)
           if len(core.get_connected_indexes(s)) > 1]
    assert bad == []


def test_decomposition_includes_connected_subsets_with_multiple_roots() -> None:
    assert core.sub_branches(np.array([[0, 0]])) == []
    square = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    subsets = core.sub_branches(square)
    assert [len(part) for part in subsets] == [4, 3, 3, 3, 3, 2, 2, 2, 2]
    assert any(core.are_roots(part).sum() == 2 for part in subsets)


# --- get_stability / asymmetry: any dimension ------------------------------

def test_get_stability_works_in_2d() -> None:
    val = float(core.get_stability(np.array([[0, 0], [1, 0]])))
    assert 0.0 <= val <= 1.0


def test_get_stability_3d_values_unchanged() -> None:
    # d-generalization is operation-identical at d=3; pin known values as a guard
    star = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert float(core.get_stability(star)) == pytest.approx(1.0)
    branch = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [2, 1, 1]])
    assert float(core.get_stability(branch)) == pytest.approx(0.31)  # cf. Fig. 17


def test_asymmetry_symmetric_vs_asymmetric() -> None:
    star = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])   # fully symmetric
    assert core.asymmetry(star) == pytest.approx(1 / 6)
    branch = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [2, 1, 1]])
    assert core.asymmetry(branch) == pytest.approx(1.0)


# --- get_hsv: out-of-gamut primes raise ------------------------------------

def test_get_hsv_raises_on_out_of_gamut_prime() -> None:
    with pytest.raises(ValueError):
        core.get_hsv(23)            # 23 is past the supported primes
    with pytest.raises(ValueError):
        core.get_hsv(46)            # 2 * 23


def test_get_hsv_valid() -> None:
    np.testing.assert_array_equal(core.get_hsv(15), [0, 1, 1, 0, 0, 0, 0, 0])


# --- ordinal_form: provably-unique canonicalization (compound key) ---------

def _word(arr: np.ndarray) -> tuple:
    a = np.asarray(arr)
    a = a - a.min(axis=0)
    a = a[np.lexsort(a.T[::-1])]
    return tuple(map(tuple, a.tolist()))


def _compound_key(arr: np.ndarray) -> tuple:
    a = np.asarray(arr)
    a = a - a.min(axis=0)
    return (tuple(a.max(axis=0).tolist()), _word(a))


def test_ordinal_form_invariant_under_axis_permutation() -> None:
    # chiral shape that broke the old heuristic (3 distinct heuristic forms)
    B = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1]])
    forms = {_word(core.ordinal_form(B[:, p])) for p in itertools.permutations(range(3))}
    assert len(forms) == 1


def test_ordinal_form_is_compound_key_convention() -> None:
    A = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [2, 1, 1]])
    # greatest (bounding-box side lengths, sorted coordinate readout)
    expected = max(_compound_key(A[:, p]) for p in itertools.permutations(range(3)))
    assert _compound_key(core.ordinal_form(A)) == expected


def test_ordinal_form_extents_sorted_descending() -> None:
    rng = np.random.default_rng(7)
    for _ in range(200):
        pts = rng.integers(-3, 4, size=(rng.integers(2, 8), 3))
        ext = core.ordinal_form(pts).max(axis=0)
        assert all(ext[i] >= ext[i + 1] for i in range(len(ext) - 1))


def test_ordinal_perm_matches_ordinal_form() -> None:
    B = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1]])
    perm = core.ordinal_perm(B)
    assert _word(B[:, perm]) == _word(core.ordinal_form(B))


# --- get_routes: single-tone edge case -------------------------------------

def test_get_routes_single_tone_is_zero() -> None:
    assert core.get_routes(np.array([[0, 0, 0]])) == 0.0
