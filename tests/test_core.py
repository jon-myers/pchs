"""Tests for the harmonic-space core math and descriptors."""

import math

import numpy as np
import pytest

import harmonic_space as hs
from harmonic_space import core

# --- frequencies / cents -----------------------------------------------------

def test_cents_to_hz_known_value() -> None:
    assert core.cents_to_hz(700, 1) == pytest.approx(1.498307076876682)


def test_cents_hz_roundtrip() -> None:
    hz = core.cents_to_hz(386.3, 261.6)
    assert core.hz_to_cents(hz, 261.6) == pytest.approx(386.3)


# --- harmonic space vectors / factorization ----------------------------------

def test_get_factors() -> None:
    assert core.get_factors(60) == [2, 2, 3, 5]


def test_get_hsv_of_15() -> None:
    np.testing.assert_array_equal(core.get_hsv(15), [0, 1, 1, 0, 0, 0, 0, 0])


def test_get_hsv_of_power_of_two() -> None:
    np.testing.assert_array_equal(core.get_hsv(8), [3, 0, 0, 0, 0, 0, 0, 0])


def test_get_ratios_octave_generalized() -> None:
    pts = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    ratios = core.get_ratios(pts, np.array([2, 3, 5]), oct_generalized=True)
    assert ratios == ["1:1", "3:2", "5:4"]


def test_hsv_to_frac_and_harmonic_distance() -> None:
    num, den = core.hsv_to_frac(np.array([1, 0]), np.array([3, 5]))
    assert (num, den) == (3, 1)
    assert core.harmonic_distance((3, 2)) == pytest.approx(math.log(6))


def test_gen_ratios_to_hsv_roundtrip() -> None:
    primes = np.array([3, 5])
    hsvs = core.gen_ratios_to_hsv([1.5], primes)          # 3/2 -> +1 in the "3" axis
    np.testing.assert_array_equal(hsvs, [[1, 0]])


def test_hsv_to_freq_scalar() -> None:
    freq = core.hsv_to_freq(np.array([0, 1, 0]), np.array([2, 3, 5]), 100.0)
    assert freq == pytest.approx(300.0)


# --- collection geometry / classifiers ---------------------------------------

PTS = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_is_contained_by() -> None:
    assert core.is_contained_by(np.array([0, 1, 0]), np.array([0, 0, 0]))
    assert not core.is_contained_by(np.array([0, 0, 0]), np.array([0, 1, 0]))


def test_containment_relationship_nonzero_for_comparable() -> None:
    rel = core.containment_relationship(np.array([0, 1, 0]), np.array([0, 0, 0]))
    assert rel in (1, 2)


def test_are_roots_origin_is_root() -> None:
    np.testing.assert_array_equal(core.are_roots(PTS), [True, False, False])


def test_are_extremities() -> None:
    # the two outer tones contain the origin, so they are extremities
    np.testing.assert_array_equal(core.are_extremities(PTS), [False, True, True])


def test_is_connected() -> None:
    branch = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    assert core.is_connected(branch)
    disjoint = np.array([[0, 0, 0], [2, 0, 0]])
    assert not core.is_connected(disjoint)


def test_get_segments_counts_adjacencies() -> None:
    branch = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    segs = core.get_segments(branch)
    assert len(segs) == 2


def test_get_stability_runs_and_is_a_proportion() -> None:
    # exercises the int()/reshape path that used the removed np.int
    val = core.get_stability(np.array([[0, 0, 0], [1, 0, 0]]))
    assert 0.0 <= float(val) <= 1.0


def test_get_connected_indexes_splits_disjoint_groups() -> None:
    pts = np.array([[0, 0, 0], [1, 0, 0], [5, 0, 0]])
    groups = core.get_connected_indexes(pts)
    assert len(groups) == 2


# --- trajectories ------------------------------------------------------------

def test_traj_to_points_includes_origin_and_endpoint() -> None:
    traj = np.array([[1, 0, 0], [0, 1, 0]])
    pts = core.traj_to_points(traj)
    rows = {tuple(r) for r in pts}
    assert (0, 0, 0) in rows
    assert (1, 1, 0) in rows


def test_ult_vector() -> None:
    traj = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    np.testing.assert_array_equal(core.ult_vector(traj), [1, 1, 1])


def test_make_random_trajectory_shape_and_closure() -> None:
    np.random.seed(0)
    traj = core.make_random_trajectory(6, dims=3, circular=True)
    assert traj.shape == (6, 3)
    # a circular trajectory returns to the origin
    np.testing.assert_array_equal(core.ult_vector(traj), [0, 0, 0])


# --- dissonant counterpoint --------------------------------------------------

def test_dc_alg_output_in_range() -> None:
    np.random.seed(1)
    # dc_alg returns an ndarray here (return_counts defaults to False); asarray
    # narrows the flag-dependent union return for the type checker.
    choices = np.asarray(core.dc_alg(size=5, epochs=50))
    assert choices.shape == (50,)
    assert choices.min() >= 0 and choices.max() < 5


# --- public API surface ------------------------------------------------------

def test_public_api_is_importable() -> None:
    for name in hs.__all__:
        assert hasattr(hs, name), f"missing public symbol: {name}"
