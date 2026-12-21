"""Tests for the Collection object."""

import numpy as np
import pytest

import harmonic_space as hs
from harmonic_space import Collection


def test_defaults_and_validation() -> None:
    c = Collection(np.array([[0, 0, 0], [0, 1, 0]]))
    assert c.dims == 3 and c.n_tones == 2 and len(c) == 2
    np.testing.assert_array_equal(c.primes, [2, 3, 5])
    np.testing.assert_array_equal(c.octaves, [0, 0, 0])
    assert not np.asarray(c.ghost_mask).any()
    with pytest.raises(ValueError):
        Collection(np.array([[0, 0, 0]]), primes=np.array([3, 5]))   # wrong length


def test_ratios_and_frequencies() -> None:
    c = Collection(np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]]),
                   primes=np.array([2, 3, 5]), origin_hz=100.0)
    assert c.ratios(oct_generalized=True) == ["1:1", "3:2", "5:4"]
    np.testing.assert_allclose(c.frequencies(), [100.0, 300.0, 500.0])


def test_ordinal_and_transform_roundtrip() -> None:
    coords = np.array([[2, 0, 0], [3, 0, 0], [3, 1, 0], [3, 1, 1], [4, 1, 1]])
    c = Collection(coords)
    perm, t = c.transform
    # applying the transform to the ordinal form reproduces the absolute coords
    recon = c.ordinal[:, perm] + t
    assert {tuple(p) for p in recon.tolist()} == {tuple(p) for p in coords.tolist()}


def test_structure_views() -> None:
    c = Collection(np.array([[1, 0, 0], [0, 1, 0], [2, 1, 0], [1, 2, 0]]))
    assert not c.is_connected
    # the four tones surround a single centre (1,1,0) that connects all of them,
    # so one ghost, uniquely -> gap 1, ambiguity 1
    assert c.gap_size == 1 and c.ambiguity == 1
    bps = c.root_breakpoints()
    assert len(bps) == 1 and bps[0].point == (1, 1, 0) and bps[0].present is False


def test_completion_marks_ghosts() -> None:
    # two tones on different prime axes with the origin (1/1) absent
    c = Collection(np.array([[1, 0, 0], [0, 1, 0]]))
    comp = c.completion()
    assert comp.is_connected
    assert np.asarray(comp.ghost_mask).sum() == 1
    np.testing.assert_array_equal(comp.coords[comp.ghost_mask][0], [0, 0, 0])


def test_completion_is_idempotent() -> None:
    c = Collection(np.array([[1, 0, 0], [0, 1, 0]]))
    once = c.completion()
    twice = once.completion()
    # re-completing starts from the sounding tones, so the result is unchanged
    np.testing.assert_array_equal(once.coords, twice.coords)
    np.testing.assert_array_equal(once.ghost_mask, twice.ghost_mask)


def test_collection_in_public_api() -> None:
    assert hs.Collection is Collection
    assert "Collection" in hs.__all__
