"""Tests for ghost-tone completion / gap / ambiguity."""

import numpy as np

from harmonic_space import core


def test_connected_collection_has_no_ghosts() -> None:
    branch = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    assert core.gap_size(branch) == 0
    assert core.ambiguity(branch) == 1
    full, is_ghost = core.completion(branch)
    assert not is_ghost.any()
    np.testing.assert_array_equal(full, branch)


def test_diagonal_pair_has_ambiguous_single_ghost() -> None:
    # (0,0) and (1,1): bridge through (1,0) OR (0,1) -> gap 1, ambiguity 2
    pair = np.array([[0, 0], [1, 1]])
    assert core.gap_size(pair) == 1
    assert core.ambiguity(pair) == 2
    comps = {tuple(sorted(c)) for c in core.minimal_completions(pair)}
    assert comps == {((0, 1),), ((1, 0),)}


def test_completion_picks_canonical_ghost_and_connects() -> None:
    pair = np.array([[0, 0], [1, 1]])
    full, is_ghost = core.completion(pair)
    assert is_ghost.sum() == 1
    assert core.is_connected(full)
    # canonical = lexicographically-least ghost set -> (0, 1)
    np.testing.assert_array_equal(full[is_ghost][0], [0, 1])


def test_missing_fundamental_ghost_is_the_root() -> None:
    # 3:2 and 5:4 sounding without 1:1 -> the canonical completion adds the
    # origin ghost (the implied fundamental), which is the chord's root.
    pts = np.array([[1, 0, 0], [0, 1, 0]])
    assert core.gap_size(pts) == 1
    assert core.ambiguity(pts) == 2          # via (0,0,0) or (1,1,0)
    full, is_ghost = core.completion(pts)
    np.testing.assert_array_equal(full[is_ghost][0], [0, 0, 0])
    assert core.are_roots(full)[np.where(is_ghost)[0][0]]   # the ghost is a root
