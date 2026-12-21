"""Tests for root and extremity breakpoints (§§2.5 and 2.7)."""

import numpy as np

from harmonic_space import core


def test_root_breakpoint_is_join_and_ghost_when_absent() -> None:
    # roots 3:2 and 5:4; their join 15:8 (1,1,0) is absent -> a ghost breakpoint
    pts = np.array([[1, 0, 0], [0, 1, 0], [2, 1, 0], [1, 2, 0]])
    bps = core.root_breakpoints(pts)
    assert len(bps) == 1
    bp = bps[0]
    assert bp.point == (1, 1, 0)
    assert bp.present is False                      # ghost
    assert set(bp.sources) == {(0, 1, 0), (1, 0, 0)}


def test_root_breakpoint_present_when_sounded() -> None:
    pts = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]])
    bp = core.root_breakpoints(pts)[0]
    assert bp.point == (1, 1, 0) and bp.present is True
    # present predicate flags exactly that tone
    mask = core.are_root_breakpoints(pts)
    assert mask.tolist() == [False, False, True]


def test_three_roots_breakpoints_coincide() -> None:
    # the three "face-center" roots: all three pairwise joins land on (1,1,1)
    pts = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    bps = core.root_breakpoints(pts)
    assert len(bps) == 1                            # coincident
    assert bps[0].point == (1, 1, 1) and bps[0].present is False
    assert len(bps[0].sources) == 3                 # all three roots feed it


def test_extremity_breakpoint_is_meet() -> None:
    # extremities (2,1,1) and (1,2,1); their meet (1,1,1) is the breakpoint
    pts = np.array([[1, 0, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [2, 1, 1], [1, 2, 1]])
    ebs = core.extremity_breakpoints(pts)
    pts_set = {b.point for b in ebs}
    assert (1, 1, 1) in pts_set
    bp = next(b for b in ebs if b.point == (1, 1, 1))
    assert bp.present is True
    assert set(bp.sources) == {(2, 1, 1), (1, 2, 1)}


def test_single_root_branch_has_no_breakpoints() -> None:
    branch = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    assert core.root_breakpoints(branch) == []
