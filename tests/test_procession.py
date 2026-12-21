"""Tests for inter-chord (procession) analysis."""

import numpy as np

from harmonic_space import Collection, Progression, core, procession


def test_virtual_root_is_meet_of_roots() -> None:
    # three "face-center" roots imply the fundamental 1/1 at the origin (a ghost)
    pts = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    np.testing.assert_array_equal(core.virtual_root(pts), [0, 0, 0])
    # single-root branch: the virtual root is that root
    branch = np.array([[2, 0, 0], [3, 0, 0], [3, 1, 0]])
    np.testing.assert_array_equal(core.virtual_root(branch), [2, 0, 0])


def test_motion_contained_and_containing_are_duals() -> None:
    # source fundamental (0,0,0); target fundamental (1,0,0) lies within its series
    source = Collection(np.array([[0, 0, 0], [1, 0, 0]]))
    target = Collection(np.array([[1, 0, 0], [2, 0, 0]]))
    assert source.virtual_root.tolist() == [0, 0, 0]
    assert target.virtual_root.tolist() == [1, 0, 0]
    assert procession.motion(source, target) == procession.CONTAINED
    assert procession.motion(target, source) == procession.CONTAINING


def test_motion_ambiguous_when_incomparable() -> None:
    # virtual roots (1,0,0) and (0,1,0): neither contains the other
    a = Collection(np.array([[1, 0, 0], [2, 0, 0]]))
    b = Collection(np.array([[0, 1, 0], [0, 2, 0]]))
    assert procession.motion(a, b) == procession.AMBIGUOUS


def test_motion_vector_and_shared_tones() -> None:
    a = Collection(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]))
    b = Collection(np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]]))
    # both virtual roots are the origin (b's is a ghost meet of its two roots)
    np.testing.assert_array_equal(procession.motion_vector(a, b), [0, 0, 0])
    assert procession.motion(a, b) == "static"
    assert Progression([a, a, b, a]).motions() == [procession.STATIC] * 3
    shared = {tuple(p) for p in procession.shared_tones(a, b).tolist()}
    assert shared == {(1, 0, 0), (0, 1, 0)}
    assert procession.overlap(a, b) == 2 / 4  # 2 shared of 4 distinct tones


def test_progression_transitions_and_series() -> None:
    prog = Progression([
        Collection(np.array([[0, 0, 0], [1, 0, 0]])),
        Collection(np.array([[1, 0, 0], [2, 0, 0]])),
        Collection(np.array([[0, 1, 0], [0, 2, 0]])),
    ])
    assert len(prog) == 3
    assert len(prog.transitions()) == 2
    assert prog.motions() == [procession.CONTAINED, procession.AMBIGUOUS]
    # descriptor time-series by attribute name
    assert prog.series("n_tones") == [2, 2, 2]
    assert all(isinstance(g, int) for g in prog.series("gap_size"))


def test_step_distance() -> None:
    a = Collection(np.array([[0, 0, 0], [1, 0, 0]]))
    assert procession.step_distance(a, a) == 0  # shared tone
    assert procession.step_distance(a, Collection(np.array([[1, 1, 0]]))) == 1  # adjacent
    assert procession.step_distance(a, Collection(np.array([[2, 1, 1], [3, 1, 1]]))) == 3
