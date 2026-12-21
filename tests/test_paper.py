"""Numerical examples and terminology from Pitch Collections in Harmonic Space."""

import numpy as np
import pytest
from examples.reinterpretation import comparisons

from harmonic_space import Collection, Procession, Transition, catalogue, core, procession


def test_prime_basis_and_octave_equivalence() -> None:
    assert core.harmonic_space_vector("15/8", [2, 3, 5]).tolist() == [-3, 1, 1]
    assert core.harmonic_space_vector("15:8", [5, 7, 3]).tolist() == [1, 0, 1]
    tones = Collection.from_ratios(["1/1", "2/1", "5/3", "5/6"], origin_hz=120)
    assert tones.coords.tolist() == [[0, 0, 0], [-1, 1, 0]]
    assert Transition(tones, tones).shared_tone_proportion == 1
    np.testing.assert_allclose(tones.frequencies(), [120, 200])
    c = Collection.from_ratios(["1/1", "3/2", "5/4"], primes=[3, 5], origin_hz=120)
    np.testing.assert_allclose(c.frequencies(oct_generalized=True), [120, 180, 150])
    with pytest.raises(ValueError):
        Collection.from_ratios(["0"])
    with pytest.raises(ValueError):
        Collection.from_ratios(["1/1"], primes=[3, 3])
    with pytest.raises(ValueError):
        Collection(np.array([[0, 0], [0, 0]]))


def test_containment_and_ordinal_position() -> None:
    c = Collection.from_ratios(["1/1", "3/2", "15/8", "9/8", "27/16"], primes=[3, 5])
    assert c.containment_size == 8
    assert c.containment_index == 8 / 10
    assert Collection.from_ratios([1]).containment_index is None
    np.testing.assert_array_equal(c.ordinal_position, core.ordinal_position(c.coords[:, ::-1] + 2))


def test_ghost_tones_do_not_sound() -> None:
    a = Collection.from_ratios(["3/2", "5/4"])
    b = a.completion()
    assert b.is_connected
    assert not b.is_branch
    assert b.roots_by_tone == a.roots_by_tone
    assert b.root_breakpoints() == a.root_breakpoints()
    assert b.mean_root_distance == a.mean_root_distance
    np.testing.assert_array_equal(b.center_of_gravity, a.center_of_gravity)
    assert Transition(a, b).shared_tone_proportion == 1
    step = Transition(b, Collection.from_ratios([1]))
    assert step.shared_tones.shape == (0, 3)
    assert step.step_distance == 1
    assert step.reinterpretation_proportion is None
    assert step.entire_reinterpretation_proportion is None


def test_connected_root_bound_and_distance() -> None:
    assert core.max_possible_roots(1, 1) == 1
    assert core.max_possible_roots(5, 3) == 3
    assert core.max_possible_roots(9, 3) == 6
    with pytest.raises(ValueError):
        core.max_possible_roots(5, 0)
    for n in range(1, 7):
        assert core.max_possible_roots(n, 2) == (n + 1) // 2
    a = comparisons()[0][1].source
    assert a.mean_root_distance == 1
    assert core.mean_root_distance(a.coords + [-4, 2, 8]) == 1
    assert core.mean_root_distance(np.array([[-3, -2], [-3, -1]])) == 0


def test_decomposition_and_shells() -> None:
    a = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0], [1, 1, 1]])
    assert len(core.decomposition(a)) == 12
    assert len(core.unique_decomposition(a)) == 8
    branch = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [1, 1, 1]])
    assert len(core.axis_permutations(branch)) == 6
    assert core.shell_proportion(branch) == 5 / 14
    assert core.shell_proportion(branch + [-3, 0, 1]) == 5 / 14
    assert core.multipath_shell_proportion(branch) == 5 / 10
    np.testing.assert_array_equal(core.multipath_shell(branch - 1), core.multipath_shell(branch) - 1)
    c = comparisons()[0][1].source
    for root, shell in c.per_root_shells():
        assert c.shell_proportion(root) == len(c) / len(shell)
    with pytest.raises(ValueError):
        c.permutation_shell()
    with pytest.raises(ValueError):
        core.multipath_shell(c.coords)
    assert catalogue.count_collections(4) == catalogue.count_chords(4)


def test_paths_in_both_directions() -> None:
    a, b = np.array([0, 0]), np.array([1, 2])
    assert len(core.possible_paths(b, a)) == len(core.possible_paths(a, b)) == 3
    paths = core.paths_to_point(a, b)
    assert np.all(paths[:, 0] == b) and np.all(paths[:, -1] == a)
    assert np.all(np.diff(paths, axis=1) <= 0)
    np.testing.assert_array_equal(np.unique(np.concatenate(paths), axis=0), core.multipath(a, b))
    assert len(core.paths_to_point(np.array([1, 1, 2]))) == 12
    assert len(core.paths_to_point(np.array([1, 0, 0, 2]))) == 3
    assert core.possible_paths(a, np.array([-1, 1])) == []
    assert not core.multipath(a, np.array([-1, 1])).size


def test_reference_frames_and_shared_tones() -> None:
    s = Collection.from_ratios(["15/8", "45/32", "105/64", "75/64"])
    t = Collection.from_ratios(["1", "3/2", "5/4", "15/8"])
    step = Transition(s, t)
    assert step.shared_tone_proportion == 1 / 7
    assert step.motion == "containing"
    assert step.displacement.tolist() == [-1, -1, 0]
    assert step.step_distance == 0
    assert step.shared_tones.tolist() == [[1, 1, 0]]
    for other in [Collection.from_ratios([1], primes=[5, 3, 7]),
                  Collection.from_ratios([1], origin_hz=220)]:
        with pytest.raises(ValueError):
            procession.shared_tones(s, other)
        with pytest.raises(ValueError):
            procession.motion(s, other)


def test_center_of_gravity() -> None:
    a = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 0, 0],
                  [2, 1, 1], [2, 2, 1], [3, 1, 1]])
    b = np.array([[-1, -1, 0], [-1, 0, 0], [-1, 0, 1], [0, 0, 0],
                  [1, 0, -1], [1, 0, 0], [1, 1, 0]])
    path = Procession([Collection(p, primes=np.array([3, 5, 7])) for p in (a, b)])
    step = path.transitions()[0]
    assert len(step.shared_tones) == 2
    np.testing.assert_allclose(step.center_of_gravity_change, [-12/7, -6/7, -4/7])
    assert path.series("center_of_gravity")[1].tolist() == [0, 0, 0]


def test_reinterpretation_of_shared_tones() -> None:
    rows = comparisons()
    for i, (_, step) in enumerate(rows):
        total = [6, 6, 5, 6, 5, 6, 6][i]
        entire = [0, 0, 0, 0, 2, 3, 6][i]
        assert len(step.shared_tones) == total
        assert step.reinterpretation_proportion == i / total
        assert step.entire_reinterpretation_proportion == entire / total
    omit = dict(rows)["omit 5/3"]
    expected = Collection.from_ratios(["5/4", "15/8"])
    np.testing.assert_array_equal(omit.reinterpreted_tones, expected.coords)
    # Changing the roots of every shared tone can leave the virtual root fixed.
    add = dict(rows)["add 4/3"]
    assert add.motion == "static" and add.entire_reinterpretation_proportion == 1
