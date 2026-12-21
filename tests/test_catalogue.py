"""Tests for the catalogue enumeration."""

from harmonic_space import catalogue, core


def test_connected_shapes_match_oeis_a001931() -> None:
    # number of fixed 3-D polycubes (OEIS A001931): the generator must be complete
    expected = {1: 1, 2: 3, 3: 15, 4: 86, 5: 534, 6: 3481}
    for n, count in expected.items():
        assert len(catalogue.connected_shapes(n, dims=3)) == count


def test_unique_branch_counts_3d() -> None:
    # the corrected catalogue (Tier-1 fixes): five-tone branches are 46, not 44
    assert [catalogue.count_branches(n, 3) for n in range(2, 6)] == [1, 3, 11, 46]


def test_branches_are_connected_single_root() -> None:
    for pts in catalogue.enumerate_branches(5, 3):
        assert core.is_connected(pts)
        assert core.are_roots(pts).sum() == 1


def test_branches_are_canonical_and_distinct() -> None:
    branches = catalogue.enumerate_branches(5, 3)
    keys = {tuple(map(tuple, b.tolist())) for b in branches}
    assert len(keys) == len(branches)                 # all distinct
    for b in branches:                                # each already in ordinal form
        assert tuple(map(tuple, core.ordinal_form(b).tolist())) == \
            tuple(map(tuple, b.tolist()))


def test_chords_superset_of_branches() -> None:
    # every branch is a chord; chords (any root count) are at least as many
    assert catalogue.count_chords(4, 3) >= catalogue.count_branches(4, 3)


def test_branches_generalize_to_other_dimensions() -> None:
    # 2-D and 4-D should run and give sane, monotone-ish counts
    assert catalogue.count_branches(3, 2) >= 1
    assert catalogue.count_branches(3, 4) >= catalogue.count_branches(3, 3)
