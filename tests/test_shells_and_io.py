"""Tests for per-root shells, interval interpretation, and piece loading."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from harmonic_space import Collection, Progression, core, procession

# --- B: per-root shells ----------------------------------------------------

def test_per_root_shell_single_root_matches_transposition_shell() -> None:
    branch = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    shells = core.per_root_shells(branch)
    assert len(shells) == 1
    root, shell = shells[0]
    np.testing.assert_array_equal(root, [0, 0, 0])
    np.testing.assert_array_equal(
        np.unique(shell, axis=0),
        np.unique(core.get_transposition_shell(branch), axis=0))


def test_per_root_shells_one_per_root() -> None:
    # two roots -> two shells, each re-oriented so its root sits at the origin
    pts = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]])
    shells = core.per_root_shells(pts)
    assert len(shells) == 2
    for _root, shell in shells:
        assert (shell == np.zeros(3)).all(axis=1).any()   # origin present in each


# --- C: interval interpretation -------------------------------------------

def test_interpret_interval_finds_just_fifth() -> None:
    # ~702 cents -> 3/2 (exact 701.955c)
    assert core.interpret_interval(700.0, prime_limit=7) == Fraction(3, 2)


def test_interpret_interval_prefers_simplest() -> None:
    # the just major third ~386c -> 5/4, not a more complex near-miss
    assert core.interpret_interval(386.0, prime_limit=7) == Fraction(5, 4)


def test_interpret_interval_raises_when_nothing_fits() -> None:
    with pytest.raises(ValueError):
        core.interpret_interval(50.0, prime_limit=3, tolerance=5.0)   # ~quarter tone


def test_interpret_interval_rejects_prime_limit_over_19() -> None:
    with pytest.raises(ValueError):
        core.interpret_interval(700.0, prime_limit=23)


# --- C: piece loading ------------------------------------------------------

def test_from_ratios_raises_on_out_of_scope_prime() -> None:
    with pytest.raises(ValueError):
        Collection.from_ratios(["11/8"], primes=(3, 5, 7))   # 11 not in primes
    # but a non-zero 2-exponent (octave generalization) must NOT raise
    Collection.from_ratios(["3/2"], primes=(3, 5, 7))


def test_from_piece_accepts_raw_json_string() -> None:
    prog = Progression.from_piece('{"sonorities": [["1/1", "3/2"], ["5/4", "1/1"]]}')
    assert len(prog) == 2

def test_collection_from_ratios() -> None:
    c = Collection.from_ratios(["1/1", "3/2", "5/4"], primes=(3, 5, 7))
    np.testing.assert_array_equal(c.coords, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert c.ratios(oct_generalized=True) == ["1:1", "3:2", "5:4"]


def test_collection_from_ratios_accepts_colon_and_fraction() -> None:
    c = Collection.from_ratios(["1:1", Fraction(7, 4)], primes=(3, 5, 7))
    np.testing.assert_array_equal(c.coords, [[0, 0, 0], [0, 0, 1]])


def test_progression_from_piece_dict() -> None:
    piece = {
        "primes": [3, 5, 7],
        "origin_hz": 261.6,
        "sonorities": [["1/1", "3/2", "5/4"], ["3/2", "9/8"], ["7/4", "1/1"]],
    }
    prog = Progression.from_piece(piece)
    assert len(prog) == 3
    assert prog.collections[0].origin_hz == 261.6
    assert prog.collections[1].ratios(oct_generalized=True) == ["3:2", "9:8"]
    assert prog.motions() == [procession.CONTAINED, procession.CONTAINING]


def test_progression_from_piece_json_file(tmp_path: Path) -> None:
    import json
    p = tmp_path / "piece.json"
    p.write_text(json.dumps({"sonorities": [["1/1", "3/2"], ["5/4", "1/1"]]}))
    prog = Progression.from_piece(p)
    assert len(prog) == 2
    assert prog.motions() == [procession.STATIC]
