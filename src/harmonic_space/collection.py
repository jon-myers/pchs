"""A collection in absolute coordinates, with the realization parameters of §2.1.

Each row of coords is one tone, so coords.T is the paper's collection matrix.
Use odd prime axes for octave-generalized analysis.
"""

from __future__ import annotations

# Thin wrapper over NumPy-based core functions; suppress the body-level codes
# dominated by NumPy's dynamic typing (see core.py for rationale).
# mypy: disable-error-code="assignment, operator, index, arg-type, return-value, union-attr"
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from . import core
from .core import Breakpoint


@dataclass(eq=False)
class Collection:
    """A collection of tones in harmonic space.

    Parameters
    ----------
    coords:
        Integer array ``(n_tones, n_dims)`` of absolute lattice coordinates.
    primes:
        Prime assigned to each axis (defaults to the first ``n_dims`` of
        :data:`harmonic_space.PRIMES`).
    octaves:
        Per-axis octave shift (defaults to zeros).
    origin_hz:
        Frequency of the origin (the ``1/1``); defaults to ``1.0``.
    ghost_mask:
        Boolean per-tone mask flagging ghost (unsounded) tones; defaults to all
        sounding. Set by :meth:`completion`.
    """

    coords: np.ndarray
    primes: np.ndarray | None = None
    octaves: np.ndarray | None = None
    origin_hz: float = 1.0
    ghost_mask: np.ndarray | None = None

    @classmethod
    def from_ratios(cls, ratios: Sequence[str | int | Fraction], primes: Sequence[int] | np.ndarray = (3, 5, 7),
                    origin_hz: float = 1.0) -> Collection:
        """Build a Collection from interval ratios (relative to the ``1/1``).

        Each ratio (a ``Fraction``, int, or ``"3/2"`` / ``"3:2"`` string) is
        converted to its exponent coordinates over ``primes``. With the default
        odd primes (no 2) the result is octave-generalized.
        """
        # A collection is a set. Keep the first occurrence of each point,
        # including when octave equivalents coincide on the odd-prime axes.
        coords = dict.fromkeys(tuple(core.harmonic_space_vector(r, primes)) for r in ratios)
        return cls(np.array(list(coords), dtype=int), primes=np.asarray(primes), origin_hz=origin_hz)

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=int)
        if self.coords.ndim != 2 or not self.coords.size:
            raise ValueError("coords must be nonempty and 2-D, shape (n_tones, n_dims)")
        if len(set(map(tuple, self.coords))) != len(self.coords):
            raise ValueError("A collection must have distinct coordinates")
        d = self.coords.shape[1]
        self.primes = (core.PRIMES[:d].copy() if self.primes is None
                       else np.asarray(self.primes))
        if len(self.primes) != d:
            raise ValueError(f"primes must have length {d}")
        if len(set(self.primes)) != d or not np.isin(self.primes, core.PRIMES).all():
            raise ValueError("Use a distinct supported prime for each axis")
        self.octaves = (np.zeros(d, dtype=int) if self.octaves is None
                        else np.asarray(self.octaves))
        if len(self.octaves) != d:
            raise ValueError(f"octaves must have length {d}")
        self.ghost_mask = (np.zeros(len(self.coords), dtype=bool)
                           if self.ghost_mask is None
                           else np.asarray(self.ghost_mask, dtype=bool))
        if self.ghost_mask.shape != (len(self.coords),):
            raise ValueError("ghost_mask length must match the number of tones")

        if self.ghost_mask.all():
            raise ValueError("A collection must have at least one sounding tone")

    @property
    def sounding(self) -> np.ndarray:
        """Absolute positions of sounding tones, excluding any ghost tones."""
        return self.coords[~np.asarray(self.ghost_mask)]

    # --- basic ----------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.coords)

    @property
    def n_tones(self) -> int:
        return len(self.coords)

    @property
    def dims(self) -> int:
        return self.coords.shape[1]

    # --- realization views ----------------------------------------------------
    def ratios(self, oct_generalized: bool = False) -> list[str] | list[Fraction]:
        return core.get_ratios(self.coords, self.primes, self.octaves, oct_generalized)

    def frequencies(self, oct_generalized: bool = False) -> np.ndarray:
        """Frequencies in Hz, optionally reduced to the octave above the origin."""
        if oct_generalized:
            return self.origin_hz * core.hsv_to_gen_ratios(self.coords, self.primes)
        return core.hsv_to_freq(self.coords, self.primes, self.origin_hz,
                                tuple(self.octaves))

    # --- shape / identity -----------------------------------------------------
    @property
    def ordinal_position(self) -> np.ndarray:
        """Canonical representative under translation and axis permutation (§2.2)."""
        return core.ordinal_form(self.coords)

    ordinal = ordinal_position

    @property
    def transform(self) -> tuple[tuple[int, ...], np.ndarray]:
        """The ``(axis_permutation, translation)`` taking the ordinal form to the
        absolute coordinates. Canonical (lexicographically-least permutation) for
        symmetric shapes."""
        ordinal = self.ordinal
        target = {tuple(p) for p in self.coords.tolist()}
        for perm in itertools.permutations(range(self.dims)):
            permuted = ordinal[:, perm]
            t = self.coords.min(0) - permuted.min(0)
            if {tuple(p) for p in (permuted + t).tolist()} == target:
                return perm, t
        raise RuntimeError("no transform recovers the coordinates (should not happen)")

    # --- structure ------------------------------------------------------------
    @property
    def containment_size(self) -> int:
        return core.containment_size(self.sounding, return_containment_index=False)

    @property
    def containment_index(self) -> float | None:
        return core.containment_index(self.sounding)

    @property
    def roots(self) -> np.ndarray:
        """Mask of sounding roots aligned with coords."""
        mask = ~np.asarray(self.ghost_mask)
        mask[mask] = core.are_roots(self.sounding)
        return mask

    @property
    def roots_by_tone(self) -> dict[tuple, frozenset[tuple]]:
        """For each sounding tone, the roots containing it, including itself if a root."""
        roots = self.coords[self.roots]
        return {tuple(t): frozenset(tuple(r) for r in roots if core.is_contained_by(t, r))
                for t in self.sounding}

    @property
    def virtual_root(self) -> np.ndarray:
        """The nearest tone containing all the roots (§2.10)."""
        return core.virtual_root(self.sounding)

    @property
    def extremities(self) -> np.ndarray:
        mask = ~np.asarray(self.ghost_mask)
        mask[mask] = core.are_extremities(self.sounding)
        return mask

    @property
    def is_branch(self) -> bool:
        return core.is_branch(self.sounding)

    @property
    def mean_root_distance(self) -> float:
        return core.mean_root_distance(self.sounding)

    @property
    def center_of_gravity(self) -> np.ndarray:
        return core.center_of_gravity(self.sounding)

    def permutation_shell(self, root: np.ndarray | None = None) -> np.ndarray:
        return core.permutation_shell(self.sounding, root)

    def shell_proportion(self, root: np.ndarray | None = None) -> float:
        return core.shell_proportion(self.sounding, root)

    @property
    def multipath_shell(self) -> np.ndarray:
        return core.multipath_shell(self.sounding)

    @property
    def multipath_shell_proportion(self) -> float:
        return core.multipath_shell_proportion(self.sounding)

    def root_breakpoints(self) -> list[Breakpoint]:
        return core.root_breakpoints(self.sounding)

    def per_root_shells(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return core.per_root_shells(self.sounding)

    def extremity_breakpoints(self) -> list[Breakpoint]:
        return core.extremity_breakpoints(self.sounding)

    @property
    def is_connected(self) -> bool:
        return core.is_connected(self.coords)

    @property
    def gap_size(self) -> int:
        return core.gap_size(self.coords)

    @property
    def ambiguity(self) -> int:
        return core.ambiguity(self.coords)

    @property
    def stability(self) -> float:
        return float(core.get_stability(self.coords))

    @property
    def asymmetry(self) -> float:
        return core.asymmetry(self.coords)

    def completion(self) -> Collection:
        """Return a connected copy with the canonical minimal ghost set added,
        marked in ``ghost_mask``.

        Completion always starts from the **sounding** tones (any ghosts already
        present are dropped and recomputed), so the operation is idempotent.
        """
        full, is_ghost = core.completion(self.sounding)
        return Collection(full, self.primes, self.octaves, self.origin_hz,
                          ghost_mask=is_ghost)
