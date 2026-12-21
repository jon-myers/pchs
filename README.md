# Pitch Collections in Harmonic Space

**Jonathan Myers** · [Read the paper (PDF)](paper/main.pdf) · [Build the paper and figures](paper/README.md)

How many different shapes can a collection of five tones form in three-dimensional harmonic space? How can a succession of collections move in a straight line while changing shape at every step? This repository contains the paper and the Python package *harmonic_space* for exploring questions like these in just intonation.

## Try the examples

From the repository root, with Python 3.10 or later in a virtual environment, run

```sh
python -m pip install .
```

To reproduce the catalogue in Appendix A.3, enumerate connected five-tone collections with a single root and keep one representative of each shape.

```python
from harmonic_space import catalogue, shell_proportion

branches = catalogue.enumerate_branches(5, dims=3)
print(len(branches))                       # 46
branches.sort(key=lambda b: (-shell_proportion(b), b.tolist()))
print(branches[0].T)                       # collection matrix of the first branch
```

## Coordinates and octave equivalence

`Collection.from_ratios` uses the odd primes 3, 5, and 7 by default. The exponents are coordinates. Omitting the 2-axis identifies octave equivalents, so 3/2 and 3/1 occupy the same point. Duplicate tones then count once.

```python
from harmonic_space import Collection, harmonic_space_vector

print(harmonic_space_vector("15/8", [2, 3, 5]))  # [-3  1  1]
c = Collection.from_ratios(["1/1", "3/2", "5/4"], primes=[3, 5], origin_hz=120)
print(c.coords.tolist())                        # [[0, 0], [1, 0], [0, 1]]
print(c.ratios(oct_generalized=True))           # ['1:1', '3:2', '5:4']
print(c.frequencies(oct_generalized=True))      # [120. 180. 150.]
```

Each **row** of `coords` represents a tone. Transpose the array with `coords.T` to get the collection matrix in §2.1. For raw coordinate arrays, pass the prime basis explicitly, for example `Collection(points, primes=[3, 5, 7])`. The low-level constructor defaults to consecutive primes beginning with 2. Structural functions use every axis supplied. Use odd-prime axes for octave-generalized analysis.

A per-axis octave shift changes register. For example, `octaves=[-1, -2]` on the 3 and 5 axes gives steps of 3/2 and 5/4. Without `oct_generalized=True`, ratios and frequencies preserve the registration specified by the axes and octave shifts.

## Finding a definition in the code

| Paper | Python |
| --- | --- |
| §§1.3–1.6 · Prime basis, harmonic space vectors, containment | `PRIMES`, `harmonic_space_vector`, `is_contained_by(point, container)` |
| §§2.1–2.3 · Collection, ordinal position, gaps | `c.containment_size`, `c.containment_index`, `c.ordinal_position`, `c.is_connected`, `c.gap_size`, `c.completion()` |
| §§2.4–2.8 · Roots, extremities, breakpoints, trees | `c.roots`, `c.extremities`, `c.root_breakpoints()`, `c.extremity_breakpoints()`, `plot_tree` |
| §§2.9–2.10 · Branch and virtual root | `c.is_branch`, `c.virtual_root`, `c.mean_root_distance` |
| §§2.11–2.12 · Axis permutations, paths and shells | `axis_permutations`, `c.permutation_shell()`, `c.per_root_shells()`, `paths_to_point`, `multipath`, `c.multipath_shell` |
| §§3.1–3.3 · Direction, displacement, shared tones and connection | `step.motion`, `step.displacement`, `step.shared_tones`, `step.shared_tone_proportion`, `step.step_distance` |
| §3.4 · Center of gravity | `c.center_of_gravity`, `step.center_of_gravity_change` |
| A.1–A.2 · Decomposition and shell proportion | `decomposition`, `unique_decomposition`, `c.shell_proportion(root)`, `c.multipath_shell_proportion` |
| A.3 · Catalogue | `catalogue.enumerate_collections`, `catalogue.enumerate_branches`, `catalogue.count_branches` |

For a succession of collections, use `Procession([a, b, c]).transitions()`. Keep the prime basis, axis order and origin frequency the same throughout. Ordinal position is for comparing shapes. The measures in §3 use absolute positions and exclude ghost tones.

Earlier code may use `Progression`, `motion_vector`, `overlap`, `ordinal_form`, `sub_branches` or `enumerate_chords`. Those names remain available. The older `get_stability` assumes the chosen root is at zero and rounds to two decimal places. Use `shell_proportion` for the unrounded value about a specified root.

## An experiment with shared tones

This example goes beyond the paper. It uses the term `reinterpretation` for a change in the roots of a shared tone. Whether the tone sounds different in its new context is an open question.

With [uv](https://docs.astral.sh/uv/), use `uv run python examples/reinterpretation.py`. The [diagram](examples/reinterpretation.pdf) shows all seven processions. Each begins with the same collection.

```python
from harmonic_space import Collection, Transition

tones = ["1/1", "5/4", "21/16", "3/2", "5/3", "15/8"]
source = Collection.from_ratios(tones)
target = Collection.from_ratios(tones + ["4/3"])
step = Transition(source, target)

print(step.motion)                         # static
print(step.shared_tone_proportion)         # 0.8571428571428571 (6/7)
print(step.entire_reinterpretation_proportion)  # 1.0 (6/6)
```

Adding 4/3 leaves the virtual root unchanged. All six shared tones lose their former roots. The shared-tone proportion counts six shared tones among seven distinct tones. The two reinterpretation proportions use the six shared tones as their denominator. They return `None` when no tones are shared.

To redraw the diagram, run `python paper/figures.py fig23`.

## Development

```sh
uv sync --locked
uv run pytest -q
uv run mypy
uv run ruff check
```

The [paper examples in the test suite](tests/test_paper.py) check the numerical results against the definitions. The optional `plot` extra adds tree and ternary plots and requires a system Graphviz installation. Instructions for reproducing the paper's static figures are in [paper/](paper/README.md).

The software is distributed under the [MIT license](LICENSE). The manuscript and figures are © 2026 Jonathan Myers.
