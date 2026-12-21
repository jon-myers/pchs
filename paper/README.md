# Building *Pitch Collections in Harmonic Space*

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Bibliography](refs.bib) · [Figure generator](figures.py)

## Compile the paper

The `figures/` directory contains every PDF used by `main.tex`. You can compile the manuscript without Python. With a TeX distribution that includes `latexmk`, pdfLaTeX, Biber and `biblatex-chicago`, run this from the repository root.

```sh
make -C paper pdf
```

Alternatively, open `paper/main.tex` as the main document in a LaTeX editor. Keep `preamble.tex`, `refs.bib` and the `figures/` folder next to it. The bibliography uses Biber.

## Draw individual figures

From the repository root, [uv](https://docs.astral.sh/uv/) can install the Python package and run the generator. Use the numbers printed in the paper.

```sh
uv run python paper/figures.py --list
uv run python paper/figures.py 19 20
```

This writes the two figures from §§3.4 and 3.5 to `paper/figures/`. The internal filenames date from an earlier ordering. For instance, the file for Figure 20 is `fig23-reinterpretation.pdf`. The `--list` command shows both numbers. Run `make -C paper pdf` again to include any changes in the article.

## Rebuild all 22 figures

Figures 2 and 4 use Abjad and a separate [LilyPond](https://lilypond.org/) installation for the music notation. Use Python 3.12 or later for these two figures. Make sure `lilypond` is on your path. Install `latex`, `dvipng`, `pdfcrop` and Ghostscript to reproduce the type and margins used in the paper.

```sh
uv sync --locked --extra notation
make -C paper figures
make -C paper pdf
```

The generator writes static PDFs. It uses temporary files for the engraved staves. To choose a different directory for these, set `FIGURES_SCRATCH`.

## Following the examples

| Figures | Subject |
| --- | --- |
| 1–5 | Harmonic space, octave equivalence, octave shifts and containment |
| 6–11 | Ordinal position, ghost tones, roots, breakpoints and tree diagrams |
| 12–15 | Axis permutations, paths, multipaths and shells |
| 16–18 | Direction, displacement, shared tones and step distance |
| 19–20 | Center of gravity and reinterpretation of shared tones |
| 21–22 | Decomposition and the catalogue of five-tone branches |

The [Figure 20 example](../examples/reinterpretation.py) prints the counts without drawing the figure. The [tests](../tests/test_paper.py) check the numerical examples, including the 12 connected subcollections and 8 distinct shapes in Appendix A.1.
