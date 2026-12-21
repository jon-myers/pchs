"""Generate the static PDF figures for Pitch Collections in Harmonic Space.

Run from the repository root with Python and harmonic_space installed.
Use python paper/figures.py --list for the printed figure numbers.
For example, python paper/figures.py 19 20 draws the two final examples
in §3. With no arguments, draw all figures cited in the paper.

Figures 2 and 4 use Abjad and LilyPond to engrave notation. For the text
labels, Matplotlib uses LaTeX when available, with Computer Modern as a
fallback. The captions and automatic numbering are in main.tex.
"""

from __future__ import annotations

import itertools
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from mpl_toolkits.mplot3d import proj3d  # noqa: E402

from harmonic_space import Collection, catalogue, core, procession  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "figures"

# --- shared style constants -----------------------------------------------
# Centralized so a value is never hand-entered in two places and label styling
# stays consistent across figures. Tweak here, not inline at the call sites.
LABEL_FONTSIZE = 10          # ratio labels and axis-legend prime numbers
LABEL_COLOR = "black"
LEGEND_BOX_EDGE = "0.6"      # rounded axis-legend/staff box: thin grey edge,
                             # transparent background.

# The 2020 "house style" of the §2-§3 figures (Figs 8-18): every figure sits in
# one light-grey rounded panel with a heavy black border, internal grid lines in
# the same black, small flat dots, and thin grey lattice edges.
PANEL_FACE = "#e6e7e8"
PANEL_EDGE = "black"
PANEL_LW = 2.6
PANEL_ROUND = 0.10           # corner radius, as a fraction of the panel height
DOT_SIZE = 85                # scatter size (pt^2) of a tone
EDGE_COLOR = "0.6"           # lattice edge between adjacent tones
EDGE_LW = 1.4

# Scratch dir for transient Lilypond .ly/.png files (never committed to the repo).
_SCRATCH = Path(
    os.environ.get(
        "FIGURES_SCRATCH",
        Path(tempfile.gettempdir()) / "harmonic_space_notation",
    )
)


# --- Western-notation (Lilypond) helpers ----------------------------------
# Figs 2 & 4 mix engraved staves with lattice/text panels. We build each staff
# with abjad, persist it to a .ly under the scratch dir, compile it to a cropped
# PNG with lilypond, and place that image in a matplotlib cell. This keeps the
# notation a *code* artifact (regenerated from the same pitch data the lattices
# use) rather than a checked-in image.

_NOTE_NAMES = {0: "c", 1: "cs", 2: "d", 3: "ef", 4: "e", 5: "f", 6: "fs",
               7: "g", 8: "af", 9: "a", 10: "bf", 11: "b"}


def _semitone_to_lilypond(step: int) -> str:
    """Semitones from middle ``c'`` -> an english-language Lilypond pitch name.

    ``0 -> c'``, ``12 -> c''``, ``-12 -> c``. Spelling matches the 2020 sources
    (flats for the black keys reached here: ef/bf/af; sharps cs/fs as needed).
    """
    pc = step % 12
    ticks = step // 12 + 1                       # c' is one "'"; c is zero
    name = _NOTE_NAMES[pc]
    if ticks > 0:
        return name + "'" * ticks
    return name + "," * (-ticks)


def _render_lilypond(ly_source: str, stem: str) -> np.ndarray:
    """Compile a Lilypond source string to a cropped RGBA image array.

    Writes ``<scratch>/<stem>.ly``, runs ``lilypond -dcrop`` (transparent PNG at
    200 dpi), and returns the cropped PNG read by matplotlib. Raises if lilypond
    is unavailable or compilation fails (we never silently fake the notation).
    """
    if not shutil.which("lilypond"):
        raise RuntimeError("lilypond not found on PATH; cannot engrave notation")
    _SCRATCH.mkdir(parents=True, exist_ok=True)
    ly_path = _SCRATCH / f"{stem}.ly"
    ly_path.write_text(ly_source)
    subprocess.run(
        ["lilypond", "-dcrop", "-dpixmap-format=pngalpha", "--png",
         "-dresolution=200", "-o", str(_SCRATCH / stem), str(ly_path)],
        check=True, capture_output=True,
    )
    png = _SCRATCH / f"{stem}.cropped.png"
    if not png.exists():                          # some builds drop the suffix
        png = _SCRATCH / f"{stem}.png"
    return mpimg.imread(png)


def _place_image(ax, img) -> None:
    """Show an engraved-notation image centred in an axis, no frame."""
    ax.imshow(img, interpolation="antialiased")
    ax.axis("off")


def configure_fonts() -> bool:
    """Set LaTeX-matching fonts. Returns True if usetex is active.

    Uses a real TeX install when available (matching the body font exactly),
    otherwise matplotlib's Computer Modern math fonts as a close fallback.
    """
    # The binaries must also *run*: an Intel TeX Live on an arm Mac without
    # Rosetta is on PATH but fails with "Bad CPU type", which would otherwise
    # surface as a crash on the first figure with text.
    def _runs(exe: str) -> bool:
        path = shutil.which(exe)
        if not path:
            return False
        try:
            subprocess.run([path, "--version"], capture_output=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return False
        return True

    have_tex = _runs("latex") and _runs("dvipng")
    if have_tex:
        matplotlib.rcParams.update({
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Latin Modern Roman", "CMU Serif"],
            "pgf.rcfonts": False,
        })
    else:
        matplotlib.rcParams.update({
            "text.usetex": False,
            "mathtext.fontset": "cm",
            "font.family": "serif",
        })
    return have_tex


# --- shared drawing helpers -----------------------------------------------
# The original figures were composed in Illustrator from per-panel PDFs. The
# code-driven pipeline instead draws every lattice panel with one helper and
# composes multi-panel figures with matplotlib axes placed in figure space.


class Arrow3D(FancyArrowPatch):
    """A 3D-aware arrow (matplotlib has no native one). Used for axis arrows."""

    def __init__(self, xs, ys, zs, *args, **kwargs):
        super().__init__((0, 0), (0, 0), *args, **kwargs)
        self._verts3d = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs3d, ys3d, zs3d = self._verts3d
        xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return float(np.min(zs))


def draw_lattice_panel(ax, points, *, root_color=True, point_size=26,
                       root_size=46, edge_color="0.35", edge_lw=2.2, pad=0.45,
                       elev=18, azim=-58, frame=True):
    """Draw one harmonic-space lattice into a 3D axis.

    Connects unit-distance neighbours, scatters the tones (roots in crimson when
    ``root_color``), strips the axis box, and frames to the point cloud. This is
    the single panel primitive every lattice figure (incl. fig17) is built from.
    """
    P = np.asarray(points)
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            if np.abs(P[a] - P[b]).sum() == 1:
                ax.plot(*zip(P[a], P[b]), color=edge_color, lw=edge_lw,
                        solid_capstyle="round", zorder=1)
    if root_color:
        rt = core.are_roots(P)
        ax.scatter(P[~rt, 0], P[~rt, 1], P[~rt, 2], color="black", s=point_size,
                   depthshade=False, zorder=3)
        ax.scatter(P[rt, 0], P[rt, 1], P[rt, 2], color="crimson", s=root_size,
                   depthshade=False, zorder=4)
    else:
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], color="black", s=point_size,
                   depthshade=False, zorder=3)
    ax.set_axis_off()
    if frame:
        mins, maxs = P.min(0), P.max(0)
        ax.set_xlim(mins[0] - pad, maxs[0] + pad)
        ax.set_ylim(mins[1] - pad, maxs[1] + pad)
        ax.set_zlim(mins[2] - pad, maxs[2] + pad)
        ax.set_box_aspect((maxs - mins) + 2 * pad)
        ax.view_init(elev=elev, azim=azim)
    return ax


def draw_origin_axes(ax, lo=-2, hi=3, *, tick=0.07, lw=1.3, head=24):
    """The 2020 ``make_plot(origin=True)`` look: three black axes through the
    origin from ``lo`` to ``hi``, an open arrowhead at the positive end, and a
    small cross-tick at every interior integer."""
    for k in range(3):
        a, b = np.zeros(3), np.zeros(3)
        a[k], b[k] = lo, hi
        ax.add_artist(Arrow3D(*zip(a, b), arrowstyle="->", mutation_scale=head,
                              lw=lw, color="black", zorder=0))
        for t in range(lo + 1, hi):
            if t == 0:
                continue
            for j in range(3):
                if j == k:
                    continue
                p, q = np.zeros(3), np.zeros(3)
                p[k] = q[k] = t
                p[j], q[j] = -tick, tick
                ax.plot(*zip(p, q), color="black", lw=lw, zorder=0)


def draw_house_panel(fig, rect=(0.006, 0.01, 0.988, 0.98), *, hlines=(), vlines=()):
    """The 2020 grey rounded panel that frames Figs 8-18, behind everything.

    ``rect`` is ``[x, y, w, h]`` in figure coordinates; ``hlines`` / ``vlines``
    are internal divider positions (figure coordinates) drawn edge to edge in
    the border style, as in the original grids (Figs 10, 15, 16, 17).
    """
    x, y, w, h = rect
    fw, fh = fig.get_size_inches()
    r = PANEL_ROUND * h * fh  # corner radius in inches, so corners stay round
    fig.add_artist(FancyBboxPatch(
        (x * fw, y * fh), w * fw, h * fh, transform=fig.dpi_scale_trans,
        boxstyle=f"round,pad=0,rounding_size={r}", facecolor=PANEL_FACE,
        edgecolor=PANEL_EDGE, linewidth=PANEL_LW, zorder=-10))
    for yy in hlines:
        fig.add_artist(Line2D([x, x + w], [yy, yy], transform=fig.transFigure,
                              color=PANEL_EDGE, lw=PANEL_LW * 0.75, zorder=-9))
    for xx in vlines:
        fig.add_artist(Line2D([xx, xx], [y, y + h], transform=fig.transFigure,
                              color=PANEL_EDGE, lw=PANEL_LW * 0.75, zorder=-9))


def draw_collection_panel(ax, points, *, primes, draw_points=None, octaves=None,
                          oct_generalized=False, ratios=True, colors=None,
                          ghost_visible=False, ghost_color="seagreen",
                          edge_color="grey", edge_lw=1.0, edge_alpha=0.5,
                          point_size=60, pad=0.5, elev=16, azim=-72,
                          label_size="large", label_overrides=None):
    """Draw one labelled collection into a 3D axis (the composite workhorse).

    Like :func:`draw_lattice_panel` but adds the things the §1-§3 multi-panel
    figures need: ``draw_points`` (ghost context that extends the lattice cage
    without being part of the collection), per-tone ratio labels read from
    :func:`harmonic_space.core.get_ratios` (so they honour ``octaves`` /
    ``oct_generalized``), and optional per-point ``colors``.
    """
    P = np.asarray(points)
    ghosts = None if draw_points is None else np.asarray(draw_points)
    grid = P if ghosts is None else np.concatenate([P, ghosts])
    for a in range(len(grid)):
        for b in range(a + 1, len(grid)):
            if np.abs(grid[a] - grid[b]).sum() == 1:
                ax.plot(*zip(grid[a], grid[b]), color=edge_color, lw=edge_lw,
                        alpha=edge_alpha, zorder=1)
    cols = list(colors) if colors is not None else ["black"] * len(P)
    for pt, col in zip(P, cols):
        ax.scatter(pt[0], pt[1], pt[2], color=col, depthshade=False,
                   s=point_size, zorder=3)
    if ghost_visible and ghosts is not None:
        for pt in ghosts:
            ax.scatter(pt[0], pt[1], pt[2], color=ghost_color, depthshade=False,
                       s=point_size, zorder=3)
    if ratios:
        labels = core.get_ratios(P, np.asarray(primes, dtype=float), octaves,
                                 oct_generalized)
        overrides = label_overrides or {}
        for pt, lab in zip(P, labels):
            # default: up and to the left; per-label (dx, dy, dz, ha) overrides
            # let a figure nudge a crowded label in 3D (dz is the vertical axis).
            dx, dy, dz, ha = overrides.get(lab, (-0.15, 0.25, 0.0, "right"))
            ax.text(pt[0] + dx, pt[1] + dy, pt[2] + dz, lab, color="black",
                    ha=ha, size=label_size)
    ax.set_axis_off()
    mins, maxs = grid.min(0), grid.max(0)
    ax.set_xlim(mins[0] - pad, maxs[0] + pad)
    ax.set_ylim(mins[1] - pad, maxs[1] + pad)
    ax.set_zlim(mins[2] - pad, maxs[2] + pad)
    ax.set_box_aspect((maxs - mins) + 2 * pad)
    ax.view_init(elev=elev, azim=azim)
    return ax


# --- individual figure generators ----------------------------------------
# Each returns the output Path. Filenames are hyphenated to match the .tex
# (\includegraphics) and to stay free of LaTeX's active underscore.


def fig17_branches(out_dir: Path = OUT_DIR) -> Path:
    """The 46 five-tone branches in order of decreasing shell proportion (A.3)."""
    out = out_dir / "fig17-branches.pdf"
    branches = sorted(
        ((b, core.shell_proportion(b)) for b in catalogue.enumerate_branches(5, 3)),
        key=lambda t: (-t[1], t[0].tolist()),
    )
    ncol, nrow = 6, 8
    fig = plt.figure(figsize=(13, 5.8))
    L, R, T, B = 0.006, 0.994, 0.99, 0.01
    pw, rh = (R - L) / ncol, (T - B) / nrow
    vw = 0.21 * pw                     # the narrow shell-proportion cell of each pair
    vlines = [L + k * pw + d for k in range(ncol) for d in (0, pw - vw)][1:]
    draw_house_panel(fig, (L, B, R - L, T - B),
                     hlines=[T - k * rh for k in range(1, nrow)], vlines=vlines)
    # one shared scale: the catalogue's ordinal forms all fit in 4 x 2 x 1
    ext = np.max([b.max(axis=0) for b, _ in branches], axis=0)
    lims = [(-0.3, m + 0.3) for m in ext]

    for i, (pts, proportion) in enumerate(branches):
        c, r = divmod(i, nrow)                     # column-major, as in 2020
        x0, cy = L + c * pw, T - (r + 0.5) * rh
        bw = pw - vw
        # oversized axes (a 3D axes clips to its box); nudged right because
        # the projected cube puts the origin (where every branch roots) left
        cx, w, h = x0 + 0.62 * bw, bw * 2.05, rh * 2.8
        py = cy + 0.06 * rh
        ax = fig.add_axes([cx - w / 2, py - h / 2, w, h], projection="3d")
        ax.set_facecolor("none")
        # zoom < 1 keeps the longest (4-step straight) branch inside its cell
        _decomp_panel(ax, pts, lim=lims, s=DOT_SIZE * 0.25, lw=EDGE_LW * 0.6,
                      zoom=0.88)
        fig.text(x0 + bw + vw / 2, cy, f"{proportion:.2f}".rstrip("0").rstrip("."),
                 va="center", ha="center", fontsize=11)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)  # cropped to the panel by _crop_pdf
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}  ({len(branches)} branches)")
    return out


def fig01_lattice(out_dir: Path = OUT_DIR) -> Path:
    """Figure 1: twelve tones as a 2*3*5 harmonic-space lattice with ratio labels.

    A single illustrative block (x in {-1,0,1}, y,z in {0,1}); ratios are read
    from the library so the labels stay in sync with the lattice math. Small
    arrows name the prime axes 2, 3, 5.
    """
    out = out_dir / "fig01-lattice.pdf"
    primes = core.PRIMES[:3]                      # 2, 3, 5
    xs, ys, zs = np.meshgrid([-1, 0, 1], [0, 1], [0, 1], indexing="ij")
    pts = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])
    ratios = core.get_ratios(pts, primes, string=True)

    fig = plt.figure(figsize=(9, 4.6))
    ax = fig.add_axes([0.0, 0.0, 0.84, 1.0], projection="3d")
    draw_lattice_panel(ax, pts, root_color=False, point_size=60, frame=False,
                       edge_color="0.5", edge_lw=1.5)
    for pt, r in zip(pts, ratios):
        ax.text(pt[0] - 0.1, pt[1] + 0.14, pt[2] + 0.1, r, color=LABEL_COLOR,
                ha="right", fontsize=LABEL_FONTSIZE)
    ax.set_axis_off()
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-0.4, 1.7)
    ax.set_zlim(-0.4, 1.7)
    ax.set_box_aspect((2.8, 2.1, 2.1))
    ax.view_init(elev=16, azim=-72)
    # prime-axis legend, boxed, just to the right of the block (reusable helper)
    draw_axis_legend(fig, [0.62, 0.39, 0.112, 0.22], [2, 3, 5])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


def fig03_octave_generalized(out_dir: Path = OUT_DIR) -> Path:
    """Figure 3: one collection in standard (left) vs octave-generalized (right).

    Ported from the 2020 ``standard.py`` / ``octave_generalized.py`` panels
    (primes 2,3,5). The right panel collapses the prime-2 (octave) axis and
    relabels the ratios octave-reduced.
    """
    out = out_dir / "fig03-octave-generalized.pdf"
    primes = core.PRIMES[:3]
    std_pts = np.array([[0, 0, 0], [-2, 1, 0], [-1, 1, 1], [1, 0, -1]])
    std_ghost = np.array([[0, 1, 0], [-1, 1, 0], [1, 0, 0], [0, 0, -1],
                          [-1, 0, 0], [-2, 0, 0], [-2, 1, 1], [-1, 0, -1],
                          [-2, 0, -1], [1, 1, 0], [0, 1, 1], [1, 1, 1]])
    og_pts = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, -1]])
    og_ghost = np.array([[0, 1, -1], [0, 0, 1]])
    # one colour per tone, carried across both panels so the standard tone and
    # its octave-generalized image read as the same voice (1:1, 3, 15, 1/5).
    tone_colors = ["dodgerblue", "firebrick", "black", "seagreen"]

    fig = plt.figure(figsize=(11, 5))
    axL = fig.add_axes([0.02, 0.08, 0.44, 0.86], projection="3d")
    draw_collection_panel(axL, std_pts, primes=primes, draw_points=std_ghost,
                          colors=tone_colors)
    # the octave-generalized lattice is a thin column; a narrower box centred just
    # right of the arrow head sits it as close to the arrow as the standard panel
    # is on the left, freeing the right side for the axis key.
    axR = fig.add_axes([0.46, 0.08, 0.34, 0.86], projection="3d")
    draw_collection_panel(axR, og_pts, primes=primes, draw_points=og_ghost,
                          oct_generalized=True, colors=tone_colors)
    # a long, clearly directional arrow from the standard panel to its image
    arrow = FancyArrowPatch((0.435, 0.5), (0.565, 0.5), transform=fig.transFigure,
                            arrowstyle="-|>", mutation_scale=28, lw=2.6,
                            color="black", shrinkA=0, shrinkB=0)
    fig.add_artist(arrow)
    # axis keys: full 2/3/5 at the top-right of the standard panel, and an
    # octave-generalized 3/5 key at the top-right of the collapsed panel.
    lw = 0.055
    lh = lw * 11 / 5 * 1.15
    draw_axis_legend(fig, [0.40, 0.60, lw, lh], primes)
    draw_axis_legend(fig, [0.70, 0.60, lw, lh], primes[1:])

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


def fig05_harmonic_series(out_dir: Path = OUT_DIR) -> Path:
    """Figure 5: harmonic series of 10, 30, 50 Hz fundamentals, showing containment.

    Each series' partials are vertical lines on a shared log-frequency axis; the
    30 Hz (3x) and 50 Hz (5x) series fall entirely within the 10 Hz series.
    """
    out = out_dir / "fig05-harmonic-series.pdf"
    h = np.arange(1, 37)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.vlines(h * 1, 1, 2, color="black")     # 10 Hz series
    ax.vlines(h * 3, 0, 1, color="red")       # 30 Hz series (3x)
    ax.vlines(h * 5, 2, 3, color="green")     # 50 Hz series (5x)
    ax.set_xscale("log")
    ax.set_xlim(0.9, 37)
    ticks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 36]
    ax.set_xticks(ticks)
    ax.set_xticklabels([t * 10 for t in ticks])
    ax.set_yticks([])
    ax.set_xlabel("frequency (Hz)")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


def fig_ghost_tones(out_dir: Path = OUT_DIR) -> Path:
    """Gaps and ghost tones (section 2.3): two unconnected collections, each
    shown alone and then with every minimal set of ghost tones that connects it.

    Row 1: 1/1 and 15/8 -- one ghost tone, two ways (3/2 or 5/4).
    Row 2: 1/1, 7/4, 45/32 -- two ghost tones, three ways.
    Primes [3, 5, 7], octave-generalized labels. Sounded tones are black dots;
    ghost tones are hollow grey dots, and any lattice step touching a ghost tone
    is dashed. A faint cage of the bounding box gives depth; the axis key matches
    the house legend.
    """
    out = out_dir / "fig-ghost-tones.pdf"
    primes = np.array([3.0, 5.0, 7.0])
    rows = [np.array([[0, 0, 0], [1, 1, 0]]),
            np.array([[0, 0, 0], [0, 0, 1], [2, 1, 0]])]
    ncol = 4
    fig = plt.figure(figsize=(12, 6.6))
    cell_w, cell_h = 1.0 / ncol, 0.5

    def _label(pt):
        return core.get_ratios(np.array([pt]), primes, None, True)[0]

    def _panel(ax, sounded, ghosts, frame_pts):
        S = [tuple(int(v) for v in p) for p in sounded]
        G = [tuple(int(v) for v in p) for p in ghosts]
        F = np.asarray(frame_pts)
        mins, maxs = F.min(0), F.max(0)
        # faint cage: every unit lattice step inside the bounding box
        box = list(itertools.product(*[range(int(mins[k]), int(maxs[k]) + 1)
                                       for k in range(3)]))
        for a in box:
            for k in range(3):
                b = list(a)
                b[k] += 1
                b = tuple(b)
                if b in box:
                    ax.plot(*zip(a, b), color="0.86", lw=0.8, zorder=0)
        allp = S + G
        for a in range(len(allp)):
            for b in range(a + 1, len(allp)):
                if sum(abs(x - y) for x, y in zip(allp[a], allp[b])) == 1:
                    ghostly = allp[a] in G or allp[b] in G
                    ax.plot(*zip(allp[a], allp[b]),
                            color="0.5" if ghostly else "0.2",
                            lw=1.7 if ghostly else 2.4,
                            ls=(0, (3, 2.2)) if ghostly else "-", zorder=1)
        for pt in S:
            ax.scatter(*pt, color="black", s=72, depthshade=False, zorder=3)
            ax.text(pt[0] - 0.08, pt[1], pt[2] + 0.22, _label(pt),
                    ha="right", size=LABEL_FONTSIZE + 2, color="black")
        for pt in G:
            ax.scatter(*pt, facecolor="white", edgecolor="0.4", linewidth=1.7,
                       s=72, depthshade=False, zorder=3)
            ax.text(pt[0] + 0.08, pt[1], pt[2] - 0.38, _label(pt),
                    ha="left", size=LABEL_FONTSIZE + 1, color="0.4")
        pad = 0.45
        ax.set_xlim(mins[0] - pad, maxs[0] + pad)
        ax.set_ylim(mins[1] - pad, maxs[1] + pad)
        ax.set_zlim(mins[2] - pad, maxs[2] + pad)
        ax.set_box_aspect((maxs - mins) + 2 * pad)
        ax.view_init(elev=16, azim=-72)
        ax.set_axis_off()

    for r, P in enumerate(rows):
        comps = sorted(sorted(c) for c in core.minimal_completions(P))
        frame = np.concatenate([P] + [np.array(c) for c in comps])
        frame = np.concatenate([frame, [[0, 0, 0], [frame[:, 0].max(),
                                                    frame[:, 1].max(), 1]]])
        y0 = 1 - (r + 1) * cell_h
        for c, ghosts in enumerate([[]] + comps):
            ax = fig.add_axes([c * cell_w, y0 + 0.01, cell_w, cell_h - 0.02],
                              projection="3d")
            ax.set_facecolor("none")
            _panel(ax, P, ghosts, frame)
        fig.add_artist(Line2D([cell_w, cell_w], [y0 + 0.05, y0 + cell_h - 0.05],
                              transform=fig.transFigure, color="0.6", lw=1.0))
    fig.add_artist(Line2D([0.02, 0.98], [0.5, 0.5], transform=fig.transFigure,
                          color="0.6", lw=1.0))
    draw_axis_legend(fig, [0.905, 0.80, 0.075, 0.15], [3, 5, 7])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig07_roots(out_dir: Path = OUT_DIR) -> Path:
    """Three collections (§2.4) with their root tones coloured.

    Ported from the 2020 ``figure_7.py`` (chords A, B, C, primes 2,3,5), in its
    original design: each chord on the origin axes (-2..3, ticked), the 2020
    camera (elev 16, azim -72), one shared cubic scale across panels, and a
    plain black frame around the row. Roots are coloured crimson via
    :func:`core.are_roots`, all other tones black.
    """
    out = out_dir / "fig07-roots.pdf"
    A = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 1]])
    B = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 1], [2, 1, 1]])
    C = np.array([[2, 0, 1], [2, 1, 1], [0, 1, 1], [1, 1, 1], [2, 1, 0],
                  [1, 1, 2], [1, 2, 2]])
    chords = [A, B, C]
    lo, hi = -2, 3

    fig = plt.figure(figsize=(13, 4.4))
    for i, pts in enumerate(chords):
        ax = fig.add_axes([0.01 + i / 3, 0.0, 1 / 3 - 0.02, 1.0], projection="3d")
        ax.set_facecolor("none")
        draw_origin_axes(ax, lo, hi)
        draw_lattice_panel(ax, pts, point_size=150, root_size=150,
                           edge_color="0.78", edge_lw=1.6, frame=False)
        for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            setlim(lo, hi)
        ax.set_box_aspect((1, 1, 0.75), zoom=1.5)  # 2020's 4:4:3 default box
        ax.view_init(elev=16, azim=-72)
    fig.add_artist(plt.Rectangle((0.005, 0.03), 0.99, 0.94, transform=fig.transFigure,
                                 fill=False, lw=2.2, edgecolor="black"))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


def fig11_transpositions(out_dir: Path = OUT_DIR) -> Path:
    """The six axis permutations of one 3D branch.

    ``core.axis_permutations`` returns the 3! = 6 axis-permuted copies of the
    branch. Each is drawn in its own panel (2x3) with the root crimson.
    """
    out = out_dir / "fig11-transpositions.pdf"
    branch = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0],
                       [1, 1, 1], [2, 1, 1]])
    transpositions = core.axis_permutations(branch)

    fig = plt.figure(figsize=(11, 5.4))
    draw_house_panel(fig)
    lim = (-0.2, 2.2)  # one shared cube, so the six read at the same scale
    for i, pts in enumerate(transpositions):
        r, c = divmod(i, 3)
        # oversized, overlapping axes centred on each grid cell: a 3D axes clips
        # to its own box, so the box must be roomier than the drawing
        cx, cy, w, h = 0.19 + c * 0.31, 0.78 - r * 0.47, 0.42, 0.62
        ax = fig.add_axes([cx - w / 2, cy - h / 2, w, h], projection="3d")
        ax.set_facecolor("none")
        draw_lattice_panel(ax, pts, point_size=DOT_SIZE, root_size=DOT_SIZE,
                           edge_color=EDGE_COLOR, edge_lw=EDGE_LW, frame=False)
        for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            setlim(*lim)
        ax.set_box_aspect((1, 1, 0.75), zoom=1.15)  # 2020's 4:4:3 default box
        ax.view_init(elev=16, azim=-72)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)  # cropped to the panel by _crop_pdf
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}  "
          f"({len(transpositions)} axis permutations)")
    return out


def _draw_shell_panel(ax, shell, pts, *, lim, shell_color="seagreen", zoom=1.15,
                      elev=16, azim=-72):
    """Draw a branch (black, root crimson) over its shell (green), 2020 style.

    Shell: green tones and thin translucent green edges. Branch: thin dark-grey
    edges and black tones drawn on top (so a shell tone the branch occupies
    reads black). ``lim`` = (per-axis mins, per-axis maxs), shared by every
    panel of a figure so they all have one scale.
    """
    P = np.asarray(pts)
    S = np.asarray(shell)
    ax.set_facecolor("none")
    ax.computed_zorder = False  # draw in the order given: shell, then branch
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            if np.abs(S[a] - S[b]).sum() == 1:
                ax.plot(*zip(S[a], S[b]), color=shell_color, lw=EDGE_LW * 0.8,
                        alpha=0.45, zorder=1)
    ax.scatter(S[:, 0], S[:, 1], S[:, 2], color=shell_color, s=DOT_SIZE,
               depthshade=False, zorder=2)
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            if np.abs(P[a] - P[b]).sum() == 1:
                ax.plot(*zip(P[a], P[b]), color="0.25", lw=EDGE_LW, zorder=3)
    rt = core.are_roots(P)
    ax.scatter(P[~rt, 0], P[~rt, 1], P[~rt, 2], color="black", s=DOT_SIZE,
               depthshade=False, zorder=4)
    ax.scatter(P[rt, 0], P[rt, 1], P[rt, 2], color="crimson", s=DOT_SIZE,
               depthshade=False, zorder=5)
    ax.set_axis_off()
    lo, hi = np.asarray(lim[0], float), np.asarray(lim[1], float)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    # 2020 matplotlib's default 4:4:3 box: z drawn at 3/4 scale
    ax.set_box_aspect((hi - lo) * [1, 1, 0.75], zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    return ax


def fig12_transposition_shell(out_dir: Path = OUT_DIR) -> Path:
    """Four branches sharing a permutation shell.

    Each branch (rooted at the origin) sits inside its permutation shell
    (``core.permutation_shell``), drawn green, matching ``plot.make_shell_plot``.
    """
    out = out_dir / "fig12-transposition-shell.pdf"
    points_A = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [1, 1, 1]])
    points_B = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1],
                         [1, 2, 0], [2, 1, 0]])
    points_C = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 1],
                         [2, 0, 1]])
    points_D = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [1, 1, 1],
                         [0, 0, 1], [0, 1, 1]])
    branches = [points_A, points_B, points_C, points_D]
    shells = [core.permutation_shell(pts) for pts in branches]
    allpts = np.concatenate(shells)
    lim = (allpts.min(0) - 0.2, allpts.max(0) + 0.2)  # shared: one scale

    fig = plt.figure(figsize=(14, 3.1))
    draw_house_panel(fig)
    for i, (pts, shell) in enumerate(zip(branches, shells)):
        # oversized, overlapping axes centred on each cell (a 3D axes clips to
        # its own box)
        cx, cy, w, h = 0.14 + i * 0.243, 0.55, 0.30, 1.08
        ax = fig.add_axes([cx - w / 2, cy - h / 2, w, h], projection="3d")
        _draw_shell_panel(ax, shell, pts, lim=lim, zoom=1.05)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)  # cropped to the panel by _crop_pdf
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


def fig13_paths(out_dir: Path = OUT_DIR) -> Path:
    """Every path origin->[1,1,2], plus the multipath.

    Left block: each of the ``core.paths_to_point([1,1,2])`` paths in its own
    cell (the interval's two end tones black, the path a thin grey line through
    the unsounded intermediate points), in the 2020 figure's order. Right,
    past a divider: the combined multipath (green), the union of all paths
    (``core.multipath`` of the interval). One long house panel.
    """
    out = out_dir / "fig13-paths.pdf"
    point = np.array([1, 1, 2])
    paths = core.paths_to_point(point)            # (n_paths, n_steps, 3)
    n = len(paths)

    interval = np.array([[0, 0, 0], point])
    shell = core.multipath(*interval)
    lo, hi = np.zeros(3) - 0.15, point + 0.15       # shared: one scale

    def _frame(ax):
        ax.set_axis_off()
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        # 2020 matplotlib's default 4:4:3 box: z drawn at 3/4 scale
        ax.set_box_aspect((hi - lo) * [1, 1, 0.75], zoom=0.9)
        ax.view_init(elev=16, azim=-72)

    # one long panel: the n paths, a divider, then the multipath cell at right
    fig = plt.figure(figsize=(16, 2.0))
    split = 0.905                                   # divider x (figure coords)
    draw_house_panel(fig, vlines=(split,))
    pitch = (split - 0.02) / n
    # the 2020 figure's order: lexicographic in the axis of each step, highest
    # axis first (z,z,y,x; z,z,x,y; z,y,z,x; ... x,y,z,z)
    steps = [tuple(-int(np.argmax(d)) for d in np.diff(p, axis=0)) for p in paths]
    paths = [paths[j] for j in sorted(range(n), key=lambda j: steps[j])]
    for i, path in enumerate(paths):
        cx, w = 0.02 + (i + 0.5) * pitch, pitch * 1.6
        ax = fig.add_axes([cx - w / 2, 0.02, w, 0.96], projection="3d")
        ax.set_facecolor("none")
        # the ordered path as a thin grey polyline; only the two ends are tones
        ax.plot(path[:, 0], path[:, 1], path[:, 2], color=EDGE_COLOR,
                lw=EDGE_LW, zorder=1)
        ends = path[[0, -1]]
        ax.scatter(ends[:, 0], ends[:, 1], ends[:, 2], color="black",
                   s=DOT_SIZE, depthshade=False, zorder=3)
        _frame(ax)
    # right cell: the multipath (green) between the two black end tones
    cx, w = (split + 0.994) / 2, pitch * 1.6
    axS = fig.add_axes([cx - w / 2, 0.02, w, 0.96], projection="3d")
    axS.set_facecolor("none")
    for a in range(len(shell)):
        for b in range(a + 1, len(shell)):
            if np.abs(shell[a] - shell[b]).sum() == 1:
                axS.plot(*zip(shell[a], shell[b]), color=EDGE_COLOR,
                         lw=EDGE_LW, zorder=1)
    inner = np.array([p for p in shell.tolist()
                      if p != [0, 0, 0] and p != point.tolist()])
    axS.scatter(inner[:, 0], inner[:, 1], inner[:, 2], color="seagreen",
                s=DOT_SIZE, depthshade=False, zorder=2)
    axS.scatter(interval[:, 0], interval[:, 1], interval[:, 2], color="black",
                s=DOT_SIZE, depthshade=False, zorder=3)
    _frame(axS)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)  # cropped to the panel by _crop_pdf
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}  ({n} paths)")
    return out


def fig14_multipath_shell(out_dir: Path = OUT_DIR) -> Path:
    """Three branches sharing a multipath shell.

    Branch tones black, root crimson, multipath shell green.
    """
    out = out_dir / "fig14-multipath-shell.pdf"
    points_A = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1], [2, 1, 1],
                         [3, 1, 1], [2, 1, 2]])
    points_B = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 0, 1], [2, 0, 2],
                         [2, 1, 2], [3, 0, 0], [3, 1, 0], [3, 1, 1]])
    points_C = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 1],
                         [3, 1, 1], [2, 1, 2]])
    branches = [points_A, points_B, points_C]
    shells = [core.multipath_shell(pts) for pts in branches]
    allpts = np.concatenate(shells)
    lim = (allpts.min(0) - 0.2, allpts.max(0) + 0.2)  # shared: one scale

    fig = plt.figure(figsize=(14, 3.1))
    draw_house_panel(fig)
    for i, (pts, shell) in enumerate(zip(branches, shells)):
        # oversized, overlapping axes centred on each cell (a 3D axes clips to
        # its own box)
        cx, cy, w, h = 0.19 + i * 0.31, 0.53, 0.46, 1.0
        ax = fig.add_axes([cx - w / 2, cy - h / 2, w, h], projection="3d")
        _draw_shell_panel(ax, shell, pts, lim=lim, zoom=1.1)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)  # cropped to the panel by _crop_pdf
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


# Breakpoints can coincide with other roles or be unsounded.
ROLE_COLORS = {"root": "crimson", "extremity": "mediumseagreen",
               "root_breakpoint": "mediumorchid",
               "extremity_breakpoint": "cornflowerblue"}


def _draw_breakpoint_panel(ax, points, *, kind, lim):
    """Draw one chord with its breakpoints, in the
    2020 house style (small flat dots, thin grey edges, shared cube ``lim``).

    ``kind='root'``: roots crimson, root breakpoints purple (the pairwise
    **join** = coordinate-wise max of each root pair). ``kind='extremity'``:
    extremities green, extremity breakpoints blue (the pairwise **meet** =
    coordinate-wise min). A breakpoint that is *absent* from the chord is a
    **ghost**: a hollow dot in the breakpoint colour with thin dashed links to
    the source tones whose join/meet it is. Roles are non-exclusive: a tone that
    is both a source and a present breakpoint is drawn in the breakpoint colour
    with a thin ring of the source colour.

    Everything is read live: :func:`core.are_roots` / :func:`core.are_extremities`
    and :func:`core.root_breakpoints` / :func:`core.extremity_breakpoints`.
    """
    P = np.asarray(points)
    if kind == "root":
        is_src, bps = core.are_roots(P), core.root_breakpoints(P)
    else:
        is_src, bps = core.are_extremities(P), core.extremity_breakpoints(P)
    src_color, bp_color = ROLE_COLORS[kind], ROLE_COLORS[f"{kind}_breakpoint"]
    present_bp = {bp.point for bp in bps if bp.present}

    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            if np.abs(P[a] - P[b]).sum() == 1:
                ax.plot(*zip(P[a], P[b]), color=EDGE_COLOR, lw=EDGE_LW, zorder=1)
    for pt, src in zip(P, is_src):
        bp = tuple(int(x) for x in pt) in present_bp
        col = bp_color if bp else src_color if src else "black"
        ax.scatter(*pt, color=col, s=DOT_SIZE, depthshade=False, zorder=3,
                   edgecolors=src_color if (bp and src) else "none", linewidths=1.5)
    for bp in bps:
        if bp.present:
            continue
        g = np.array(bp.point)
        for s in bp.sources:
            ax.plot(*zip(g, np.array(s)), color=EDGE_COLOR, lw=EDGE_LW * 0.8,
                    ls=(0, (3, 2)), zorder=1)
        ax.scatter(*g, facecolors=PANEL_FACE, edgecolors=bp_color, s=DOT_SIZE,
                   linewidths=1.8, depthshade=False, zorder=4)

    _set_shared_box(ax, lim, zoom=1.12)
    return ax


def _set_shared_box(ax, lim, zoom=1.0):
    """Frame a 3D axes to ``lim`` = (mins, maxs) per axis with an isotropic box,
    so every panel of a figure shares one scale yet sits centred in its cell."""
    lo, hi = lim
    ax.set_axis_off()
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.asarray(hi) - np.asarray(lo), zoom=zoom)
    ax.view_init(elev=16, azim=-72)


def _shared_lim(chords, pad=0.3):
    """Per-axis (mins, maxs) over all of a figure's chords, padded."""
    allp = np.concatenate([np.asarray(c) for c in chords])
    return allp.min(0) - pad, allp.max(0) + pad


def _breakpoint_figure(out, chords, kind):
    """One row of chords in the house panel (Figs 9 and 10), at one shared scale."""
    lim = _shared_lim(chords)
    n = len(chords)
    fig = plt.figure(figsize=(13, 2.7))
    draw_house_panel(fig)
    for i, pts in enumerate(chords):
        cx, w = (i + 0.5) / n, 1.6 / n  # oversized: a 3D axes clips to its box
        ax = fig.add_axes([cx - w / 2, -0.15, w, 1.3], projection="3d")
        ax.set_facecolor("none")
        _draw_breakpoint_panel(ax, pts, kind=kind, lim=lim)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)  # cropped to the panel by _crop_pdf
    plt.close(fig)


def fig08_root_breakpoints(out_dir: Path = OUT_DIR) -> Path:
    """Root breakpoints (§2.5), with ghost breakpoints drawn as hollow dots.
    * A -- two roots, one present join;
    * B -- three roots whose joins all coincide on one present tone;
    * C -- three roots: two present joins and one **ghost**, (2,1,0);
    * D -- three roots with three distinct present joins.
    """
    out = out_dir / "fig08-root-breakpoints.pdf"
    A = np.array([[2, 2, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [2, 1, 1], [2, 0, 1]])
    B = np.array([[3, 2, 0], [0, 1, 1], [1, 1, 1], [2, 1, 1], [3, 1, 0], [3, 1, 1],
                  [3, 0, 1]])
    C = np.array([[0, 2, 1], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1], [2, 0, 0],
                  [2, 0, 1]])
    D = np.array([[0, 2, 1], [1, 2, 1], [2, 2, 1], [1, 1, 0], [2, 1, 0], [2, 1, 1],
                  [2, 0, 0]])
    _breakpoint_figure(out, [A, B, C, D], "root")
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


def fig09_extremity_breakpoints(out_dir: Path = OUT_DIR) -> Path:
    """Extremity breakpoints (§2.7) in blue, with extremities in green."""
    out = out_dir / "fig09-extremity-breakpoints.pdf"
    A = np.array([[1, 2, 1], [0, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 0, 1],
                  [2, 0, 1]])
    B = np.array([[1, 2, 0], [0, 1, 1], [1, 1, 0], [1, 1, 1], [2, 1, 0], [1, 1, 2],
                  [1, 0, 1]])
    C = np.array([[1, 2, 0], [1, 1, 0], [1, 1, 1], [0, 0, 1], [1, 0, 0], [1, 0, 1],
                  [2, 0, 0]])
    D = np.array([[0, 1, 0], [0, 1, 1], [1, 1, 0], [2, 1, 0], [0, 0, 1], [1, 0, 0],
                  [1, 0, 1]])
    _breakpoint_figure(out, [A, B, C, D], "extremity")
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


# --- tree diagrams (fig 11) ------------------------------------------------
# ``plot.plot_tree`` needs networkx + graphviz (absent here) and ``plot_basic_hsl``
# passes its args to ``make_plot`` in the wrong order (it crashes). So we replicate
# both drawings directly: the lattice with non-exclusive role colours, and a tree
# laid out by containment depth using ``core``-derived edges.


def _role_colors(points, kind):
    """Per-tone colour list for a role ``kind`` (matching plot.get_colors but
    drawn live, and allowing the overlapping-role pairings in §2.8)."""
    P = np.asarray(points)
    if kind == "root_extremity":
        base, hi, hi_c = core.are_roots(P), core.are_extremities(P), "mediumseagreen"
        lo_c = "crimson"
    elif kind == "root_breakpoint":
        base, hi, hi_c = core.are_roots(P), core.are_root_breakpoints(P), "mediumorchid"
        lo_c = "crimson"
    elif kind == "extremity_breakpoint":
        base, hi = core.are_extremities(P), core.are_extremity_breakpoints(P)
        hi_c, lo_c = "royalblue", "mediumseagreen"
    else:
        raise ValueError(kind)
    cols = ["black"] * len(P)
    for i in range(len(P)):
        if base[i]:
            cols[i] = lo_c
        if hi[i]:
            cols[i] = hi_c
    return cols


def _draw_role_lattice(ax, points, kind, *, lim):
    """Lattice panel coloured by role (non-exclusive), house style, shared ``lim``."""
    P = np.asarray(points)
    cols = _role_colors(P, kind)
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            if np.abs(P[a] - P[b]).sum() == 1:
                ax.plot(*zip(P[a], P[b]), color=EDGE_COLOR, lw=EDGE_LW, zorder=1)
    for pt, col in zip(P, cols):
        ax.scatter(*pt, color=col, s=DOT_SIZE, depthshade=False, zorder=3)
    _set_shared_box(ax, lim, zoom=1.1)


def _tree_layout(points):
    """Positions for ``plot.plot_tree``'s containment tree, graphviz-``dot`` style.

    Edges come from :func:`plot.create_tree_edges`: one per unit lattice step,
    directed from the contained (higher) tone to the containing (lower) one. As
    in ``dot``, a node's rank is the longest directed path reaching it, so the
    tones that contain nothing (extremities) sit on the top rank and the chain
    descends to the roots at the bottom, as in the 2020 figure. Within a rank,
    a few barycentre sweeps order the nodes to avoid edge crossings.
    Returns ``(edges, {node: (x, y)})``.
    """
    from harmonic_space import plot as _plot
    P = np.asarray(points)
    edges = _plot.create_tree_edges(P)          # (contained, container) pairs
    into: dict[int, list] = {i: [] for i in range(len(P))}
    for lo, hi in edges:
        into[hi].append(lo)
    rank: dict[int, int] = {}

    def _r(i):
        if i not in rank:
            rank[i] = 0 if not into[i] else 1 + max(_r(j) for j in into[i])
        return rank[i]

    for i in range(len(P)):
        _r(i)
    # dot then ranks to minimise total edge length (network simplex), which
    # lowers e.g. a source whose only long edge spans two ranks. Trees here are
    # tiny, so shift every node subset up/down while that strictly helps.
    n = len(P)

    def _cost(r):
        if any(r[hi] < r[lo] + 1 for lo, hi in edges):
            return None
        return sum(r[hi] - r[lo] for lo, hi in edges)

    best = _cost(rank)
    improved = True
    while improved:
        improved = False
        for mask in range(1, 2 ** n - 1):
            for step in (1, -1):
                trial = {i: rank[i] + (step if mask >> i & 1 else 0) for i in range(n)}
                c = _cost(trial)
                if c is not None and c < best:
                    rank, best, improved = trial, c, True
    lo_rank = min(rank.values())
    rank = {i: r - lo_rank for i, r in rank.items()}
    levels: dict[int, list] = {}
    for i in sorted(range(len(P)), key=lambda k: tuple(P[k])):
        levels.setdefault(rank[i], []).append(i)
    nbrs: dict[int, list] = {i: [] for i in range(len(P))}
    for a, b in edges:
        nbrs[a].append(b)
        nbrs[b].append(a)
    order = {i: j for nodes in levels.values() for j, i in enumerate(nodes)}
    for _ in range(4):                           # barycentre crossing reduction
        for lvl in sorted(levels):
            def bary(i, lvl=lvl):
                adj = [order[j] for j in nbrs[i] if rank[j] != lvl]
                return sum(adj) / len(adj) if adj else order[i]
            levels[lvl].sort(key=bary)
            order.update({i: j for j, i in enumerate(levels[lvl])})
    # x, top-down, in columns (approximating dot's straight-chain placement): a
    # node with one parent sits under it (siblings spread about it), a node with
    # several parents sits at their mean, and a source that starts below the top
    # rank opens a new column to the right. Then unit spacing is enforced.
    x: dict[int, float] = {}
    for lvl in sorted(levels):
        nodes = levels[lvl]
        want: dict[int, float] = {}
        kids: dict[int, list] = {}
        new_cols = []
        for i in nodes:
            ups = [j for j in nbrs[i] if rank[j] < lvl]
            if len(ups) == 1:
                kids.setdefault(ups[0], []).append(i)
            elif ups:
                want[i] = sum(x[j] for j in ups) / len(ups)
            else:
                new_cols.append(i)
        for p, ks in kids.items():
            for k, i in enumerate(ks):
                want[i] = x[p] + k - (len(ks) - 1) / 2.0
        edge = max([*want.values(), *x.values()], default=-1.0)
        for k, i in enumerate(new_cols):
            want[i] = edge + 1 + k
        placed = None
        for i in sorted(nodes, key=lambda i: want[i]):
            placed = want[i] if placed is None else max(want[i], placed + 1)
            x[i] = placed
    mid = (max(x.values()) + min(x.values())) / 2
    pos = {i: (x[i] - mid, -rank[i]) for i in range(n)}
    return edges, pos


def _draw_tree(ax, points, kind, *, xlim, ylim):
    """Replicate ``plot.plot_tree``: the containment tree, nodes coloured by role,
    in the house dot/edge weights; ``xlim``/``ylim`` are shared across trees."""
    P = np.asarray(points)
    cols = _role_colors(P, kind)
    edges, pos = _tree_layout(P)
    for lo, hi in edges:
        ax.plot([pos[lo][0], pos[hi][0]], [pos[lo][1], pos[hi][1]],
                color=EDGE_COLOR, lw=EDGE_LW, zorder=1)
    for i in range(len(P)):
        ax.scatter(*pos[i], color=cols[i], s=DOT_SIZE, zorder=2)
    ax.set_axis_off()
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")


def fig10_tree_diagrams(out_dir: Path = OUT_DIR) -> Path:
    """Tree diagrams (§2.8) of three collections as lattices (above) and tree diagrams (below).

    Each column highlights a *pair* of roles, drawn with non-exclusive colouring
    so a tone holding two roles shows both:

    * left   -- roots (red) with extremities (green);
    * middle -- roots (red) with root breakpoints (purple);
    * right  -- extremities (green) with extremity breakpoints (blue).

    Each layout uses the lattice adjacency from create_tree_edges.
    """
    out = out_dir / "fig10-tree-diagrams.pdf"
    left = np.array([[2, 2, 0], [3, 2, 0], [1, 1, 1], [2, 1, 0], [2, 1, 1],
                     [0, 0, 1], [1, 0, 1]])
    middle = np.array([[0, 2, 1], [0, 1, 1], [0, 0, 1], [1, 0, 1], [2, 0, 0],
                       [2, 0, 1], [3, 0, 0]])
    right = np.array([[1, 2, 1], [0, 1, 1], [1, 1, 0], [1, 1, 1], [2, 1, 1],
                      [3, 1, 1], [1, 0, 1]])
    cols = [(left, "root_extremity"), (middle, "root_breakpoint"),
            (right, "extremity_breakpoint")]

    lim = _shared_lim([c for c, _ in cols])
    layouts = [_tree_layout(c)[1] for c, _ in cols]
    half_w = max(abs(x) for lay in layouts for x, _ in lay.values()) + 0.6
    depth = max(-y for lay in layouts for _, y in lay.values())
    xlim, ylim = (-half_w, half_w), (-depth - 0.5, 0.5)

    fig = plt.figure(figsize=(12, 6.2))
    x0, y0, w, h = 0.006, 0.01, 0.988, 0.98      # draw_house_panel's default rect
    split = y0 + h * 0.58                          # lattices above, trees below
    draw_house_panel(fig, hlines=[split], vlines=[x0 + w / 3, x0 + 2 * w / 3])
    for i, (pts, kind) in enumerate(cols):
        cx = x0 + w * (i + 0.5) / 3
        axL = fig.add_axes([cx - 0.25, split - 0.05, 0.5, (y0 + h - split) + 0.1],
                           projection="3d")
        axL.set_facecolor("none")
        _draw_role_lattice(axL, pts, kind, lim=lim)
        axT = fig.add_axes([cx - w / 6 + 0.02, y0 + 0.04, w / 3 - 0.04,
                            split - y0 - 0.08])
        axT.set_facecolor("none")
        _draw_tree(axT, pts, kind, xlim=xlim, ylim=ylim)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)  # cropped to the panel by _crop_pdf
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


def _decomp_panel(ax, pts, *, context=None, lim=(-0.2, 2.2), s=DOT_SIZE,
                  lw=EDGE_LW, zoom=1.0, elev=16, azim=-72):
    """One house-style lattice panel for figs 15-16 (root crimson).

    ``context`` is an optional enclosing point set (fig15's full branch): its
    tones and edges not in ``pts`` are drawn greyed out behind it, as in the
    2020 original. Every panel shares the cube ``lim`` so one figure reads at
    one scale.
    """
    P = np.asarray(pts)
    member = {tuple(p) for p in P.tolist()}
    if context is not None:
        Q = np.asarray(context)
        ghost = np.array([tuple(q) not in member for q in Q.tolist()])
        for a in range(len(Q)):
            for b in range(a + 1, len(Q)):
                if (np.abs(Q[a] - Q[b]).sum() == 1
                        and (ghost[a] or ghost[b])):
                    ax.plot(*zip(Q[a], Q[b]), color="0.8", lw=lw, zorder=1)
        ax.scatter(*Q[ghost].T, color="0.6", s=s, depthshade=False, zorder=2)
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            if np.abs(P[a] - P[b]).sum() == 1:
                ax.plot(*zip(P[a], P[b]), color=EDGE_COLOR, lw=lw, zorder=1)
    rt = core.are_roots(P)
    ax.scatter(*P[~rt].T, color="black", s=s, depthshade=False, zorder=3)
    ax.scatter(*P[rt].T, color="crimson", s=s, depthshade=False, zorder=4)
    ax.set_axis_off()
    lims = [lim] * 3 if np.ndim(lim) == 1 else list(lim)
    for setlim, lm in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lims):
        setlim(*lm)
    # equal units, with the vertical squashed to 3/4 like the 2020 plots (the
    # old matplotlib 4:4:3 default box)
    spans = np.array([hi - lo for lo, hi in lims], dtype=float) * (1, 1, 0.75)
    ax.set_box_aspect(spans, zoom=zoom)
    ax.view_init(elev=elev, azim=azim)


def fig15_branch_decomposition(out_dir: Path = OUT_DIR) -> Path:
    """Appendix A.1: a branch, its full decomposition, and the unique
    decomposition in ordinal position.

    The 2020 branch and layout (orig. ``figure_12.py``): a five-tone branch.
    Top block: every connected subset of at least two tones (``core.decomposition``; 12, the
    first being the branch itself), each drawn inside the full branch with the
    tones it leaves out greyed. Bottom block, below a divider: the **unique**
    shapes (``core.unique_decomposition``; 8), each in ordinal form.
    """
    out = out_dir / "fig15-branch-decomposition.pdf"
    branch = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [1, 1, 0], [1, 1, 1]])
    full = core.decomposition(branch)
    unique = sorted(core.unique_decomposition(branch), key=lambda a: -len(a))

    ncol = 4
    rows_full, rows_uniq = -(-len(full) // ncol), -(-len(unique) // ncol)
    nrow = rows_full + rows_uniq
    fig = plt.figure(figsize=(7, 7 * nrow / ncol * 0.78))
    top, bot = 0.975, 0.025
    rh = (top - bot) / nrow
    draw_house_panel(fig, hlines=[top - rows_full * rh])
    # every panel spans the branch's own extent, so all twenty share one scale
    # (ordinal forms of its sub-branches never exceed it)
    lims = [(-0.25, m + 0.25) for m in branch.max(axis=0)]

    def _cell(i, row0, pts, context=None):
        r, c = divmod(i, ncol)
        cx, cy = 0.14 + c * 0.24, top - (row0 + r + 0.5) * rh
        w, h = 0.30, rh * 1.3
        ax = fig.add_axes([cx - w / 2, cy - h / 2, w, h], projection="3d")
        ax.set_facecolor("none")
        _decomp_panel(ax, pts, context=context, lim=lims, s=DOT_SIZE * 0.4,
                      lw=EDGE_LW * 0.7)

    for i, pts in enumerate(full):
        _cell(i, 0, pts, context=branch)
    for i, pts in enumerate(unique):
        _cell(i, rows_full, pts)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)  # cropped to the panel by _crop_pdf
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}  "
          f"(full {len(full)}, unique {len(unique)})")
    return out


def _fig02_staves() -> dict[str, np.ndarray]:
    """Engrave the three §1.4 collections as cropped notation images (A/B/C).

    Built with abjad to match the 2020 ``chord_A/B/C.py`` sources exactly:
    A is a piano staff (bass ``c,`` + treble ``e' bf'`` with -14/-31 cents); B a
    single treble staff ``c' g' b' d'' a''`` with +2/-12/+4/+6 under g'; C a
    treble staff ``c' f' fs' cs''`` with -2/-49/-47 under f'. Returns one RGBA
    image per collection.
    """
    import abjad

    images: dict[str, np.ndarray] = {}

    # -- collection A: piano staff (the 7-limit 1:1, 5:1, 7:1 spread) ----------
    upper = abjad.Staff([abjad.Skip("s4"), abjad.Note("e'4"), abjad.Note("bf'4")])
    abjad.override(upper[1]).NoteHead.color = "#(x11-color 'MediumSeaGreen)"
    abjad.override(upper[2]).NoteHead.color = "#(x11-color 'RoyalBlue)"
    abjad.override(upper[2]).Stem.direction = abjad.UP
    abjad.attach(abjad.Markup(r"\markup \center-align \tiny -14"), upper[1],
                 direction=abjad.DOWN)
    abjad.attach(abjad.Markup(r"\markup \center-align \tiny -31"), upper[2],
                 direction=abjad.DOWN)
    abjad.attach(abjad.TimeSignature((3, 4)), upper[0])
    lower = abjad.Staff([abjad.Note("c,4"), abjad.Skip("s2")])
    abjad.override(lower[0]).NoteHead.color = "#red"
    abjad.attach(abjad.Clef("bass"), lower[0])
    group = abjad.StaffGroup([upper, lower], lilypond_type="PianoStaff")
    upper.remove_commands().append("Time_signature_engraver")
    lower.remove_commands().append("Time_signature_engraver")
    images["A"] = _render_lilypond(abjad.lilypond(abjad.LilyPondFile([group])),
                                   "fig02_A")

    # -- collection B: c' g' b' d'' a'' (1:1 3:2 15:8 9:4 27:8) ----------------
    colors_B = ["#red", "#(x11-color 'MediumSeaGreen)", "#(x11-color 'RoyalBlue)",
                "#(x11-color 'DarkOrange)", "#(x11-color 'YellowGreen)"]
    notes_B = [abjad.Note(p) for p in ("c'4", "g'4", "b'4", "d''4", "a''4")]
    for n, col in zip(notes_B, colors_B):
        abjad.override(n).NoteHead.color = col
    staff_B = abjad.Staff(notes_B)
    abjad.attach(abjad.TimeSignature((5, 4)), staff_B[0])
    staff_B.remove_commands().append("Time_signature_engraver")
    abjad.attach(
        abjad.Markup(r"\markup \raise #1.5 \concat { \tiny +2 \hspace #0.9 "
                     r"\tiny -12 \hspace #0.9 \tiny +4 \hspace #0.9 \tiny +6 }"),
        staff_B[1], direction=abjad.DOWN)
    images["B"] = _render_lilypond(abjad.lilypond(abjad.LilyPondFile([staff_B])),
                                   "fig02_B")

    # -- collection C: c' f' fs' cs'' (1:1 4:3 11:8 33:16, an 11-limit set) ----
    colors_C = ["#red", "#(x11-color 'MediumSeaGreen)", "#(x11-color 'RoyalBlue)",
                "#(x11-color 'DarkOrange)"]
    notes_C = [abjad.Note(p) for p in ("c'4", "f'4", "fs'4", "cs''4")]
    for n, col in zip(notes_C, colors_C):
        abjad.override(n).NoteHead.color = col
    staff_C = abjad.Staff(notes_C)
    abjad.attach(abjad.TimeSignature((5, 4)), staff_C[0])
    staff_C.remove_commands().append("Time_signature_engraver")
    abjad.attach(
        abjad.Markup(r"\markup \raise #1.5 \concat { \tiny -2 \hspace #0.9 "
                     r"\tiny -49 \hspace #0.9 \tiny -47 }"),
        staff_C[1], direction=abjad.DOWN)
    images["C"] = _render_lilypond(abjad.lilypond(abjad.LilyPondFile([staff_C])),
                                   "fig02_C")
    return images


def draw_axis_legend(fig, rect, primes, *, box=True, labels=None, fontsize=LABEL_FONTSIZE) -> None:
    """A small prime-axis legend (labelled arrows) inside a rounded grey box.

    Drawn in 2D as a stylized iso view (2 -> right, 3 -> up-right, 5 -> up) so the
    axes sit truly centred in the box, with the stems meeting at one point. Pass
    two primes (e.g. an octave-generalized 3/5 key) to draw just the upper two
    arrows. ``rect`` is the box's ``[x, y, w, h]`` in figure coordinates. Reused
    by any figure that needs an axis key; styling comes from the LEGEND_BOX_* and
    LABEL_* constants.
    """
    if box:
        fig.add_artist(FancyBboxPatch(
            (rect[0], rect[1]), rect[2], rect[3], transform=fig.transFigure,
            boxstyle="round,pad=0,rounding_size=0.016", linewidth=0.8,
            edgecolor=LEGEND_BOX_EDGE, facecolor="none", zorder=0))
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    ax.set_aspect("equal")
    # iso directions matching the lattices: (arrow vector, label position) for the
    # 2 / 3 / 5 axes. A two-prime key uses only the upper two (3 up-right, 5 up).
    template = [((1.0, -0.20), (1.22, -0.30)),
                ((0.52, 0.55), (0.66, 0.72)),
                ((-0.02, 1.0), (-0.20, 1.12))]
    primes = list(primes)
    chosen = template if len(primes) >= 3 else template[3 - len(primes):]
    # labels default to the bare primes; pass strings to show octave-adjusted
    # generators (e.g. "7/2", "5/4") as in the fig04 octave-shift keys.
    if labels is None:
        labels = [str(int(p)) for p in primes]
    pts = [(0.0, 0.0)]
    for (dx, dy), (lx, ly), lab in zip([v for v, _ in chosen],
                                       [l for _, l in chosen], labels):
        ax.annotate("", xy=(dx, dy), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=LABEL_COLOR, lw=1.7,
                                    shrinkA=0, shrinkB=0, mutation_scale=11))
        ax.text(lx, ly, lab, color=LABEL_COLOR, fontsize=fontsize,
                ha="center", va="center")
        pts += [(dx, dy), (lx, ly)]
    # centre the content: a square window about the centroid of every drawn
    # point, padded to keep the labels (wider for fractions like "7/2") off the
    # box border -- the pad grows with the longest label so single-digit keys are
    # unchanged.
    pts = np.asarray(pts)
    c = pts.mean(axis=0)
    pad = 0.18 + 0.11 * (max(len(l) for l in labels) - 1)
    rad = np.abs(pts - c).max() + pad
    ax.set_xlim(c[0] - rad, c[0] + rad)
    ax.set_ylim(c[1] - rad, c[1] + rad)


def fig02_collections_table(out_dir: Path = OUT_DIR) -> Path:
    """Figure 2 (orig. fig. 2): three collections x five representations table.

    Columns: Western notation (engraved with Lilypond), frequency list, interval
    ratios (from :func:`core.get_ratios`), prime factors + harmonic-space vectors,
    and the harmonic-space lattice. Ported from the 2020 ``figure_2`` collections
    A/B/C with their original primes (A: 3.5.7, B: 2.3.5, C: 2.3.11).
    """
    out = out_dir / "fig02-collections-table.pdf"

    # Per-collection data (points, primes, draw-point ghosts, frequencies).
    # B and C are rolled so the octave (prime-2) axis is x, matching fig01/03.
    A_pts = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    A_primes = np.array([3.0, 5.0, 7.0])

    B_pts = np.roll(np.array([[0, 0, 0], [-1, 1, 0], [-3, 1, 1], [-2, 2, 0],
                              [-3, 3, 0]]), 2, axis=1)
    B_ghost = np.roll(np.array([[0, 1, 0], [-1, 0, 0], [-1, 2, 0], [-2, 1, 0],
                                [-2, 3, 0], [-3, 2, 0], [-3, 1, 0], [-1, 1, 1],
                                [-2, 1, 1]]), 2, axis=1)
    B_primes = np.roll(np.array([2.0, 3.0, 5.0]), 2)

    C_pts = np.array([[0, 0, 0], [2, -1, 0], [-3, 0, 1], [-4, 1, 1]])
    C_ghost = np.array([[1, 0, 0], [2, 0, 0], [0, -1, 0], [1, -1, 0], [2, -1, 0],
                        [-1, 0, 0], [-2, 0, 0], [-3, 0, 0], [-4, 0, 0],
                        [0, 1, 0], [-1, 1, 0], [-2, 1, 0], [-3, 1, 0], [-4, 1, 0],
                        [-4, 0, 1], [-3, 1, 1]])
    C_primes = np.array([2.0, 3.0, 11.0])

    # Display points/primes for the prime-factor column are kept in the canonical
    # ascending-prime order (matching the original figure's matrices), independent
    # of the lattice's (rolled) axis layout.
    disp = {
        "A": (A_pts, A_primes),
        "B": (np.array([[0, 0, 0], [-1, 1, 0], [-3, 1, 1], [-2, 2, 0], [-3, 3, 0]]),
              np.array([2.0, 3.0, 5.0])),
        "C": (np.array([[0, 0, 0], [2, -1, 0], [-3, 0, 1], [-4, 1, 1]]),
              np.array([2.0, 3.0, 11.0])),
    }
    # fundamentals chosen to reproduce the original integer-Hz frequency lists
    fundamentals = {"A": 65.41, "B": 262.0, "C": 262.0}
    collections = {
        "A": (A_pts, A_primes, None),
        "B": (B_pts, B_primes, B_ghost),
        "C": (C_pts, C_primes, C_ghost),
    }
    point_colors = {
        "A": ["red", "mediumseagreen", "royalblue"],
        "B": ["red", "mediumseagreen", "royalblue", "darkorange", "yellowgreen"],
        "C": ["red", "mediumseagreen", "royalblue", "darkorange"],
    }
    staff_imgs = _fig02_staves()

    fig = plt.figure(figsize=(13, 9))
    # layout: 1 label column + 3 collection columns; 5 representation rows.
    # Rows and columns are unequal: the notation row is tallest (so collection
    # A's grand staff engraves as large as B/C's single staves), the lattice row
    # is next, and column A is narrowest (its content is the sparsest).
    row_labels = ["Western\nNotation", "Frequency (Hz)", "Interval Ratio",
                  "Prime Factors /\nHarmonic\nSpace Vector",
                  "Harmonic\nSpace Lattice"]
    L, R, T, B = 0.13, 0.99, 0.99, 0.01
    lab_w = 0.12                                     # label column, left of L
    row_wt = np.array([1.6, 0.8, 0.8, 1.0, 1.9])     # notation & lattice taller
    col_wt = np.array([0.82, 1.15, 1.15])            # column A narrower
    fig_w, fig_h = 13, 9
    row_h = (T - B) * row_wt / row_wt.sum()
    col_w = (R - L) * col_wt / col_wt.sum()
    row_top = T - np.concatenate([[0.0], np.cumsum(row_h)])   # 6 edges, top->B
    col_left = L + np.concatenate([[0.0], np.cumsum(col_w)])  # 4 edges, L->R

    # One shared pixels->inches scale for all three notation images, so the
    # engraved staff-space is identical across A/B/C (each image is placed at its
    # true pixel aspect, not stretched to fill its cell). The scale lets the
    # tallest image (A's grand staff) fill the notation row, then is reduced if
    # any image would overflow its column width.
    scale = 0.94 * (row_h[0] * fig_h) / max(im.shape[0] for im in staff_imgs.values())
    for c, key in enumerate(("A", "B", "C")):
        max_w_in = 0.94 * col_w[c] * fig_w
        scale = min(scale, max_w_in / staff_imgs[key].shape[1])

    # grid lines (table look)
    for y in row_top:
        fig.add_artist(Line2D([L - lab_w, R], [y, y],
                              transform=fig.transFigure, color="0.6", lw=0.8))
    for x in [L - lab_w, *col_left]:
        fig.add_artist(Line2D([x, x], [B, T], transform=fig.transFigure,
                              color="0.6", lw=0.8))

    for r, lab in enumerate(row_labels):
        fig.text(L - lab_w / 2, (row_top[r] + row_top[r + 1]) / 2, lab,
                 ha="center", va="center", fontsize=12)

    for c, key in enumerate(("A", "B", "C")):
        pts, primes, ghost = collections[key]
        cx, cw = col_left[c], col_w[c]
        cxc = cx + cw / 2                            # column centre
        cols = point_colors[key]

        # row 0: engraved notation, placed at the shared scale (identical
        # staff-space across A/B/C) and centred in the cell.
        im = staff_imgs[key]
        w_frac = im.shape[1] * scale / fig_w
        h_frac = im.shape[0] * scale / fig_h
        ax = fig.add_axes([cxc - w_frac / 2,
                           (row_top[0] + row_top[1]) / 2 - h_frac / 2,
                           w_frac, h_frac])
        _place_image(ax, im)

        # exact ratios + derived frequencies
        ratios = core.get_ratios(pts, primes, string=True)
        fr = core.get_ratios(pts, primes, string=False)
        freqs = [int(round(fundamentals[key] * float(x))) for x in fr]

        # row 1: frequency list
        fig.text(cxc, (row_top[1] + row_top[2]) / 2, ", ".join(map(str, freqs)),
                 ha="center", va="center", fontsize=14)
        # row 2: interval ratios
        fig.text(cxc, (row_top[2] + row_top[3]) / 2, ", ".join(ratios),
                 ha="center", va="center", fontsize=14)

        # row 3: prime column vector immediately followed by the harmonic-space
        # exponent matrix, as one centred expression so the vector/matrix spacing
        # is identical across A/B/C (canonical ascending-prime order).
        d_pts, d_primes = disp[key]
        vec = ("\\left[\\!\\begin{array}{c}" +
               "\\\\".join(str(int(p)) for p in d_primes) + "\\end{array}\\!\\right]")
        mat = ("\\left[\\!\\begin{array}{" + "c" * len(d_pts) + "}" +
               "\\\\".join("&".join(str(int(v)) for v in d_pts[:, d])
                           for d in range(3)) + "\\end{array}\\!\\right]")
        fig.text(cxc, (row_top[3] + row_top[4]) / 2,
                 "$" + vec + "\\;" + mat + "$",
                 ha="center", va="center", fontsize=15)

        # row 4: lattice (filling most of the cell) with its own prime-axis key.
        # C is nearly planar so it reads small; scale its panel up and re-centre.
        lat_scale = {"A": 1.0, "B": 1.0, "C": 1.3}[key]
        lw, lh = 0.99 * cw * lat_scale, (row_h[4] - 0.01) * lat_scale
        axL = fig.add_axes([cxc - lw / 2, (row_top[4] + row_top[5]) / 2 - lh / 2,
                            lw, lh], projection="3d")
        axL.set_facecolor("none")
        draw_collection_panel(axL, pts, primes=primes, draw_points=ghost,
                              colors=cols, point_size=75, label_size="medium",
                              edge_color="0.6", edge_alpha=0.6, pad=0.12,
                              label_overrides={"11:8": (-0.35, 0.0, -0.35, "center"),
                                               "33:16": (-0.15, 0.0, 0.18, "right")})
        # uniform axis key, pinned to the top-right corner of every lattice cell
        leg_w = 0.052
        leg_h = leg_w * fig_w / fig_h * 1.15
        draw_axis_legend(fig, [col_left[c] + cw - leg_w - 0.012,
                               row_top[4] - leg_h - 0.012, leg_w, leg_h], d_primes)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


def _fig04_staff(pitch_steps, devs, colors_x11) -> np.ndarray:
    """Engrave one octave-shift panel (a piano staff) for fig04.

    Notes below ``c'`` go on the bass staff, the rest on the treble; ledger-heavy
    pitches get ``\\ottava`` (matching the 2020 ``shift_A.py`` thresholds). The
    five non-zero cent deviations are stacked under the brown second note.
    """
    import abjad

    n = len(pitch_steps)
    upper, lower = abjad.Staff([]), abjad.Staff([])
    upper_notes: list = [None] * n
    lower_notes: list = [None] * n
    for i, step in enumerate(pitch_steps):
        note = abjad.Note(_semitone_to_lilypond(int(step)) + "4")
        abjad.override(note).NoteHead.color = colors_x11[i]
        if step > 31:
            abjad.attach(abjad.Ottava(n=1), note)
            abjad.attach(abjad.Ottava(n=0, site="after"), note)
        elif step < -22:
            abjad.attach(abjad.Ottava(n=-1), note)
            abjad.attach(abjad.Ottava(n=0, site="after"), note)
        if step < 0:
            lower.append(note)
            lower_notes[i] = note
            upper.append(abjad.Skip("s4"))
        else:
            upper.append(note)
            upper_notes[i] = note
            lower.append(abjad.Skip("s4"))

    # cent deviations under the second tone (index 1, the brown one)
    nz = [d for d in devs if d != 0]
    parts = []
    for j, d in enumerate(nz):
        parts.append(r"\tiny " + (f"+{d}" if d > 0 else f"{d}"))
        if j != len(nz) - 1:
            parts.append(r"\hspace #1.7")
    markup = abjad.Markup(r"\markup \raise #1.5 \concat { " + " ".join(parts) + " }")
    target = lower_notes[1] if lower_notes[1] is not None else upper_notes[1]
    abjad.attach(markup, target, direction=abjad.UP)

    abjad.attach(abjad.Clef("bass"), lower[0])
    abjad.attach(abjad.TimeSignature((6, 4)), upper[0])
    upper.remove_commands().append("Time_signature_engraver")
    lower.remove_commands().append("Time_signature_engraver")
    group = abjad.StaffGroup([upper, lower], lilypond_type="PianoStaff")
    lf = abjad.LilyPondFile([group])
    return _render_lilypond(abjad.lilypond(lf),
                            f"fig04_{''.join(str(s) for s in pitch_steps[:1])}_"
                            f"{int(pitch_steps[-1])}")


def fig04_octave_shifts(out_dir: Path = OUT_DIR) -> Path:
    """Figure 4 (orig. fig. 4): one shape under six octave shifts (A-F).

    A composite (the 2020 original was assembled in Illustrator, rebuilt here in
    code): the six-tone shape in primes (3,5,7) sits at the centre as a coloured
    harmonic-space graph, ringed by the six octave-shift staff panels. Each shift
    re-voices the shape by an octave offset (``octaves``); its staff (notes
    coloured per voice, cent deviations -2/-33/+31/-14/-12) is paired with an
    axis key whose generator labels are octave-adjusted (7 -> 7/2 -> 7/4, etc.).
    The shape's intervals are constant; only the octave registration changes.
    """
    out = out_dir / "fig04-octave-shifts.pdf"
    points = np.array([[0, 0, 0], [-1, 0, 0], [-1, 0, 1], [0, 0, -1],
                       [0, 1, 0], [1, 1, 0]])
    primes = np.array([3.0, 5.0, 7.0])
    octaves = np.array([(0, 0, 0), (0, 0, -1), (0, -1, 0), (-1, 0, 0),
                        (-1, -1, -1), (-1, -2, -2)])
    colors_x11 = ["#(x11-color 'black)", "#(x11-color 'SaddleBrown)",
                  "#(x11-color 'MediumSeaGreen)", "#red",
                  "#(x11-color 'DarkOrchid)", "#(x11-color 'RoyalBlue)"]
    shape_colors = ["black", "saddlebrown", "mediumseagreen", "red",
                    "darkorchid", "royalblue"]
    shifts = list("ABCDEF")

    panels = []
    for s in range(6):
        ratios = core.get_ratios(points, primes, octaves[s], string=False)
        cents = [1200 * math.log2(float(r)) for r in ratios]
        steps = np.array([round(c / 100) for c in cents])
        devs = [round(cents[i] - steps[i] * 100) for i in range(len(cents))]
        panels.append((shifts[s], steps, devs))

    imgs = dict(zip(shifts, (_fig04_staff(st, dv, colors_x11)
                             for _, st, dv in panels)))
    oct_of = dict(zip(shifts, octaves))

    def _key_labels(letter):
        return [str(int(p)) if o == 0 else f"{int(p)}/{2 ** (-o)}"
                for p, o in zip(primes, oct_of[letter])]

    fig_w, fig_h = 15, 11
    fig = plt.figure(figsize=(fig_w, fig_h))
    xL, xC, xR = 0.175, 0.5, 0.825
    yT, yLT, yShape, yLB, yB = 0.87, 0.68, 0.50, 0.32, 0.13
    cdy = 0.055        # pull the four corners toward the centre -> circular ring
    # per shift: (staff-panel centre, axis-key centre). The top/bottom middles (B,
    # E) sit at the extremes; the four corners are drawn inward so the six sets
    # ring the central shape.
    pos = {"A": ((xL, yT - cdy), (xL, yLT - cdy)),
           "B": ((xC, yT),       (xC, yLT)),
           "C": ((xR, yT - cdy), (xR, yLT - cdy)),
           "F": ((xL, yB + cdy), (xL, yLB + cdy)),
           "E": ((xC, yB),       (xC, yLB)),
           "D": ((xR, yB + cdy), (xR, yLB + cdy))}

    # one shared scale so every staff engraves at the same staff-space (as fig02),
    # set by the tallest panel filling the row band and clamped to column width.
    scale = 0.22 * fig_h / max(im.shape[0] for im in imgs.values())
    for im in imgs.values():
        scale = min(scale, 0.27 * fig_w / im.shape[1])

    lwf = 0.072        # larger axis keys
    lhf = lwf * fig_w / fig_h * 1.15
    for letter, ((px, py), (lx, ly)) in pos.items():
        im = imgs[letter]
        w, h = im.shape[1] * scale / fig_w, im.shape[0] * scale / fig_h
        # each staff sits in a rounded box (border only, transparent background)
        pad = 0.014
        fig.add_artist(FancyBboxPatch(
            (px - w / 2 - pad, py - h / 2 - pad), w + 2 * pad, h + 2 * pad,
            transform=fig.transFigure, boxstyle="round,pad=0,rounding_size=0.02",
            linewidth=0.8, edgecolor=LEGEND_BOX_EDGE, facecolor="none", zorder=0))
        ax = fig.add_axes([px - w / 2, py - h / 2, w, h])
        ax.set_facecolor("none")
        _place_image(ax, im)
        draw_axis_legend(fig, [lx - lwf / 2, ly - lhf / 2, lwf, lhf], primes,
                         labels=_key_labels(letter))

    # central shape: the coloured harmonic-space graph the six shifts re-voice.
    # Drawn large (the axis keys may sit over its blank margins, never its nodes).
    sw, sh = 0.52, 0.42
    axS = fig.add_axes([xC - sw / 2, yShape - sh / 2, sw, sh], projection="3d")
    axS.set_facecolor("none")
    draw_collection_panel(axS, points, primes=primes, colors=shape_colors,
                          ratios=False, point_size=150, edge_color="0.55",
                          edge_lw=2.6, edge_alpha=0.9, pad=0.35)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


def fig06_ordinal_position(out_dir: Path = OUT_DIR) -> Path:
    """Figure 6: two collections, each in three axis-permutations, ordinal at right.

    The modern replacement for the 2020 ``figure_6`` (which showed a shape in
    negative, translated, and axis-permuted forms). Two connected shapes (one per
    row) are each drawn under three permutations of their prime axes; the third,
    encircled in the neutral legend-box style, is the unique ordinal position from
    :func:`harmonic_space.core.ordinal_position`. Illustrates the axis-permutation
    convention defined in section 2.2 (the caption carries the explanation).
    """
    out = out_dir / "fig06-ordinal-position.pdf"
    bases = [np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0],
                       [2, 1, 0], [2, 1, 1], [1, 1, 1]]),
             np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 0]])]

    def _realizations(base):
        """Two distinct non-ordinal axis-permutations, then the ordinal form."""
        base = np.asarray(base)
        ordn = core.ordinal_position(base)
        reals: list[np.ndarray] = []
        for perm in itertools.permutations(range(base.shape[1])):
            p = base[:, perm]
            p = p - p.min(axis=0)
            p = p[np.lexsort(p.T[::-1])]
            if np.array_equal(p, ordn) or any(np.array_equal(p, q) for q in reals):
                continue
            reals.append(p)
            if len(reals) == 2:
                break
        return [*reals, ordn]

    cols_x = [0.02, 0.36, 0.70]
    rows_y = [0.52, 0.04]
    pw, ph = 0.28, 0.44
    fig = plt.figure(figsize=(12, 8))
    for r, base in enumerate(bases):
        for c, pts in enumerate(_realizations(base)):
            ax = fig.add_axes([cols_x[c], rows_y[r], pw, ph], projection="3d")
            ax.set_facecolor("none")
            draw_lattice_panel(ax, pts, root_color=False, point_size=46,
                               edge_color="0.4", edge_lw=2.4)
        # encircle the ordinal (rightmost) panel in the neutral legend-box style
        pad = 0.008
        fig.add_artist(FancyBboxPatch(
            (cols_x[2] - pad, rows_y[r] - pad), pw + 2 * pad, ph + 2 * pad,
            transform=fig.transFigure, boxstyle="round,pad=0,rounding_size=0.02",
            linewidth=0.8, edgecolor=LEGEND_BOX_EDGE, facecolor="none", zorder=0))

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}")
    return out


# --- registry -------------------------------------------------------------
# name -> (generator or None, short description). None == pending: not yet
# wired to the library (the .tex shows a placeholder until then).

# --- procession figures (section 3) ----------------------------------------
# Two collections per panel, in the house style of Figs 8-18: the source in
# black, the target in TARGET_COLOR, roots crimson as everywhere else. A ghost
# (an unsounded virtual root, or a ghost tone bridging a gap) is a hollow dot
# with dashed links, as in Figs 9 and 10.
TARGET_COLOR = "darkorange"
SHARED_RING = "black"


def _pt(p):
    return tuple(int(v) for v in p)


def _draw_pair_panel(ax, source, target, *, lim, show_virtual_roots=False,
                     arrow=False, ghosts=(), color_roots=True, ring_shared=True,
                     link=False, roles=False, ring=(), cage=False, zoom=1.12):
    """Draw a source and a target collection in one lattice panel.

    ``target`` may be empty (a single collection). ``roles`` colours roots
    crimson and extremities green, as in Figs 9 and 10; ``ring`` is a list of
    points to circle; ``link`` dashes every lattice step that joins the two
    collections, directly or through ``ghosts``.
    """
    S = np.asarray(source).reshape(-1, 3)
    T = np.asarray(target).reshape(-1, 3)
    sset, tset = {_pt(p) for p in S}, {_pt(p) for p in T}
    gset = {_pt(g) for g in ghosts}
    if cage:
        # faint lattice of the box that holds both collections (and their
        # virtual roots), so the position of one relative to the other reads
        pts_all = [np.asarray(x).reshape(-1, 3) for x in (S, T) if len(x)]
        if show_virtual_roots:
            pts_all += [np.asarray(core.virtual_root(x)).reshape(1, 3)
                        for x in (S, T) if len(x)]
        F = np.concatenate(pts_all)
        mins, maxs = F.min(0).astype(int), F.max(0).astype(int)
        box = set(itertools.product(*[range(mins[k], maxs[k] + 1) for k in range(3)]))
        for a in box:
            for k in range(3):
                b = list(a)
                b[k] += 1
                b = tuple(b)
                if b in box:
                    ax.plot(*zip(a, b), color="0.74", lw=0.7, zorder=0)
    for pts, col in ((S, "0.25"), (T, TARGET_COLOR)):
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                if np.abs(pts[a] - pts[b]).sum() == 1:
                    ax.plot(*zip(pts[a], pts[b]), color=col, lw=EDGE_LW, zorder=1,
                            alpha=0.75)
    if link:
        allp = sorted(sset | tset | gset)
        for a in range(len(allp)):
            for b in range(a + 1, len(allp)):
                pa, pb = allp[a], allp[b]
                if sum(abs(x - y) for x, y in zip(pa, pb)) != 1:
                    continue
                if (pa in sset and pb in sset) or (pa in tset and pb in tset):
                    continue
                ax.plot(*zip(pa, pb), color=EDGE_COLOR, lw=EDGE_LW * 0.9,
                        ls=(0, (3, 2)), zorder=1)
    ringed = {_pt(r) for r in ring}
    if ring_shared:
        ringed |= sset & tset
    for pts, col in ((S, "black"), (T, TARGET_COLOR)):
        if not len(pts):
            continue
        rt, ex = core.are_roots(pts), core.are_extremities(pts)
        for pt, is_root, is_ext in zip(pts, rt, ex):
            c = col
            if roles and is_ext and len(pts) > 1:
                c = ROLE_COLORS["extremity"]
            if (roles or color_roots) and is_root:
                c = "crimson"
            ax.scatter(*pt, color=c, s=DOT_SIZE, depthshade=False, zorder=3)
    for r in ringed:
        ax.scatter(*r, facecolors="none", edgecolors=SHARED_RING,
                   s=DOT_SIZE * 3.2, linewidths=1.4, depthshade=False, zorder=4)
    for g in gset:
        ax.scatter(*g, facecolors=PANEL_FACE, edgecolors="0.4", s=DOT_SIZE,
                   linewidths=1.8, depthshade=False, zorder=4)
    if show_virtual_roots:
        vrs = []
        for pts, pset in ((S, sset), (T, tset)):
            vr = core.virtual_root(pts)
            vrs.append(np.asarray(vr, dtype=float))
            if _pt(vr) not in pset:      # unsounded: hollow, dashed to its roots
                for r in pts[core.are_roots(pts)]:
                    ax.plot(*zip(vr, r), color=EDGE_COLOR, lw=EDGE_LW * 0.8,
                            ls=(0, (3, 2)), zorder=1)
                ax.scatter(*vr, facecolors=PANEL_FACE, edgecolors="crimson",
                           s=DOT_SIZE, linewidths=1.8, depthshade=False, zorder=4)
        if arrow and not np.array_equal(vrs[0], vrs[1]):
            a, b = vrs
            d = b - a
            n = np.linalg.norm(d)
            a2, b2 = a + d / n * 0.16, b - d / n * 0.16   # stop short of the dots
            ax.add_artist(Arrow3D(*zip(a2, b2), arrowstyle="-|>",
                                  mutation_scale=15, lw=1.5, color="black",
                                  zorder=5))
    _set_shared_box(ax, lim, zoom=zoom)
    return ax


def _pair_row(out, panels, *, labels=None, figsize=(13, 3.0), frame=None,
              **panel_kw):
    """One row of source/target panels in the house panel.

    Every panel has the same scale (the largest extent among them) and is
    centred on its own contents, so no drawing sits against a panel edge.
    ``panels`` is a list of ``(source, target, ghosts, per-panel kwargs)``;
    ``frame`` optionally gives the points each panel is centred on.
    """
    def _extent(src, tgt, ghosts):
        parts = [np.asarray(x).reshape(-1, 3) for x in (src, tgt, ghosts) if len(x)]
        allp = np.concatenate(parts).astype(float)
        if panel_kw.get("show_virtual_roots"):
            vr = [core.virtual_root(np.asarray(x)) for x in (src, tgt) if len(x)]
            allp = np.concatenate([allp, np.asarray(vr, dtype=float)])
        return allp.min(0), allp.max(0)

    boxes = [_extent(*(frame[i] if frame else pn[:3])) for i, pn in enumerate(panels)]
    half = np.max([hi - lo for lo, hi in boxes], axis=0) / 2 + 0.3
    n = len(panels)
    fig = plt.figure(figsize=figsize)
    draw_house_panel(fig)
    for i, ((src, tgt, ghosts, kw), (lo, hi)) in enumerate(zip(panels, boxes)):
        mid = (lo + hi) / 2
        cx, w = (i + 0.5) / n, 1.6 / n
        ax = fig.add_axes([cx - w / 2, -0.10 if labels else -0.15, w, 1.3],
                          projection="3d")
        ax.set_facecolor("none")
        _draw_pair_panel(ax, src, tgt, lim=(mid - half, mid + half),
                         ghosts=ghosts, **{**panel_kw, **kw})
        if labels:
            fig.text(cx, 0.10, labels[i], ha="center", va="center", fontsize=16)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)  # cropped to the panel by _crop_pdf
    plt.close(fig)


def fig19_procession_direction(out_dir: Path = OUT_DIR) -> Path:
    """Section 3.1: the four classes of motion, one source/target pair each.

    Source black, target orange, roots crimson; an arrow runs from the source's
    virtual root to the target's, and the label under each panel is the
    displacement (read live from ``core.virtual_root``). In the fourth pair the
    target has two roots, so its virtual root is unsounded (hollow).
    """
    out = out_dir / "fig19-procession-direction.pdf"
    A = lambda *rows: np.array(rows)  # noqa: E731
    pairs = [
        (A([0, 0, 0], [1, 0, 0], [2, 0, 0]), A([0, 0, 0], [0, 1, 0], [0, 1, 1])),
        (A([0, 0, 0], [1, 0, 0], [0, 1, 0]), A([1, 1, 0], [2, 1, 0], [1, 1, 1])),
        (A([2, 0, 1], [2, 1, 1], [3, 0, 1]), A([1, 0, 0], [1, 1, 0], [1, 0, 1])),
        (A([2, 0, 0], [3, 0, 0], [2, 0, 1]), A([1, 1, 0], [0, 1, 1], [1, 1, 1])),
    ]
    labels = []
    for s, t in pairs:
        source, target = (Collection(c, primes=(3, 5, 7)) for c in (s, t))
        name = procession.motion(source, target)
        d = procession.displacement(source, target)
        labels.append(f"{name}   [{', '.join(str(int(v)) for v in d)}]")
    _pair_row(out, [(s, t, (), {}) for s, t in pairs], labels=labels,
              show_virtual_roots=True, arrow=True, cage=True, zoom=0.95)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}  ({labels})")
    return out


def fig20_shared_tones(out_dir: Path = OUT_DIR) -> Path:
    """Section 3.2: a shared tone that changes role.

    One example in three panels: the source alone and the target alone, each
    with its roots crimson and extremities green (the colours of Figs 9 and 10),
    then the two together (source black, target orange). The shared tone is
    circled in all three: it is the source's root and an extremity of the target.
    """
    out = out_dir / "fig20-shared-tones.pdf"
    S = np.array([[1, 1, 0], [2, 1, 0], [1, 1, 1], [1, 2, 0]])
    T = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    step = procession.Transition(*(Collection(c, primes=(3, 5, 7)) for c in (S, T)))
    shared = [_pt(p) for p in step.shared_tones]
    assert step.shared_tone_proportion == 1 / 7
    none = np.empty((0, 3), dtype=int)
    both = (S, T, ())
    panels = [
        (S, none, (), dict(roles=True, ring=shared)),
        (T, none, (), dict(roles=True, ring=shared)),
        (S, T, (), dict(color_roots=False)),
    ]
    _pair_row(out, panels, frame=[both] * 3, labels=["source", "target", "together"])
    print(f"wrote {out.relative_to(out_dir.parent.parent)}  (shared {shared})")
    return out


def fig21_connection(out_dir: Path = OUT_DIR) -> Path:
    """Section 3.3: the step distance between two collections (fewest lattice
    steps from a tone of one to a tone of the other). Three pairs at distances
    1, 2 and 3; the unsounded points on the connecting steps (hollow) are the
    canonical minimal completion of the union from ``core.completion``."""
    out = out_dir / "fig21-connection.pdf"
    A = lambda *rows: np.array(rows)  # noqa: E731
    raw = [
        (A([0, 0, 0], [1, 0, 0], [1, 1, 0]), A([2, 1, 0], [2, 1, 1], [3, 1, 1])),
        (A([0, 0, 0], [1, 0, 0], [1, 0, 1]), A([2, 1, 1], [3, 1, 1], [2, 2, 1])),
        (A([0, 0, 0], [0, 1, 0], [0, 1, 1]), A([2, 2, 1], [3, 2, 1], [3, 3, 1])),
    ]
    panels, labels = [], []
    for s, t in raw:
        full, is_ghost = core.completion(np.concatenate([s, t]))
        ghosts = [_pt(g) for g in np.asarray(full)[is_ghost]]
        panels.append((s, t, ghosts, {}))
        pair = [Collection(c, primes=(3, 5, 7)) for c in (s, t)]
        labels.append(f"step distance {procession.step_distance(*pair)}")
    _pair_row(out, panels, labels=labels, ring_shared=False, color_roots=False,
              link=True)
    print(f"wrote {out.relative_to(out_dir.parent.parent)}  ({labels})")
    return out


def _center_processions() -> np.ndarray:
    """Absolute 3-, 5-, 7-axis coordinates in temporal order.

    Both centers arrive at the origin via the same two collections. These
    placements were selected from catalogue.connected_shapes(7, 3).
    """
    ending = [
        [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 1), (2, 2, 1), (3, 1, 1)],
        [(-1, -1, 0), (-1, 0, 0), (-1, 0, 1), (0, 0, 0), (1, 0, -1), (1, 0, 0), (1, 1, 0)],
    ]
    straight = [
        [(11, 5, 3), (12, 5, 3), (12, 6, 3), (12, 6, 4), (12, 6, 5), (12, 7, 5), (13, 7, 5)],
        [(9, 5, 3), (9, 5, 4), (9, 6, 4), (10, 5, 3), (11, 5, 3), (12, 5, 3), (12, 5, 4)],
        [(7, 3, 3), (8, 3, 3), (8, 4, 3), (8, 5, 3), (9, 5, 3), (10, 5, 2), (10, 5, 3)],
        [(5, 4, 2), (6, 3, 2), (6, 4, 2), (7, 3, 2), (8, 3, 2), (8, 3, 3), (8, 4, 3)],
        [(4, 2, 1), (4, 2, 2), (5, 2, 2), (5, 3, 1), (5, 3, 2), (6, 3, 2), (7, 3, 2)],
        [(2, 1, 1), (2, 1, 2), (3, 1, 1), (4, 1, 1), (4, 2, 1), (4, 3, 1), (5, 3, 1)],
    ]
    turning = [
        [(8, 5, 1), (8, 5, 2), (9, 5, 1), (10, 5, 1), (10, 6, 1), (10, 6, 2), (11, 6, 2)],
        [(7, 5, -1), (8, 4, -1), (8, 5, -1), (9, 5, -1), (9, 5, 0), (9, 5, 1), (10, 5, 1)],
        [(6, 3, -1), (6, 4, -1), (6, 5, -1), (7, 3, -1), (7, 5, -1), (8, 5, -2), (8, 5, -1)],
        [(3, 4, 0), (4, 4, 0), (5, 4, 0), (6, 3, -1), (6, 3, 0), (6, 4, -1), (6, 4, 0)],
        [(3, 3, 1), (3, 4, 0), (3, 4, 1), (3, 5, 1), (4, 4, 0), (4, 5, 0), (4, 5, 1)],
        [(1, 2, 1), (2, 2, 1), (3, 1, 1), (3, 2, 1), (3, 3, 1), (3, 4, 1), (3, 4, 2)],
    ]
    paths = np.array([straight + ending, turning + ending])
    # Work with seven times the center so the checks are exact.
    steps = np.diff(paths.sum(axis=2), axis=1)
    assert np.all(steps[0] == [-12, -6, -4])
    assert np.all((steps**2).sum(axis=2) == 14**2)
    for path in paths:
        chords = [Collection(p, primes=(3, 5, 7)) for p in path]
        assert all(c.is_connected for c in chords)
        assert len({tuple(map(tuple, c.ordinal_position)) for c in chords}) == len(chords)
        assert all(len(step.shared_tones) == 2 for step in procession.Procession(chords).transitions())
    return paths


def _center_colors(sequence):
    """Use the same split colours in the procession and its individual collections."""
    # Only adjacent collections overlap. Alternate dark and light tones so
    # the halves of every shared dot remain distinct in grayscale.
    palette = ("#05126d", "#c06400", "#002820", "#9261d1",
               "#481d00", "#0085ad", "#510037", "#55862c")
    tones, links = {}, {}
    for i, chord in enumerate(sequence):
        for p in chord:
            tones.setdefault(_pt(p), []).append(palette[i])
        for a, b in core.get_segments(chord).transpose(0, 2, 1):
            key = tuple(sorted((_pt(a), _pt(b))))
            links.setdefault(key, []).append(palette[i])
    return tones, links


def _draw_center_path(ax, sequence, xy, colors_by_point, *, size=1.0) -> None:
    """Draw just the points in xy. The earlier half of a shared dot is on the right."""
    tones, links = colors_by_point
    for (p, q), colors in links.items():
        if p not in xy or q not in xy:
            continue
        a, b = xy[p], xy[q]
        # Offset the two strokes in the image plane, leaving the lattice fixed.
        dx, dy = b - a
        normal = np.array([dy, -dx]) / math.hypot(dx, dy)
        if normal[0] < 0:
            normal = -normal
        for c, k in zip(colors, (0,) if len(colors) == 1 else (1, -1), strict=True):
            d = k * normal * 1.2 * size
            ax.plot(*zip(a + d, b + d), color=c, lw=EDGE_LW * size, zorder=1)

    # Orthographic projection commutes with the arithmetic mean.
    centers = np.array([core.center_of_gravity([xy[_pt(p)] for p in chord]) for chord in sequence])
    sounded = np.all(sequence == sequence.mean(axis=1, keepdims=True), axis=2).any(axis=1)
    for i, (a, b) in enumerate(itertools.pairwise(centers)):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15,
                                     shrinkA=11 if sounded[i] else 7,
                                     shrinkB=11 if sounded[i + 1] else 7,
                                     lw=1.6, color="black", zorder=2))

    for p, pos in xy.items():
        colors = tones[p]
        assert len(colors) <= 2, "A split dot represents at most two collections"
        shared = len(colors) == 2
        diameter = math.sqrt(DOT_SIZE) * (1.45 if shared else 1.1) * size
        ax.plot(*pos, marker="o", ms=diameter,
                markerfacecolor=colors[0], markerfacecoloralt=colors[-1],
                fillstyle="right" if shared else "full",
                markeredgecolor=SHARED_RING if shared else "none", mew=1.25 * size, zorder=3)
        if shared:
            ax.plot(*pos, marker="|", ms=diameter - 1.25 * size,
                    markeredgecolor=PANEL_FACE, mew=1.1 * size, zorder=3.1)
    for center, on_tone in zip(centers, sounded):
        ax.plot(*center, marker="D", ms=(14 if on_tone else 8.3) * size, zorder=4,
                markerfacecolor="none" if on_tone else "black",
                markeredgecolor="black" if on_tone else PANEL_FACE,
                mew=(1.55 if on_tone else 1.1) * size)


def fig22_centers_of_gravity(out_dir: Path = OUT_DIR) -> Path:
    """Two processions, each followed by its eight collections from right to left."""
    out = out_dir / "fig22-centers-of-gravity.pdf"
    sequences = _center_processions()
    fig = plt.figure(figsize=(13, 11.25))
    draw_house_panel(fig, hlines=(0.41,))
    # Section 3 camera, with parallel projection so a straight procession
    # has equally spaced centers. Draw the split dots at a fixed print size.
    view = fig.add_axes([0, 0, 1, 1], projection="3d")
    _set_shared_box(view, _shared_lim(np.concatenate(sequences)))
    view.set_proj_type("ortho")
    points = np.unique(sequences.reshape(-1, 3), axis=0)
    projected = np.array(proj3d.proj_transform(*points.T, view.get_proj())[:2]).T
    view.remove()
    w, h = fig.get_size_inches() * 72
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(0, h))
    ax.set_axis_off()
    xy = {_pt(p): q for p, q in zip(points, projected)}

    def place(group, center, scale):
        pts = {_pt(p): xy[_pt(p)] for p in group.reshape(-1, 3)}
        cloud = np.array(list(pts.values()))
        mid = (cloud.min(0) + cloud.max(0)) / 2
        return {p: (q - mid) * scale + center for p, q in pts.items()}

    scale = (w - 130) / np.ptp(projected[:, 0])
    # Match columns across the two rows. Reserve the wider of each pair
    # of collections, then divide the remaining width into equal gaps.
    detail_scale = scale * 0.54
    widths = np.array([
        max(np.ptp([xy[_pt(p)][0] for p in chord]) for chord in pair)
        for pair in zip(*sequences)
    ]) * detail_scale
    inset = 36
    gap = (w - 2 * inset - widths.sum()) / (len(widths) - 1)
    xs = w - inset - np.cumsum(widths) + widths / 2 - np.arange(len(widths)) * gap

    for seq, (bottom, split, top) in zip(sequences, ((0.41, 0.528, 0.99), (0.01, 0.12, 0.41))):
        colors = _center_colors(seq)
        center = (w / 2, h * (split + top) / 2)
        _draw_center_path(ax, seq, place(seq, center, scale), colors)
        ax.plot([inset, w - inset], [h * split] * 2, lw=0.85, color=EDGE_COLOR)
        for chord, x in zip(seq, xs):
            loc = place(chord, (x, h * (bottom + split) / 2), detail_scale)
            _draw_center_path(ax, chord[None], loc, colors, size=0.71)
    draw_axis_legend(fig, [0.04, 0.82, 0.14, 0.135], [3, 5, 7], box=False, fontsize=16)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def _root_comparisons():
    """Each target differs from the source by one addition or omission."""
    tones = ["1/1", "5/4", "21/16", "3/2", "5/3", "15/8"]
    source = Collection.from_ratios(tones)
    changes = []
    for tone in ("7/4", "15/14", "5/3", "6/5", "1/1", "8/5", "4/3"):
        omit = tone in tones
        notes = [t for t in tones if t != tone] if omit else tones + [tone]
        target = Collection.from_ratios(notes)
        assert target.is_connected
        changes.append(("omit" if omit else "add", tone.replace("/", ":"), target))
    return source, changes


def fig23_reinterpretation(out_dir: Path = OUT_DIR) -> Path:
    """Proportions of shared tones reinterpreted and entirely reinterpreted."""
    out = out_dir / "fig23-reinterpretation.pdf"
    source, changes = _root_comparisons()
    before = source.roots_by_tone
    w, h = 936, 274
    fig = plt.figure(figsize=(w / 72, h / 72))
    draw_house_panel(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(0, h))
    ax.set_axis_off()
    view = fig.add_axes([0, 0, 1, 1], projection="3d")
    _set_shared_box(view, ([-1] * 3, [1] * 3))
    view.view_init(elev=28, azim=-66)
    view.set_proj_type("ortho")
    basis = np.array(proj3d.proj_transform(*np.eye(3), view.get_proj())[:2]).T
    view.remove()
    basis /= np.linalg.norm(basis[0])

    def label(x, y, text, size=18):
        ax.text(x, y, text, fontsize=size, ha="center", va="center")

    def proportion(tones, shared):
        n, total = len(tones), len(shared)
        percent = r"\%" if plt.rcParams["text.usetex"] else "%"
        return f"{n}/{total} ({100 * n / total:.0f}{percent})"

    def lattice(chord, origin, scale, changed, show_labels=False):
        point = {_pt(p): p @ basis * scale + origin for p in chord.coords}
        # Only the missing part of the source needs an outline. Keep it
        # separate from the target so it cannot affect any of the measures.
        for omitted in before.keys() - point.keys():
            old = np.asarray(omitted)
            xy = old @ basis * scale + origin
            for neighbor in source.coords:
                if np.abs(neighbor - old).sum() == 1:
                    ax.plot(*zip(xy, point[_pt(neighbor)]), color="black", alpha=0.34,
                            lw=EDGE_LW, linestyle=(0, (2.4, 1.8)), zorder=0)
            ax.plot(*xy, "o", ms=8.2, mec=(0, 0, 0, 0.38), mfc=PANEL_FACE,
                    mew=1.5, zorder=2)
        for p, q in core.get_segments(chord.coords).transpose(0, 2, 1):
            ax.plot(*zip(point[_pt(p)], point[_pt(q)]), color="0.45", lw=EDGE_LW, zorder=1)
        for p, root in zip(chord.coords, chord.roots):
            t = _pt(p)
            if t in changed:
                # A tone can be both reinterpreted and a root. Keep the
                # size difference and the split visible in grayscale.
                diameter = 13.5
                ax.plot(*point[t], marker="o", ms=diameter, mec="none", mfc="#008ac3",
                        fillstyle="left" if root else "full",
                        markerfacecoloralt=ROLE_COLORS["root"], zorder=3)
                if root:
                    ax.plot(*point[t], marker="|", ms=diameter, mec=PANEL_FACE,
                            mew=1.4, zorder=4)
            else:
                color = ROLE_COLORS["root"] if root else "black"
                ax.plot(*point[t], marker="o" if t in before else "D", ms=9.0,
                        mec="none", mfc=color, zorder=3)
        if show_labels:
            offsets = [(-6, -18), (0, 17), (0, 18), (0, -18), (0, 17), (23, 0)]
            for p, offset, ratio in zip(chord.coords, offsets, chord.ratios(oct_generalized=True)):
                label(*(point[_pt(p)] + offset), ratio, size=17)

    # The source is enlarged for its labels. The targets all have the
    # same projection, scale and location of 1/1 within their columns.
    lattice(source, np.array([84, 160]), 55, set(), show_labels=True)
    label(107, 101, "source")
    ax.plot([209, 209], [14, h - 14], color="0.55", lw=1.0)
    ax.plot([14, w - 14], [80, 80], color="0.4", lw=0.9)
    label(107, 57, "reinterpreted")
    label(107, 27, "entirely reinterpreted")
    cols = np.linspace(262, 874, len(changes))
    for i, ((verb, name, chord), x) in enumerate(zip(changes, cols)):
        if i:
            ax.plot([(x + cols[i - 1]) / 2] * 2, [88, h - 20], color="0.72", lw=0.8)
        step = procession.Transition(source, chord)
        shared = step.shared_tones
        changed = {_pt(t) for t in step.reinterpreted_tones}
        entire = step.entirely_reinterpreted_tones
        assert len(changed) == i
        lattice(chord, np.array([x - 7, 175]), 32.5, changed)
        label(x, 101, f"{verb} {name}", size=17)
        label(x, 57, proportion(changed, shared), size=16)
        label(x, 27, proportion(entire, shared), size=16)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, transparent=True)
    plt.close(fig)
    print(f"wrote {out}")
    return out


FIGURES: dict[str, tuple[object, str]] = {
    "fig01": (fig01_lattice, "twelve tones on the 2-, 3-, 5-axis lattice"),
    "fig02": (fig02_collections_table, "Western-notation collections table (Lilypond + lattice)"),
    "fig03": (fig03_octave_generalized, "standard vs octave-generalized space"),
    "fig04": (fig04_octave_shifts, "one shape, six octave shifts (Lilypond notation)"),
    "fig05": (fig05_harmonic_series, "harmonic series containment (10/30/50 Hz)"),
    "fig06": (fig06_ordinal_position, "one shape, two axis-permutations, and its ordinal position"),
    "fig07": (fig07_roots, "roots of three collections"),
    "fig08": (fig08_root_breakpoints, "root breakpoints"),
    "fig09": (fig09_extremity_breakpoints, "extremity breakpoints"),
    "fig10": (fig10_tree_diagrams, "lattices + tree diagrams"),
    "fig11": (fig11_transpositions, "all six axis permutations of a branch"),
    "fig12": (fig12_transposition_shell, "branches sharing a permutation shell"),
    "fig13": (fig13_paths, "paths and multipath to [1,1,2]"),
    "fig14": (fig14_multipath_shell, "branches sharing a multipath shell"),
    "fig15": (fig15_branch_decomposition, "branch decomposition (full + unique/ordinal)"),
    "fig17": (fig17_branches, "the 46 unique five-tone branches by shell proportion"),
    "fig19": (fig19_procession_direction, "section 3.1: four classes of motion, with displacement"),
    "fig20": (fig20_shared_tones, "section 3.2: shared tones between two collections"),
    "fig21": (fig21_connection, "section 3.3: the step distance between two collections"),
    "fig22": (fig22_centers_of_gravity, "procession: centers of gravity of seven-tone collections"),
    "fig23": (fig23_reinterpretation, "changes of roots after one tone is added or omitted"),
    "ghost": (fig_ghost_tones, "gaps and ghost tones: two collections and their minimal completions"),
}


# File stems remain stable when a figure moves. Bare numbers follow the
# order of the figures in main.tex, including the two in Appendix A.
PAPER_ORDER = (
    "fig01", "fig02", "fig03", "fig04", "fig05", "fig06", "ghost",
    "fig07", "fig08", "fig09", "fig10", "fig11", "fig12", "fig13", "fig14",
    "fig19", "fig20", "fig21", "fig22", "fig23", "fig15", "fig17",
)


def _crop_pdf(path: Path, margin: int = 2) -> None:
    """Trim a figure PDF to its ink bounding box with pdfcrop (in place).

    matplotlib's 3D axes reserve a square region, so ``bbox_inches="tight"``
    still leaves empty bands above/below the drawing; pdfcrop removes them so
    each figure is a tight rectangle around its actual content (and thus renders
    larger at a given ``\\includegraphics`` width). No-op if pdfcrop is absent.
    """
    exe = shutil.which("pdfcrop")
    if exe is None or not path.exists():
        return
    tmp = path.with_name(path.stem + "-crop.pdf")
    proc = subprocess.run([exe, "--margins", str(margin), str(path), str(tmp)],
                          capture_output=True)
    if proc.returncode == 0 and tmp.exists():
        tmp.replace(path)


def main(argv: list[str]) -> int:
    numbers = {str(i): name for i, name in enumerate(PAPER_ORDER, start=1)}
    if "--list" in argv:
        for number, name in numbers.items():
            print(f"{number:>2}  {name:<6}  {FIGURES[name][1]}")
        return 0

    configure_fonts()
    for arg in argv or PAPER_ORDER:
        key = numbers.get(arg, arg.split("-")[0].split(".")[0])
        if key not in FIGURES:
            print(f"Unknown figure {arg}. See --list for the figure numbers.", file=sys.stderr)
            return 1
        gen, _ = FIGURES[key]
        result = gen()
        # Preserve the page boxes used by the manuscript.
        if key in {"fig02", "fig19", "fig20", "fig21", "fig22", "fig23"}:
            _crop_pdf(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
