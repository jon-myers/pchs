"""Smoke tests for the plotting helpers (headless, Agg backend)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from harmonic_space import plot

PTS = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]])


def test_make_plot_writes_file(tmp_path: Path) -> None:
    out = tmp_path / "lattice"
    plot.make_plot(PTS, str(out), primes=np.array([2, 3, 5]), legend=True)
    assert (tmp_path / "lattice.pdf").exists()
    assert (tmp_path / "lattice_legend.pdf").exists()


def test_make_2d_plot_writes_file(tmp_path: Path) -> None:
    out = tmp_path / "lattice2d"
    plot.make_2d_plot(np.array([[0, 0], [1, 0], [1, 1]]), str(out))
    assert (tmp_path / "lattice2d.pdf").exists()


def test_make_shell_plot_writes_file(tmp_path: Path) -> None:
    out = tmp_path / "shell"
    pts = np.array([[0, 0, 0], [1, 0, 0]])
    shell = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    plot.make_shell_plot(shell, pts, np.array([3, 5, 7]), str(out))
    assert (tmp_path / "shell.pdf").exists()


def test_plot_simple_trajectory_writes_file(tmp_path: Path) -> None:
    out = tmp_path / "traj"
    traj = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    plot.plot_simple_trajectory(traj, str(out))
    assert (tmp_path / "traj.pdf").exists()


def test_basic_lattice(tmp_path: Path) -> None:
    plot.plot_basic_hsl(PTS, str(tmp_path / "roles"), type="root_breakpoint")
    assert (tmp_path / "roles.pdf").is_file()
