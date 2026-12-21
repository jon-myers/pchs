"""d-generality checks for descriptors flagged in the PR review."""

import numpy as np

from harmonic_space import core


def test_get_loops_any_dimension() -> None:
    assert core.get_loops(np.array([[0, 0], [1, 0], [0, 1], [1, 1]])) == 1.0       # 2D
    assert core.get_loops(np.array([[0, 0, 0, 0], [1, 0, 0, 0],
                                    [0, 1, 0, 0], [1, 1, 0, 0]])) == 1.0           # 4D
    assert core.get_loops(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])) == 0.0      # line


def test_get_routes_any_dimension() -> None:
    # a simple path has one route, in 2-D and 4-D alike
    assert core.get_routes(np.array([[0, 0], [1, 0], [2, 0]])) == 1.0
    assert core.get_routes(np.array([[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]])) == 1.0


def test_closed_routes() -> None:
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    assert core.get_routes(square) == 1
    # A cycle without a square face is also a single closed route.
    hexagon = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 0],
                        [0, 1, 1], [0, 0, 1], [1, 0, 1]])
    assert core.get_routes(hexagon) == 1
    # Every vertex of a cube is a junction, so each edge is a separate route.
    cube = np.array(list(np.ndindex(2, 2, 2)))
    assert core.get_routes(cube) == 12


def test_routes_count_components_independently() -> None:
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    line = np.array([[4, 0], [5, 0], [6, 0]])
    assert core.get_routes(np.vstack([square, square + 10, line, [20, 20]])) == 3
    # A square with a spur has one route back to its junction and one to the tip.
    assert core.get_routes(np.vstack([square, [2, 0]])) == 2


def test_get_complement_shell_any_dimension() -> None:
    # 2-D: complement shell of the point (2,1) is the full 3x2 box of points <= it
    shell = core.get_complement_shell(np.array([[2, 1]]))
    assert shell.shape[1] == 2
    assert {tuple(p) for p in shell.tolist()} == {(x, y) for x in range(3) for y in range(2)}
    # 4-D just needs to run and stay 4-dimensional
    shell4 = core.get_complement_shell(np.array([[1, 1, 1, 1]]))
    assert shell4.shape[1] == 4
