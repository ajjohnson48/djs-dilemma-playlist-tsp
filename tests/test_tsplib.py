"""The TSPLIB reader, and Held-Karp's round trip against published optimal tour lengths.

Optima: TSPLIB, http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html.
gr24 (optimum 1272) needs a 1.7 GB table, so it is checked only by
experiments/tsplib_check.py, not here.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from src.common.validate import check_order
from src.held_karp.held_karp import held_karp_tour
from src.held_karp.tsplib import (
    GEO_PI,
    geo_distance_matrix,
    geo_radians,
    load_tsplib,
    nint,
    parse_tsplib,
    tour_length,
)

TSPLIB_DIR = Path(__file__).resolve().parent / "test_inputs" / "tsplib"

# A known symmetric 4 x 4 matrix, and how each EXPLICIT format lists it.
MATRIX = np.array([[0, 1, 2, 3],
                   [1, 0, 4, 5],
                   [2, 4, 0, 6],
                   [3, 5, 6, 0]], dtype=float)
FORMATS = {
    "FULL_MATRIX": "0 1 2 3 1 0 4 5 2 4 0 6 3 5 6 0",
    "UPPER_ROW": "1 2 3 4 5 6",  # row 0: 1 2 3 | row 1: 4 5 | row 2: 6
    "LOWER_ROW": "1 2 4 3 5 6",  # row 1: 1 | row 2: 2 4 | row 3: 3 5 6
    "UPPER_DIAG_ROW": "0 1 2 3 0 4 5 0 6 0",
    "LOWER_DIAG_ROW": "0 1 0 2 4 0 3 5 6 0",
}


def explicit_file(edge_format: str, numbers: str, dimension: int = 4, per_line: int = 3) -> str:
    """A small EXPLICIT .tsp file; numbers wrap every `per_line` (TSPLIB ignores line breaks)."""
    tokens = numbers.split()
    lines = [" ".join(tokens[i:i + per_line]) for i in range(0, len(tokens), per_line)]
    return "\n".join([
        "NAME : tiny",
        "TYPE : TSP",
        "COMMENT : made up for a test",
        f"DIMENSION : {dimension}",
        "EDGE_WEIGHT_TYPE : EXPLICIT",
        f"EDGE_WEIGHT_FORMAT : {edge_format} ",
        "EDGE_WEIGHT_SECTION",
        *lines,
        " EOF",
        "",
    ])


# --- EXPLICIT formats ----------------------------------------------------------------
@pytest.mark.parametrize("edge_format", FORMATS)
@pytest.mark.parametrize("per_line", [1, 3, 16])
def test_every_explicit_format_gives_the_same_matrix(edge_format, per_line):
    problem = parse_tsplib(explicit_file(edge_format, FORMATS[edge_format], per_line=per_line))
    np.testing.assert_array_equal(problem.distances, MATRIX)
    assert problem.distances.dtype == np.float64
    assert (problem.name, problem.comment, problem.dimension) == ("tiny", "made up for a test", 4)
    assert problem.edge_weight_type == "EXPLICIT" and problem.edge_weight_format == edge_format


def test_wrong_number_of_entries_is_an_error():
    with pytest.raises(ValueError, match="needs 10 numbers"):
        parse_tsplib(explicit_file("LOWER_DIAG_ROW", "0 1 0 2 4 0 3 5 6"))


@pytest.mark.parametrize("header, problem", [
    ("EDGE_WEIGHT_FORMAT : UPPER_COL", "unsupported EDGE_WEIGHT_FORMAT"),
    ("TYPE : ATSP", "only symmetric TSP"),
])
def test_unsupported_files_are_rejected(header, problem):
    text = explicit_file("FULL_MATRIX", FORMATS["FULL_MATRIX"])
    key = header.split(":")[0].strip()
    text = "\n".join(header if line.startswith(key) else line for line in text.splitlines())
    with pytest.raises(ValueError, match=problem):
        parse_tsplib(text)


def test_unsupported_edge_weight_type_is_rejected():
    text = "NAME: x\nTYPE: TSP\nDIMENSION: 2\nEDGE_WEIGHT_TYPE: ATT\nNODE_COORD_SECTION\n1 0 0\n2 3 4\nEOF\n"
    with pytest.raises(ValueError, match="unsupported EDGE_WEIGHT_TYPE"):
        parse_tsplib(text)


def test_nonzero_diagonal_is_rejected():
    with pytest.raises(ValueError, match="itself"):
        parse_tsplib(explicit_file("UPPER_DIAG_ROW", "1 1 2 3 0 4 5 0 6 0"))


# --- coordinate formats ----------------------------------------------------------------
def test_nint_rounds_halves_up_unlike_python_round():
    assert nint(2.5) == 3 and round(2.5) == 2
    assert nint(2.4999) == 2 and nint(0.0) == 0


def test_euc_2d_rounds_to_the_nearest_integer():
    text = ("NAME: pts\nTYPE: TSP\nDIMENSION: 4\nEDGE_WEIGHT_TYPE: EUC_2D\nNODE_COORD_SECTION\n"
            "1 0 0\n2 3 4\n3 1 1\n4 2.5 0\nEOF\n")
    d = parse_tsplib(text).distances
    assert d[0, 1] == 5  # 3-4-5 triangle
    assert d[0, 2] == 1  # sqrt(2) = 1.41 -> 1
    assert d[0, 3] == 3  # 2.5 -> 3 (halves round up)
    assert np.array_equal(d, d.T) and np.all(np.diag(d) == 0)


def test_geo_coordinates_are_degrees_and_minutes_truncated():
    # 39.57 = 39 degrees 57 minutes = 39.95 degrees (the FAQ's truncation).
    assert geo_radians(39.57) == pytest.approx(GEO_PI * (39 + 5 * 0.57 / 3) / 180)
    # Negative coordinates truncate toward zero, so south/west mirror north/east.
    assert geo_radians(-39.57) == pytest.approx(-geo_radians(39.57))
    # The manual's nint would make it 40 degrees minus 43 minutes: a different place.
    assert geo_radians(39.57, split_degrees=nint) == pytest.approx(GEO_PI * (40 + 5 * (-0.43) / 3) / 180)


def test_geo_distance_of_a_point_to_itself_is_zero():
    d = geo_distance_matrix(np.array([[38.24, 20.42], [39.57, 26.15]]))
    assert d[0, 0] == d[1, 1] == 0 and d[0, 1] == d[1, 0] > 0 and d[0, 1] == int(d[0, 1])


# --- the real files -------------------------------------------------------------------
@pytest.mark.parametrize("name, n, kind", [
    ("gr17", 17, "EXPLICIT"), ("gr21", 21, "EXPLICIT"), ("gr24", 24, "EXPLICIT"),
    ("ulysses16", 16, "GEO"), ("ulysses22", 22, "GEO"),
])
def test_benchmark_files_parse(name, n, kind):
    problem = load_tsplib(TSPLIB_DIR / f"{name}.tsp")
    d = problem.distances
    assert problem.dimension == n and d.shape == (n, n) and problem.edge_weight_type == kind
    assert np.array_equal(d, d.T) and np.all(np.diag(d) == 0)
    assert np.all(d == np.round(d)) and np.all(d[~np.eye(n, dtype=bool)] > 0)
    assert problem.comment  # every file has a COMMENT line


def test_gr17_first_entries_match_the_file():
    d = load_tsplib(TSPLIB_DIR / "gr17.tsp").distances
    # LOWER_DIAG_ROW starts: 0 | 633 0 | 257 390 0 | 91 661 228 0
    assert (d[1, 0], d[2, 0], d[2, 1], d[3, 0], d[3, 1], d[3, 2]) == (633, 257, 390, 91, 661, 228)


# --- Held-Karp against the published optima --------------------------------------------
@pytest.mark.parametrize("name, optimum", [
    ("ulysses16", 6859), ("gr17", 2085), ("gr21", 2707), ("ulysses22", 7013),
])
def test_held_karp_finds_the_published_optimal_tour(name, optimum):
    d = load_tsplib(TSPLIB_DIR / f"{name}.tsp").distances
    result = held_karp_tour(d)
    check_order(result.order, len(d))
    assert result.order[0] == 0
    assert result.cost == optimum  # exact: all distances are whole numbers
    assert tour_length(d, result.order) == optimum


def test_rounding_geo_degrees_would_give_the_wrong_optimum():
    """The pitfall in the TSPLIB FAQ: nint instead of truncation changes ulysses16's answer."""
    coordinates = load_tsplib(TSPLIB_DIR / "ulysses16.tsp").coordinates
    wrong = geo_distance_matrix(coordinates, split_degrees=nint)
    assert held_karp_tour(wrong).cost == 6809  # not the published 6859


def test_tour_length_closes_the_loop():
    assert tour_length(MATRIX, [0, 1, 2, 3]) == 1 + 4 + 6 + 3
    assert tour_length(MATRIX, [2]) == 0 and math.isclose(tour_length(MATRIX, []), 0)

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
