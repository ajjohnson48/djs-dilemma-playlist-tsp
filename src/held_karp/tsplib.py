"""Read TSPLIB `.tsp` benchmark files into a distance matrix (for checking Held-Karp).

TSPLIB (Reinelt 1991 [proposal reference 6]; library and optimal values at
http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/) is the standard collection of
TSP instances with published optimal tour lengths. We run Held-Karp's round-trip version
on a few of them: if it reproduces the published optimum, the DP is right on data we did
not make ourselves.

A `.tsp` file is a header of `KEY : value` lines, then data sections, then `EOF`:

    NAME: gr17
    TYPE: TSP
    DIMENSION: 17
    EDGE_WEIGHT_TYPE: EXPLICIT
    EDGE_WEIGHT_FORMAT: LOWER_DIAG_ROW
    EDGE_WEIGHT_SECTION
     0 633 0 257 390 0 ...
    EOF

Supported (TSPLIB 95 manual, sections 1.1 and 2):

  EDGE_WEIGHT_TYPE: EXPLICIT   the distances are listed; EDGE_WEIGHT_FORMAT says which
                               part of the matrix, row by row:
      FULL_MATRIX     every entry                        n * n numbers
      UPPER_ROW       above the diagonal                 n(n-1)/2
      LOWER_ROW       below the diagonal                 n(n-1)/2
      UPPER_DIAG_ROW  above the diagonal, diagonal too   n(n+1)/2
      LOWER_DIAG_ROW  below the diagonal, diagonal too   n(n+1)/2
  EDGE_WEIGHT_TYPE: EUC_2D     points (x, y); distance = nint(Euclidean distance)
  EDGE_WEIGHT_TYPE: GEO        points (latitude, longitude) as DDD.MM (degrees.minutes);
                               great-circle distance in km, truncated to an integer

All TSPLIB distances are integers. The matrix is returned as float64 (what the solvers
take) holding whole numbers, so the tour lengths compare exactly with the published ones.

The GEO pitfall
---------------
A GEO coordinate such as 39.57 means 39 degrees 57 minutes. The manual's sample code
splits off the degrees with nint (round to nearest), which turns 39.57 into
40 degrees - 43 minutes; the TSPLIB FAQ says to truncate (39 degrees + 57 minutes), and
the published optima were computed that way. With truncation Held-Karp gets the
published optimum 6859 for ulysses16; with rounding it would get 6809.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Constants from the TSPLIB 95 manual, section 2.4 (GEO). PI is deliberately the
# 7-digit value the manual uses, not math.pi: the published distances depend on it.
GEO_PI = 3.141592
EARTH_RADIUS_KM = 6378.388

EXPLICIT_FORMATS = ("FULL_MATRIX", "UPPER_ROW", "LOWER_ROW", "UPPER_DIAG_ROW", "LOWER_DIAG_ROW")
COORDINATE_TYPES = ("EUC_2D", "GEO")

# Header keys whose value we keep; any other "KEY : value" line is read and ignored.
_SECTION_NAMES = ("NODE_COORD_SECTION", "EDGE_WEIGHT_SECTION", "DISPLAY_DATA_SECTION",
                  "FIXED_EDGES_SECTION", "TOUR_SECTION", "DEMAND_SECTION", "DEPOT_SECTION")


@dataclass
class TsplibInstance:
    """One parsed `.tsp` file."""

    name: str
    comment: str
    dimension: int
    edge_weight_type: str
    edge_weight_format: str | None  # only for EXPLICIT
    distances: np.ndarray  # n x n float64, whole numbers, zero diagonal
    coordinates: np.ndarray | None = None  # n x 2 for EUC_2D / GEO, else None


# --- distance rules --------------------------------------------------------------------
def nint(value: float) -> int:
    """TSPLIB's nint: round to the nearest integer, halves up ((int)(x + 0.5) in C).

    Python's round() would round halves to even (round(2.5) == 2), which is not the rule.
    """
    return int(math.floor(value + 0.5))


def geo_radians(coordinate: float, split_degrees=int) -> float:
    """Convert a TSPLIB GEO coordinate DDD.MM (degrees.minutes) to radians.

    split_degrees takes the whole degrees off: int (truncate toward zero) per the TSPLIB
    FAQ. It is a parameter only so the tests can show what the manual's nint would do.
    """
    degrees = split_degrees(coordinate)
    minutes = coordinate - degrees
    return GEO_PI * (degrees + 5.0 * minutes / 3.0) / 180.0


def geo_distance_matrix(coordinates: np.ndarray, split_degrees=int) -> np.ndarray:
    """Great-circle distances (km, truncated to integers) between GEO points (manual 2.4)."""
    n = len(coordinates)
    latitude = [geo_radians(lat, split_degrees) for lat, _ in coordinates]
    longitude = [geo_radians(lon, split_degrees) for _, lon in coordinates]
    distances = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue  # the formula below would give 1 for a point to itself, not 0
            q1 = math.cos(longitude[i] - longitude[j])
            q2 = math.cos(latitude[i] - latitude[j])
            q3 = math.cos(latitude[i] + latitude[j])
            # Clamp: rounding can push the argument a hair outside acos's [-1, 1].
            argument = max(-1.0, min(1.0, 0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)))
            distances[i, j] = int(EARTH_RADIUS_KM * math.acos(argument) + 1.0)
    return distances


def euc_2d_distance_matrix(coordinates: np.ndarray) -> np.ndarray:
    """Euclidean distances rounded with nint (manual 2.1)."""
    n = len(coordinates)
    distances = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                dx = coordinates[i][0] - coordinates[j][0]
                dy = coordinates[i][1] - coordinates[j][1]
                distances[i, j] = nint(math.sqrt(dx * dx + dy * dy))
    return distances


def explicit_matrix(numbers: list[float], n: int, edge_format: str) -> np.ndarray:
    """Build the full symmetric matrix from an EDGE_WEIGHT_SECTION's numbers."""
    if edge_format == "FULL_MATRIX":
        cells = [(i, j) for i in range(n) for j in range(n)]
    elif edge_format == "UPPER_ROW":
        cells = [(i, j) for i in range(n) for j in range(i + 1, n)]
    elif edge_format == "LOWER_ROW":
        cells = [(i, j) for i in range(n) for j in range(i)]
    elif edge_format == "UPPER_DIAG_ROW":
        cells = [(i, j) for i in range(n) for j in range(i, n)]
    elif edge_format == "LOWER_DIAG_ROW":
        cells = [(i, j) for i in range(n) for j in range(i + 1)]
    else:
        raise ValueError(f"unsupported EDGE_WEIGHT_FORMAT {edge_format!r} "
                         f"(supported: {', '.join(EXPLICIT_FORMATS)})")
    if len(numbers) != len(cells):
        raise ValueError(f"{edge_format} with DIMENSION {n} needs {len(cells)} numbers, "
                         f"the file has {len(numbers)}")
    distances = np.zeros((n, n), dtype=np.float64)
    for (i, j), value in zip(cells, numbers):
        distances[i, j] = value
        if edge_format != "FULL_MATRIX":
            distances[j, i] = value  # the other triangle is the mirror image
    return distances


# --- the file format ------------------------------------------------------------------
def parse_tsplib(text: str) -> TsplibInstance:
    """Parse the text of a symmetric TSPLIB `.tsp` file."""
    header: dict[str, str] = {}
    comments: list[str] = []
    sections: dict[str, list[str]] = {}
    current = None  # the data section being read, if any

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        word = line.split()[0].rstrip(":")
        if word == "EOF":
            break
        if word in _SECTION_NAMES:
            current = word
            sections[current] = []
            continue
        if ":" in line and not line[0].isdigit() and line[0] not in "+-.":
            # A "KEY : value" header line (keys can appear after a section, too).
            key, value = (part.strip() for part in line.split(":", 1))
            if key == "COMMENT":
                comments.append(value)
            else:
                header[key] = value
            current = None
            continue
        if current is None:
            raise ValueError(f"unexpected line outside any section: {raw_line!r}")
        sections[current].extend(line.split())

    problem_type = header.get("TYPE", "TSP").split()[0]
    if problem_type != "TSP":
        raise ValueError(f"only symmetric TSP files are supported, this one is TYPE {problem_type}")
    if "DIMENSION" not in header:
        raise ValueError("the file has no DIMENSION")
    n = int(header["DIMENSION"])
    edge_type = header.get("EDGE_WEIGHT_TYPE", "").upper()
    edge_format = header.get("EDGE_WEIGHT_FORMAT")
    coordinates = None

    if edge_type == "EXPLICIT":
        if edge_format is None:
            raise ValueError("EXPLICIT weights need an EDGE_WEIGHT_FORMAT")
        edge_format = edge_format.upper()
        numbers = [float(token) for token in sections.get("EDGE_WEIGHT_SECTION", [])]
        distances = explicit_matrix(numbers, n, edge_format)
    elif edge_type in COORDINATE_TYPES:
        tokens = sections.get("NODE_COORD_SECTION", [])
        if len(tokens) != 3 * n:
            raise ValueError(f"NODE_COORD_SECTION should have {n} lines of 'node x y', "
                             f"found {len(tokens)} numbers")
        coordinates = np.zeros((n, 2), dtype=np.float64)
        for line_start in range(0, len(tokens), 3):
            node = int(tokens[line_start])
            if not 1 <= node <= n:
                raise ValueError(f"node number {node} is outside 1..{n}")
            coordinates[node - 1] = (float(tokens[line_start + 1]), float(tokens[line_start + 2]))
        if edge_type == "GEO":
            distances = geo_distance_matrix(coordinates)
        else:
            distances = euc_2d_distance_matrix(coordinates)
    else:
        raise ValueError(f"unsupported EDGE_WEIGHT_TYPE {edge_type!r} "
                         f"(supported: EXPLICIT, {', '.join(COORDINATE_TYPES)})")

    if np.any(np.diag(distances) != 0):
        raise ValueError("the distance from a city to itself must be 0")
    return TsplibInstance(
        name=header.get("NAME", ""),
        comment=" ".join(comments),
        dimension=n,
        edge_weight_type=edge_type,
        edge_weight_format=edge_format if edge_type == "EXPLICIT" else None,
        distances=distances,
        coordinates=coordinates,
    )


def load_tsplib(path) -> TsplibInstance:
    """Read and parse a `.tsp` file."""
    return parse_tsplib(Path(path).read_text(encoding="utf-8"))


def tour_length(distances: np.ndarray, order) -> float:
    """Length of the closed tour visiting `order` and returning to its first city."""
    total = 0.0
    for current_city, next_city in zip(order, list(order[1:]) + list(order[:1])):
        total += float(distances[current_city, next_city])
    return total

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
