# The DJ's Dilemma: Ordering Playlists for Smooth Transitions

CSC 2400 — Design of Algorithms, Tennessee Tech · Term project comparing **brute force**, a **genetic algorithm** and **Held-Karp dynamic programming** on one problem: putting a set of songs in the order that makes every song-to-song transition as smooth as possible.

Repository: <https://github.com/ajjohnson48/djs-dilemma-playlist-tsp> · Proposal: [docs/proposal.md](docs/proposal.md) · References: [docs/references.md](docs/references.md)

## Project Overview

**Problem.** Given n songs, find the playing order whose transitions between consecutive songs are as smooth as possible, the way a DJ plans a set. With songs as cities and transition roughness as distance, this is the Traveling Salesperson Problem. A playlist never returns to its first song, so it is the *shortest Hamiltonian path* version: the cheapest route that visits every song exactly once.

**Input.** n songs, each with three Spotify audio features: tempo (beats per minute), key and mode (major/minor), and energy (0 to 1). From these, every pair of songs gets a transition cost from 0 (seamless) to 100 (jarring):

| Part | Weight | Rule |
|---|---|---|
| Tempo | 40 | Relative BPM gap; half or double tempo counts as a match. Grows linearly, full 40 at a gap of 16% or more. |
| Key | 35 | Steps apart on the Camelot wheel. Same key, a neighbor, or the relative major/minor cost nothing; each further step adds 35/6. |
| Energy | 25 | 25 × the difference in energy. |

The cost is symmetric (A→B costs the same as B→A). Implementation: [src/common/cost.py](src/common/cost.py).

**Output.** An order that plays every song exactly once. Its cost is the sum of its n − 1 transition costs. **The optimal order is the one with the minimum total cost.** A playlist and its reverse cost the same, so there are n!/2 distinct orders.

## Team Members

| Member | Owns | Also responsible for |
|---|---|---|
| Anthony Johnson | Brute force | Data loading, the transition cost, greedy and shuffle baselines, correctness tests |
| Christian Bolton | Held-Karp | Memory measurements, TSPLIB checks, the main scaling experiment |
| Trevor Snyder | Genetic algorithm | GA pilot study and the population/mutation experiments (RQ3) |

## Algorithms

All solvers take the same input, an n × n cost matrix (NumPy), and return the same `SolveResult` (order, cost, operation count, extra stats; [src/common/result.py](src/common/result.py)). Every result is checked to play each song exactly once and to cost what it claims ([src/common/validate.py](src/common/validate.py)).

1. **Brute force** (`src/brute_force/`). *Work in progress.* Builds every possible order, totals each one's n − 1 transitions, and keeps the cheapest, so the answer is guaranteed optimal. It skips each order's reverse, checking n!/2 orders: O(n · n!) time, O(n) memory.
2. **Genetic algorithm** (`src/genetic/`). *Work in progress.* Each individual is an order of the songs (a permutation); fitness is its total cost (lower is better). Tournament selection among 3, order crossover, inversion mutation, the best 2 orders carried over each generation; population 100, at most 3,000 generations with early stopping.
3. **Held-Karp dynamic programming** (`src/held_karp/`). *Work in progress.* C(S, j) = cost of the cheapest path that plays exactly the songs in set S and ends on song j; C(S, j) = min over k in S∖{j} of C(S∖{j}, k) + cost(k, j). Exact, O(n² · 2ⁿ) time and O(n · 2ⁿ) memory.

**Baselines** for lengths where no optimum is known (`src/baselines/`, *work in progress*): a **greedy** rule that always plays the most compatible song next, and a **random shuffle**.

## Repository Layout

```text
src/
  common/        shared code: Camelot keys, transition cost, data loading, instances, validation
  brute_force/   brute force
  held_karp/     Held-Karp dynamic programming
  genetic/       genetic algorithm
  baselines/     greedy and random shuffle
  solve.py       command-line runner for any algorithm on any instance
data/
  fetch_dataset.py   downloads and verifies the Spotify Songs CSV (data/raw/ is not committed)
experiments/     scripts that generate instances and run the experiments
tests/
  test_inputs/   instances/ (140 main), pilot/ (6 for GA tuning), example4.json, tsplib/
  expected_outputs/  hand-checked answers (example4.json)
results/         raw_data/ and graphs/ from the experiments (work in progress)
docs/            proposal.md, references.md
```

## Building and Running

Requirements: Python 3.10 or newer, plus the packages in `requirements.txt` (NumPy for `src/`; Matplotlib, psutil and pytest for experiments, plots and tests). Run everything from the repository root.

```bash
git clone https://github.com/ajjohnson48/djs-dilemma-playlist-tsp
cd djs-dilemma-playlist-tsp
python3 -m venv .venv && source .venv/bin/activate   # optional
make setup      # pip install -r requirements.txt
make data       # download data/raw/spotify_songs.csv and verify its SHA-256
make test       # run the test suite
make example    # solve the proposal's 4-song example with every algorithm
```

Without `make`:

```bash
python3 -m pip install -r requirements.txt
python3 data/fetch_dataset.py
python3 -m pytest -q
python3 -m src.solve --algorithm brute-force --instance tests/test_inputs/example4.json
```

Solve any instance with any algorithm:

```bash
python3 -m src.solve --algorithm {brute-force,held-karp,genetic,greedy,shuffle} \
                     --instance FILE [--seed N] [--quiet]
```

`--seed` applies to the random methods (genetic, shuffle). `--quiet` prints a one-line summary instead of the full playlist.

The test instances are committed, so the dataset is only needed to regenerate them (`make instances`) and for the data-loading tests (skipped when the CSV is missing). Experiment targets: `make pilot`, `make experiments`, `make rq3`, `make tsplib`, `make plots` (*work in progress*).

## Example Input and Output

Input: [tests/test_inputs/example4.json](tests/test_inputs/example4.json), four real songs from the playlist *Big Room House | Festival Bangers*:

| | Song | Tempo (BPM) | Key (Camelot) | Energy |
|---|---|---|---|---|
| A | Caribbean Rave - Instrumental Mix — W&W | 127.99 | E minor (9A) | 0.950 |
| B | Tremor - Sensation 2014 Anthem — Dimitri Vegas & Like Mike | 127.992 | F# minor (11A) | 0.939 |
| C | Spack Jarrow - Original Mix — W&W | 191.903 | G major (9B) | 0.975 |
| D | Louder - Radio Edit — Dimitri Vegas & Like Mike | 128.023 | C# major (3B) | 0.992 |

Transition costs (rounded): A–B 6, A–C 41, A–D 36, B–C 53, B–D 25, C–D 70. Of the 12 distinct orders, the best is **C → A → B → D**, costing 41 + 6 + 25 = 72 with rounded costs (71.4561 exactly), and the worst is A → D → C → B (159 rounded, 158.2728 exactly). Expected answers: [tests/expected_outputs/example4.json](tests/expected_outputs/example4.json).

Program output: *work in progress* (added once the solvers are in).

## Data and Test Instances

- **Dataset:** TidyTuesday *Spotify Songs* (2020-01-21): 32,833 rows from 471 playlists in six genres. Tracks with a zero tempo are dropped (one row), and each playlist keeps a song once (same track ID, or same title and artist ignoring case). Code: [src/common/dataset.py](src/common/dataset.py).
- **Instances:** for each length 4–25, 30, 40, 50, 60, 80 and 100, five instances, each n songs drawn at random from a randomly chosen playlist with at least n songs (the five come from five different playlists). Each instance has a fixed seed (`2400 × 10,000 + n × 10 + k`), so `make instances` rewrites byte-identical files. A separate pilot set (n = 15 and 30, three each, seed base 2401, playlists never used in the main set) is for tuning the GA. Code and file format: [src/common/instances.py](src/common/instances.py).
- **TSPLIB:** benchmark files with published optimal tours, for checking Held-Karp ([tests/test_inputs/tsplib/](tests/test_inputs/tsplib/)).

## Testing

`make test` runs the pytest suite in `tests/`: the Camelot mapping and step distances against hand-made tables, the cost function against the proposal's worked example (matrix, best and worst orders), cost-matrix symmetry and zero diagonal, half/double-tempo matching, the validation checks, the command-line runner, and the instance files (valid, as specified, and regenerated identically from the dataset). Solver tests: *work in progress*.

## Experimental Results

*Work in progress.* Planned evaluation (proposal, Section 7): run time (median over each length's five instances; for the GA over 10 seeded runs per instance), operation counts, peak memory and total cost; for the GA, percent gap from the Held-Karp optimum and how often it reaches the optimum; above about 20 songs, comparison with the best cost found, the greedy rule and a random shuffle. Raw data will go in `results/raw_data/` and graphs in `results/graphs/`.

## References

See [docs/references.md](docs/references.md) for the sources, dataset and benchmark files, and libraries used.
