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
| Anthony Johnson | Brute force, genetic algorithm | Data loading, the transition cost, greedy and shuffle baselines, correctness tests, the GA pilot study and the population/mutation experiments (RQ3) |
| Christian Bolton | Held-Karp | Memory measurements, TSPLIB checks, the main scaling experiment |

Trevor Snyder, listed on the proposal, left the group before the implementation, so Anthony Johnson took over the genetic algorithm.

## Algorithms

All five solvers take the same input, the n × n transition-cost matrix (NumPy), and return the same `SolveResult`: the order, its cost, an operation count in the algorithm's own unit, and extra statistics ([src/common/result.py](src/common/result.py)). Before any result is printed or recorded it is checked to play each song exactly once and to cost what it claims ([src/common/validate.py](src/common/validate.py)). Numbers in brackets refer to [docs/references.md](docs/references.md).

| Algorithm | Optimal? | Time | Extra memory | `operations` counts |
|---|---|---|---|---|
| Brute force | yes | Θ(n · n!) | O(n) | orders checked: n!/2 |
| Held-Karp | yes | Θ(n² · 2ⁿ) | 9 · n · 2ⁿ bytes | table updates: n(n − 1) · 2ⁿ⁻² |
| Genetic algorithm | no | O(generations × 100 × n) | O(100 × n) | fitness evaluations: 100 + 98 per generation |
| Greedy | no | Θ(n³) | O(n) | transitions examined: n²(n − 1)/2 |
| Random shuffle | no | O(n) | O(n) | 1 |

### 1. Brute force ([src/brute_force/brute_force.py](src/brute_force/brute_force.py))

- Generates every ordering of the n songs with `itertools.permutations` and skips each order whose first song index is larger than its last. The cost is symmetric, so a playlist and its reverse cost the same, and exactly one of the two is kept: **n!/2 orders** (12 for 4 songs, 1,814,400 for 10).
- Adds up each order's n − 1 transition costs and keeps the cheapest (on an exact tie, the first order generated).
- No pruning: it is the exhaustive baseline, so its answer is guaranteed optimal.

### 2. Genetic algorithm ([src/genetic/genetic.py](src/genetic/genetic.py))

- **Individual:** a playing order (a permutation of the song indices). **Fitness:** its total transition cost; lower is better.
- **Generation 0:** 100 random orders.
- **Each new generation:**
  - **Elitism:** the 2 cheapest orders are copied over unchanged, so the best cost never gets worse.
  - **Selection:** each parent is the cheapest of 3 orders drawn at random (tournament selection [12]).
  - **Crossover:** with probability 0.9 a child is the order crossover (OX1 [5]) of its two parents: a random slice of parent 1 stays in place, and the remaining songs fill the other positions in the order parent 2 plays them. Otherwise the child is a copy of parent 1.
  - **Mutation:** with probability 0.5 the child gets one **simple inversion**: one random segment of the order is reversed (Larrañaga et al.'s name for it is simple inversion mutation, SIM [5]).
  - 98 children + 2 elites = the next 100 orders. OX1 and simple inversion always produce a valid order, unlike the single-point crossover and bit-flip mutation of a binary GA.
- **Stopping:** after at most 3,000 generations, or earlier once 400 generations in a row bring no cheaper order.
- **Settings:** population 100, tournament size 3, crossover rate 0.9, 2 elites and the 3,000-generation budget are the proposal's; the mutation rate (0.5) and patience (400) were chosen by a pilot study on separate instances, with a selection rule fixed in advance ([docs/experiments.md](docs/experiments.md), `experiments/ga_settings.json`).
- **Randomness:** one NumPy generator per run, created from `seed`: the same seed gives the same run. The experiments give each instance 10 seeded runs.
- The operators work on all children of a generation at once with NumPy arrays (the tests check the batched OX1 against a plain one-child-at-a-time version). It is a heuristic: there is no guarantee that it finds the optimum.

### 3. Held-Karp dynamic programming ([src/held_karp/held_karp.py](src/held_karp/held_karp.py))

- **Subproblem:** C(S, j) = the cost of the cheapest path that plays exactly the songs in set S, once each, and ends on song j.
- **Recurrence** [4]: C({j}, j) = 0; C(S, j) = min over k ∈ S ∖ {j} of C(S ∖ {j}, k) + cost(k, j). The answer is the minimum over j of C(all songs, j), and following the stored k ("parent") behind each minimum back from the answer recovers the order.
- **Silence node:** classic Held-Karp finds the cheapest *round trip*, but a playlist is an open path. We add a "silence" node that costs nothing to leave or enter, so the cheapest round trip through silence is exactly the cheapest playlist. In the code this is simply the start value C({j}, j) = 0 and the free choice of the last song j.
- **Layered NumPy vectorization:** a set of songs is a bitmask, so the table is a 2ⁿ × n array. A set only depends on sets one song smaller, so the table is filled layer by layer (all sets of 2 songs, then 3, and so on). Within a layer, for each end song j, a whole batch of sets is computed at once: gather the rows C(S ∖ {j}, ·), add the column cost(·, j) and take each row's minimum. This is the same recurrence with the same O(n² · 2ⁿ) work; NumPy just runs the inner loops in compiled code. Big layers are split into batches so the temporary arrays stay small next to the table.
- **Memory:** n · 2ⁿ table entries, each a float64 cost and an int8 parent: 9 · n · 2ⁿ bytes, more than doubling with every added song.
- `held_karp_tour` is the round-trip version (no silence node), used to check the code against the published TSPLIB optima [6, 9].

### Baselines ([src/baselines/](src/baselines/))

Reference points for long playlists, where no optimum is known:

- **Greedy** (`greedy.py`): from a starting song, always play the unplayed song with the cheapest transition next (the nearest-neighbor rule, like Spotify's HAM-1 sequencer [2]). It is run from every starting song and the cheapest playlist is kept; ties go to the lowest index.
- **Random shuffle** (`shuffle.py`): one uniformly random order from `numpy.random.default_rng(seed)`, what a music player's shuffle does. Its expected cost is (n − 1) × the average transition cost.

## Repository Layout

```text
src/
  common/            Camelot keys, transition cost, data loading, instances, result type, validation
  brute_force/       brute force
  held_karp/         Held-Karp dynamic programming, plus the TSPLIB file reader (tsplib.py)
  genetic/           genetic algorithm
  baselines/         greedy and random shuffle
  solve.py           command-line runner for any algorithm on any instance
data/
  fetch_dataset.py   downloads and verifies the Spotify Songs CSV (data/raw/ is not committed)
experiments/
  make_instances.py  generates the test instances
  ga_pilot.py        GA pilot study; writes ga_settings.json (the chosen GA settings)
  run_scaling.py     main scaling experiment (measure.py: timing and memory in worker processes)
  ga_parameters.py   RQ3: population size and mutation rate sweeps
  tsplib_check.py    Held-Karp against published TSPLIB optima
  make_plots.py      draws every graph and writes results/summary.json (plots_*.py, plot_style.py, analysis.py)
tests/
  test_inputs/       instances/ (140 main), pilot/ (6 for GA tuning), example4.json, tsplib/
  expected_outputs/  hand-checked answers (example4.json)
results/
  raw_data/          every measured run (CSV and JSON), committed
  graphs/            the graphs (PNG), drawn by make plots
  summary.json       key numbers collected by make plots
  summary.md         the results in tables, with links to the graphs
  environment.json   machine, software and settings of each experiment session
docs/
  proposal.md        the approved proposal
  experiments.md     the experimental protocol: instances, settings, trials, stop rules, measurements
  references.md      sources, data, benchmark files and libraries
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

The test instances are committed, so the dataset is only needed to regenerate them (`make instances`) and for the data-loading tests (skipped when the CSV is missing).

### Reproducing the experiments

| Command | Script | Writes | Time on our machine |
|---|---|---|---|
| `make tsplib` | `experiments/tsplib_check.py` | `results/raw_data/tsplib_check.csv` | about 15 s |
| `make pilot` | `experiments/ga_pilot.py` | `results/raw_data/ga_pilot.csv`, `experiments/ga_settings.json` | about 20 s |
| `make experiments` | `experiments/run_scaling.py` | `results/raw_data/scaling_runs.csv`, `scaling_memory.csv`, `ga_convergence.json`; `results/environment.json` | about 14 min |
| `make rq3` | `experiments/ga_parameters.py` | `results/raw_data/ga_parameters.csv` | about 2 min |
| `make plots` | `experiments/make_plots.py` | `results/graphs/*.png`, `results/summary.json` | about 2 s (4 s with `--slides`) |

- Times are from our laptop (Qualcomm Oryon ARM, 10 of its 12 cores online, Python 3.13; details in [docs/experiments.md](docs/experiments.md), Section 2). Most of the scaling experiment is brute force at 12 songs: about 2 minutes per instance, the length where its median passes the 60-second limit and it stops.
- Run the pilot before the scaling experiment, which reads the GA settings from `experiments/ga_settings.json` (committed, so this only matters if you delete it).
- **The raw results are committed, and the pilot, scaling and RQ3 scripts resume:** they skip every run already recorded in `results/raw_data/`. On a fresh clone they therefore finish almost at once, and `make plots` redraws everything from the committed data. To measure again from scratch, move the relevant CSV out of `results/raw_data/` first ([docs/experiments.md](docs/experiments.md), Section 1).
- `python3 experiments/make_plots.py --slides DIR` also draws the dark, large-text versions of the graphs used in the slides into `DIR`.

## Example Input and Output

Input: [tests/test_inputs/example4.json](tests/test_inputs/example4.json), four real songs from the playlist *Big Room House | Festival Bangers*:

| | Song | Tempo (BPM) | Key (Camelot) | Energy |
|---|---|---|---|---|
| A | Caribbean Rave - Instrumental Mix — W&W | 127.99 | E minor (9A) | 0.950 |
| B | Tremor - Sensation 2014 Anthem — Dimitri Vegas & Like Mike | 127.992 | F# minor (11A) | 0.939 |
| C | Spack Jarrow - Original Mix — W&W | 191.903 | G major (9B) | 0.975 |
| D | Louder - Radio Edit — Dimitri Vegas & Like Mike | 128.023 | C# major (3B) | 0.992 |

Transition costs (rounded): A–B 6, A–C 41, A–D 36, B–C 53, B–D 25, C–D 70. Of the 12 distinct orders, the best is **C → A → B → D**, costing 41 + 6 + 25 = 72 with rounded costs (71.4561 exactly), and the worst is A → D → C → B (159 rounded, 158.2728 exactly). Expected answers: [tests/expected_outputs/example4.json](tests/expected_outputs/example4.json).

Output of `make example` (the brute-force run in full; the other algorithms are run with `--quiet`, and only their summary lines are shown; times vary from run to run):

```text
$ python3 -m src.solve --algorithm brute-force --instance tests/test_inputs/example4.json
Instance   example4 (4 songs from "Big Room House | Festival Bangers", edm)
Algorithm  brute-force

    #  title — artist                                                BPM  key  energy
    1  Spack Jarrow - Original Mix — W&W                           191.9   9B   0.975
         -> transition  40.625  (tempo 40.000 + key  0.000 + energy  0.625)
    2  Caribbean Rave - Instrumental Mix — W&W                     128.0   9A   0.950
         -> transition   6.112  (tempo  0.004 + key  5.833 + energy  0.275)
    3  Tremor - Sensation 2014 Anthem — Dimitri Vegas & Like Mike  128.0  11A   0.939
         -> transition  24.719  (tempo  0.061 + key 23.333 + energy  1.325)
    4  Louder - Radio Edit — Dimitri Vegas & Like Mike             128.0   3B   0.992

Total cost   71.4561  (sum of 3 transitions, each 0 = seamless to 100 = jarring)
Operations   12
Wall time    0.000116 s
Stats        orders_checked=12, additions=36, permutations_generated=24

held-karp    example4  n=4  cost=71.4561  operations=48  time=0.000236 s
genetic      example4  n=4  cost=71.4561  operations=39,300  time=0.038596 s
greedy       example4  n=4  cost=71.4561  operations=24  time=0.000015 s
shuffle      example4  n=4  cost=128.2706  operations=1  time=0.002964 s
```

Brute force, Held-Karp, the GA and greedy all find the optimal playlist C → A → B → D (71.4561); the seeded random shuffle plays A → B → C → D (128.2706). Brute force checked 12 = 4!/2 orders. The GA's 39,300 fitness evaluations are its first generation (100) plus 400 generations of 98 children: it already had the optimum in generation 0 and stopped after its patience of 400 generations without improvement.

## Data and Test Instances

- **Dataset:** TidyTuesday *Spotify Songs* (2020-01-21): 32,833 rows from 471 playlists in six genres. Tracks with a zero tempo are dropped (one row), and each playlist keeps a song once (same track ID, or same title and artist ignoring case). Code: [src/common/dataset.py](src/common/dataset.py).
- **Instances:** for each length 4–25, 30, 40, 50, 60, 80 and 100, five instances, each n songs drawn at random from a randomly chosen playlist with at least n songs (the five come from five different playlists). Each instance has a fixed seed (`2400 × 10,000 + n × 10 + k`), so `make instances` rewrites byte-identical files. A separate pilot set (n = 15 and 30, three each, seed base 2401, playlists never used in the main set) is for tuning the GA. Code and file format: [src/common/instances.py](src/common/instances.py).
- **TSPLIB:** benchmark files with published optimal tours, for checking Held-Karp ([tests/test_inputs/tsplib/](tests/test_inputs/tsplib/)).

## Testing

`make test` (or `python3 -m pytest -q`) runs **849 tests** in about 10 seconds. Tests that need the dataset skip themselves when `data/raw/spotify_songs.csv` is missing (`make data` fetches it).

- **Data and cost:** `test_camelot.py` (all 24 key-to-Camelot mappings and step distances against hand-made tables), `test_cost.py` (the cost matrix of the proposal's example, its best and worst orders, symmetry, half/double tempo, each penalty), `test_instances.py` (every instance file is valid, as specified, and regenerated byte-for-byte from the dataset), `test_validate.py` (the result checks catch missing, repeated and out-of-range songs and wrong costs), `test_solve.py` (the command-line runner).
- **Solvers:**
  - `test_brute_force.py`: the proposal's example, an independently written exhaustive minimum on 25 random matrices, exactly n!/2 orders checked, ties and edge cases.
  - `test_held_karp.py`: an independent exhaustive search on 230 random matrices with n ≤ 9 (symmetric, tie-heavy and asymmetric), every playlist instance with n ≤ 9, every table entry C(S, j) on small cases, the operation-count formula, and the silence node against a round trip with a free extra city.
  - `test_genetic.py`: each operator (OX1 against a plain-Python version, simple inversion, tournament selection), elitism, reproducibility from a seed, both stopping rules, optimality on small instances, validity on large ones.
  - `test_baselines.py`: greedy on hand-worked cases (including one where it misses the optimum from every start), its tie rules and best-of-all-starts result; the shuffle's validity and seeding.
- **Cross-solver** (`test_all_solvers.py`): all five algorithms on the 31 instances with at most 9 songs. Every output is valid; brute force and Held-Karp report the same optimal cost; no other method ever reports a cost below it.
- **TSPLIB** (`test_tsplib.py`): the TSPLIB reader (matrix formats, GEO distances), and Held-Karp's round trip reproduces the published optimal tour lengths of ulysses16 (6859), gr17 (2085), gr21 (2707) and ulysses22 (7013). gr24 (1272) needs a 1.7 GB table, so only `make tsplib` checks it.

## Experimental Results

The full protocol is in [docs/experiments.md](docs/experiments.md); all numbers, tables and graphs are in **[results/summary.md](results/summary.md)**, and every individual run is in [results/raw_data/](results/raw_data/).

**How the algorithms are evaluated**

- **Same inputs:** all five algorithms solve the same 140 playlist instances (5 per length for 4–25, 30, 40, 50, 60, 80 and 100 songs). Deterministic methods run once per instance; the GA and the shuffle run 10 times with fixed seeds.
- **Effort:** run time of the solver call only, summarized by the median over a length's 5 playlists (GA and shuffle: over its 50 runs); peak memory traced with `tracemalloc` in a separate pass; each algorithm's own operation count.
- **Practical** means a median of at most 60 seconds and at most 8 GB of memory (proposal, RQ1). An exact method stops at the first length whose median passes 60 s; longer lengths are **projected** from its measured time per operation and are always drawn dashed, never reported as measurements.
- **Quality:** the gap, in percent above a reference cost. The reference is the proven optimum where an exact method finished (up to 23 songs); above that it is the best cost any run found, which is not a proven optimum.
- **Correctness:** every result is validated (each song once, cost recomputed); brute force and Held-Karp agree wherever both ran; Held-Karp reproduces 5 of 5 published TSPLIB optima.
- **Machine:** a Qualcomm Oryon (ARM64) laptop with 10 cores online and 16 GB of RAM (about 6 GB free), Python 3.13.5, NumPy 2.2.4. The scaling experiment took 13.6 minutes.

**RQ1: run time and practical limits.** *Measured:* brute force is practical up to 11 songs (median 8.8 s) and took 111.5 s at 12; Held-Karp was measured up to 23 songs (median 10.5 s, peak memory 1.79 GB) and is faster than brute force from 7 songs on (54,975× faster at 12). *Projected:* Held-Karp would pass both one minute and 8 GB at 26 songs. On this laptop its memory guard stopped it first, at 24 songs (a 3.62 GB table against about 3 GB allowed). The GA and greedy need at most 1.2 s and 34 ms at 100 songs.

**RQ2: how close the GA gets.** Against the optimum (up to 23 songs) the GA's mean gap is at most 1.41%: 758 of 1,000 runs were optimal, and the best of 10 runs was optimal on 99 of 100 playlists. Against the best known cost the mean gap grows to 2.61% at 30 songs, 5.81% at 50 and 13.5% at 100. At 80 and 100 songs greedy beats the GA's average (6.98% vs 8.36%; 0.58% vs 13.5%), because the GA runs out of its 3,000-generation budget there (84% and 98% of runs stop at the cap while still improving). A random shuffle costs 24% to 178% more than the optimum, so ordering matters.

**RQ3: population size and mutation rate.** Population 100 had the lowest mean gap at both 20 and 50 songs; 200 and 400 are slower and, under the same generation budget, clearly worse at 50 songs (13.68% and 15.04%). Without mutation the GA stalls (17.44% at 20 songs, 73.36% at 50); rates from 0.1 to 0.5 are statistically tied at 50 songs, and 0.5 is best at 20.

![Median run time by playlist length](results/graphs/runtime_vs_n.png)

![Peak memory by playlist length](results/graphs/memory_vs_n.png)

![Quality of the GA, greedy and random shuffle at every length](results/graphs/quality_all_n.png)

![GA population size: quality and time](results/graphs/ga_population.png)

More graphs (operation counts, GA success rate and convergence, mutation rate, pilot study) and every table: [results/summary.md](results/summary.md). Key numbers as JSON, for reuse: [results/summary.json](results/summary.json). Limitations (one cost function and one dataset, no proven optimum above 23 songs, GA settings tuned at two lengths and a fixed generation budget, one parameter varied at a time in RQ3) are listed in [docs/experiments.md](docs/experiments.md), Section 13.7.

## References

See [docs/references.md](docs/references.md) for the sources, dataset and benchmark files, and libraries used.

AI Statement: Generative AI (Claude Opus 5.5, Anthropic) was used to assist with writing and testing code, running experiments and drafting documentation.
