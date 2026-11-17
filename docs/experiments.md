# Experimental protocol

How we compare brute force, Held-Karp dynamic programming and the genetic algorithm (plus the greedy and random-shuffle baselines), written so that another student can repeat every measurement. The research questions are in the [proposal](proposal.md), Section 6:

- **RQ1.** As a playlist grows from 4 to 100 songs, how do run time and solution quality change for each algorithm, and at what length does each exact method stop being practical?
- **RQ2.** How close to the optimum does the genetic algorithm get, and how often does a single run reach it?
- **RQ3.** How do the GA's population size and mutation rate trade quality against time? (A separate experiment, `experiments/ga_parameters.py`; not covered here.)

"Practical" is defined in advance (proposal, RQ1): a median run time of **at most 60 seconds** over the five instances of a length, and **at most 8 GB of memory** (a typical laptop).

## 1. Commands

Run everything from the repository root.

```bash
make test         # the test suite (well under a minute)
make tsplib       # Held-Karp vs published TSPLIB optima  -> results/raw_data/tsplib_check.csv
make pilot        # GA pilot: chooses mutation rate and patience -> experiments/ga_settings.json
make experiments  # the main scaling experiment (RQ1, RQ2)  -> results/raw_data/scaling_*.csv
```

`make experiments` runs `python3 experiments/run_scaling.py`. Useful options:

| Option | Effect |
|---|---|
| `--quick` | smoke test: only n ≤ 8, 2 seeds, output in `results/tmp/quick/` (git-ignored) |
| `--only ALGO [ALGO ...]` | only these of `brute-force held-karp genetic greedy shuffle` |
| `--max-n N` | only instances with at most N songs |
| `--workers N` | parallel workers for the GA and the baselines (default 4) |
| `--skip-memory-pass` | leave out phase 3 |

The GA pilot must run first: the scaling script stops with a message if `experiments/ga_settings.json` is missing (unless the GA is left out with `--only`).

**Resuming.** Rows are appended to the CSV files as runs finish. If the experiment is interrupted, run the same command again: every run already in the CSVs is skipped, and the stop rules are re-derived from the rows already there. Rows with status `error` or `invalid`, and a half-written last line, are dropped and redone. To redo a run, delete its row (or the whole file).

## 2. Environment

The script records the machine and software of every session in `results/environment.json` (CPU model, cores, RAM, OS, Python and NumPy versions, worker count, date, and every setting below; deliberately not the git commit, whose hash changes when the history is rewritten). The machine used for our results:

| | |
|---|---|
| CPU | Qualcomm Oryon (ARM64), 12 cores of which 10 were online, up to 3.4 GHz |
| Memory | 15 GiB RAM, of which only about 5–6 GB is usually free (other applications stay open); no swap |
| OS | Linux 7.3 (aarch64) |
| Software | Python 3.13.5 (CPython), NumPy 2.2.4, psutil 7.0 |

Everything is single-threaded: worker processes set `OMP_NUM_THREADS=1` (and the other BLAS thread variables) before NumPy loads, so a run never uses more than one core. Other applications were open during the runs, as on any student laptop; repeated timings of the same run varied by under 1% (5 runs each of Held-Karp on `n019_1` and brute force on `n010_1`: coefficients of variation 0.8% and 0.1%).

## 3. Instances

All algorithms solve exactly the same files (`tests/test_inputs/instances/`, 140 of them):

- **Lengths:** 4, 5, …, 25, then 30, 40, 50, 60, 80, 100 songs; **5 instances per length**. *Change from the proposal:* it planned 4–21 and then 25; we added 22–24 so Held-Karp is measured as close to its limits as this machine allows instead of being projected from 21 songs.
- **How they were drawn:** for instance k of length n, a random number generator seeded with `2400 × 10,000 + n × 10 + k` picks one playlist with at least n songs from the Spotify Songs dataset, then n of its songs. The five instances of a length come from five different playlists. Details and the file format: `src/common/instances.py`; `make instances` regenerates byte-identical files.
- **Pilot instances** (`tests/test_inputs/pilot/`, n = 15 and 30) are used only to tune the GA; their playlists never appear in the main set.
- **TSPLIB:** five benchmark files with published optimal round trips (`tests/test_inputs/tsplib/`), used only to check Held-Karp (Section 9).

## 4. Algorithms and settings

| Algorithm | Code | Settings | Operation counted |
|---|---|---|---|
| Brute force | `src/brute_force/brute_force.py` | none | orders checked, n!/2 |
| Held-Karp | `src/held_karp/held_karp.py` | none | table updates, n(n − 1)·2ⁿ⁻² |
| Genetic algorithm | `src/genetic/genetic.py` | population 100, tournament 3, crossover rate 0.9, elite 2, at most 3,000 generations (proposal, Section 7); mutation rate and patience from the pilot (Section 12) | fitness evaluations |
| Greedy | `src/baselines/greedy.py` | none (tries every start) | transitions examined, n²(n − 1)/2 |
| Random shuffle | `src/baselines/shuffle.py` | none | 1 |

The operation counts are the algorithms' own units of work and are not comparable across algorithms; time is. Within one algorithm they let the analysis convert measured time into seconds per operation and project beyond the stop rules.

## 5. Trials and randomness

| Algorithm | Runs per instance | Seeds | Runs in total |
|---|---|---|---|
| Brute force | 1 (deterministic) | — | up to 140 |
| Held-Karp | 1 (deterministic) | — | up to 140 |
| Genetic algorithm | 10 | replicate r = 0–9 | 1,400 |
| Greedy | 1 (deterministic) | — | 140 |
| Random shuffle | 10 | replicate r = 0–9 | 1,400 |

- **Seed rule:** replicate r on an instance uses seed = (instance seed) × 100 + r, the same rule as the GA pilot. Every seed is fixed in advance and written in the CSV, so any single run can be repeated exactly (`python3 -m src.solve --algorithm genetic --instance FILE --seed SEED` uses the GA's default settings; the experiment's settings are in `environment.json`).
- **Deterministic methods run once per instance.** They give the same answer every time, and repeated timings differ by under 1% (Section 2); the five instances per length already give a median.
- **Summaries:** time is summarized by the **median** over a length's 5 instances (for the GA and shuffle, over all 50 runs of the length), as in the proposal. GA quality is reported as the percent gap from the optimum (mean and standard deviation over runs) and the success rate (share of runs whose cost equals the optimum, to within 10⁻⁹).
- **Reference cost.** For n ≤ 21 the Held-Karp cost is the proven optimum. Above that no optimum is known; the GA is compared with the best cost any method found on the instance, the greedy rule and the random shuffle.

## 6. Order of the runs (three phases)

1. **Exact methods, one run at a time, nothing else running.** Brute force, then Held-Karp, each over the lengths in increasing order, five instances per length. Each run gets its own fresh worker process.
2. **GA and baselines in a pool.** All GA, greedy and shuffle runs go through a pool of `--workers` processes (default 4), largest instances first (so the long runs do not end up last). The `workers` column records how many runs shared the machine; with 4 of 10 cores busy, these runs may be slightly slower than they would be alone.
3. **Memory pass** (Section 8).

## 7. Stop rules and safety limits

| Rule | When | Recorded as |
|---|---|---|
| **Time limit** | after all 5 instances of a length, if the method's median time exceeds **60 s**, it is not run at any larger length | `skipped_time` (with the median that triggered it) |
| **Memory guard** (Held-Karp) | before each run, if `estimate_table_bytes(n)` = 9 · n · 2ⁿ bytes is more than **50% of the memory available at that moment** (psutil) | `skipped_memory` (with the numbers) |
| **Hard timeout** | any single run still going after **15 minutes** is killed | `timeout` (counts as slower than any time in the median) |
| **Worker memory cap** | on Linux each worker may grow by at most 80% of available memory (RLIMIT_AS) | `error` with a MemoryError note |

The time limit is the proposal's 60-second rule applied as a stop rule, so the experiment documents where each exact method stops rather than running indefinitely. The memory guard is stricter than the 8 GB definition on purpose: this laptop usually has only about 5–6 GB free, and running out of memory would freeze it. The hard timeout and the memory cap are safety nets that should never trigger in a normal run.

Points that are skipped are **projected in the analysis, not measured**: time = (median seconds per operation at the largest measured lengths) × (operation count at the new length), and Held-Karp's memory = (measured bytes per table entry) × n · 2ⁿ. The exact rules and numbers are in Section 13.5. Every projected point is shown as projected (dashed) in the graphs.

## 8. How time and memory are measured

**Time.** `time.perf_counter()` around the solver call only, inside the worker process. Not timed: starting the process, imports, loading the instance and building its cost matrix, and checking the result. Each worker first solves a 4-song warm-up matrix once, so one-time setup is not charged to the first real run. Python's garbage collector stays on (it is part of the real cost).

**Memory** is measured in a separate pass, because the tool that measures it slows pure-Python code down several times. For one instance per length (`nNNN_1`, replicate 0) each algorithm is re-run in a fresh process:

- **`tracemalloc_peak_bytes`**: Python's `tracemalloc` records every allocation, NumPy arrays included; the peak is the most memory the call held at one time, beyond what existed when it started (the input matrix is not counted). This is the main memory number.
- **`maxrss_bytes`**: the process's peak resident memory (`ru_maxrss`), including the Python interpreter and NumPy themselves (about 35 MB on our machine; `rss_before_bytes` is the resident memory just before the call).

Brute force's memory pass stops at n = 9 (its memory is O(n) and does not grow); Held-Karp's covers every length where it was timed.

## 9. Correctness checks

- **Every result** is checked inside the worker before it is recorded: the order must play each song exactly once and its recomputed cost must equal the reported cost (`src/common/validate.py`); otherwise the run is `invalid`.
- **Held-Karp vs exhaustive search** (`tests/test_held_karp.py`): 230 random matrices with n ≤ 9 (symmetric, tie-heavy integer, and asymmetric), every playlist instance with n ≤ 9, and every entry C(S, j) of the table on small cases.
- **Held-Karp vs brute force** on the 30 playlist instances with n ≤ 9 (costs must agree; orders may differ when two playlists cost exactly the same).
- **TSPLIB** (`make tsplib`, `tests/test_tsplib.py`): Held-Karp's round trip reproduces the published optimal tour lengths of ulysses16 (6859), gr17 (2085), gr21 (2707), ulysses22 (7013) and gr24 (1272). Source of the optima: TSPLIB, <http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html>.

## 10. Output files

### `results/raw_data/scaling_runs.csv` (one row per timed run)

| Column | Meaning |
|---|---|
| `algorithm` | `brute-force`, `held-karp`, `genetic`, `greedy` or `shuffle` |
| `instance`, `n` | instance name (`n015_3`) and number of songs |
| `replicate`, `seed` | 0–9 and the run's seed for the GA and shuffle; empty for deterministic methods |
| `status` | `ok`; `skipped_time`, `skipped_memory` (not run, see Section 7); `timeout`. (`error`/`invalid` rows are redone on the next run, so a finished experiment has none.) |
| `time_s` | seconds of the solver call (Section 8) |
| `cost` | total transition cost of the order found |
| `operations` | the algorithm's own operation count (Section 4) |
| `generations`, `evaluations` | GA only: generations run and fitness evaluations |
| `table_bytes` | Held-Karp only: bytes of its table (for `skipped_memory` rows, the estimate that was refused) |
| `workers` | how many runs were going on at once (1 for the exact methods) |
| `timeout_s` | the hard timeout in force |
| `order` | the playing order found, as song indices separated by spaces |
| `stats` | the solver's extra statistics as JSON (e.g. the GA's stopping reason; Held-Karp's `table_entries`) |
| `note` | why a run was skipped, or the error |
| `finished_at` | when the row was written |

Derived quantities for the analysis: seconds per operation = `time_s / operations`; bytes per Held-Karp table entry = `table_bytes / stats.table_entries` (9); GA gap = 100 × (`cost` − optimum) / optimum, with the optimum from the Held-Karp row of the same instance.

### `results/raw_data/scaling_memory.csv` (one row per memory-pass run)

`algorithm, instance, n, replicate, seed, status` as above; `tracemalloc_peak_bytes`, `maxrss_bytes`, `rss_before_bytes` (Section 8); `table_bytes` (Held-Karp); `traced_time_s` (time under tracemalloc: **not** a timing result); `cost, operations, note, finished_at`.

### Other files

- `results/raw_data/ga_convergence.json`: for each length, the GA's best cost after every generation on `nNNN_1`, replicate 0 (index 0 = the random first generation), with the run's seed, cost and generation count: the data for a convergence plot.
- `results/environment.json`: one entry per session (machine, software, command, settings).
- `results/raw_data/tsplib_check.csv`: per TSPLIB file, the published optimum, Held-Karp's tour length and tour (cities numbered from 1, as in TSPLIB), time and table size.

## 11. Expected run time

On our machine: brute force ≈ 10 minutes (it passes 60 s at n = 12, about 110 s per instance, which is where it stops); Held-Karp about 2 minutes (≈ 10 s per instance at n = 23; n ≥ 24 is skipped by the memory guard on a machine with about 6 GB free); the GA and baselines a few minutes on 4 workers, depending on the pilot's patience; the memory pass about a minute. So the whole experiment takes roughly 15 minutes. (The actual run took about 14 minutes; Section 13.)

## 12. GA settings (from the pilot study)

*To be filled in by Trevor from `experiments/ga_settings.json`: the chosen mutation rate and patience, the selection rule, and the pilot's summary table.*

## 13. Results

The main run (one session, 3 November 2026, about 14 minutes including the memory pass) wrote 3,220 rows to `scaling_runs.csv`: 3,085 finished runs (`ok`), 95 brute-force rows `skipped_time` and 40 Held-Karp rows `skipped_memory`. There were no timeouts, errors or invalid results. Brute force and Held-Karp found the same cost on all 45 instances where both ran (largest difference 6 × 10⁻¹⁴, floating-point rounding), and no run of any algorithm beat an exact optimum. The graphs below are drawn by `experiments/plots_scaling.py` (`make plots`), which also returns these numbers as `key_numbers()`.

**Measured vs projected.** Everything in the tables is measured unless marked *projected*. Measured: brute-force times for n = 4–12, Held-Karp times for n = 4–23, the GA and baselines at every length, peak memory for every algorithm wherever it ran (brute force n ≤ 9). Projected: brute-force times for n ≥ 13 and Held-Karp times and memory for n ≥ 24. Projected values are always dashed lines without markers in the graphs.

### 13.1 Run time

![Run time by playlist length](../results/graphs/runtime_vs_n.png)

Median time per length (5 playlists; GA and shuffle: 50 runs):

| n | Brute force | Held-Karp | Genetic algorithm | Greedy | Random shuffle |
|---|---|---|---|---|---|
| 4 | 84 µs | 170 µs | 36 ms | 12 µs | 48 µs |
| 6 | 180 µs | 300 µs | 40 ms | 20 µs | 40 µs |
| 7 | 870 µs | 380 µs | 42 ms | 28 µs | 49 µs |
| 10 | 740 ms | 830 µs | 50 ms | 57 µs | 43 µs |
| 11 | 8.8 s | 1.2 ms | 55 ms | 66 µs | 36 µs |
| 12 | **112 s** (over 60 s) | 2.0 ms | 56 ms | 86 µs | 33 µs |
| 16 | *54 days (projected)* | 29 ms | 73 ms | 190 µs | 48 µs |
| 20 | *17,000 years (projected)* | 0.97 s | 88 ms | 350 µs | 47 µs |
| 23 | — | **10.5 s** | 120 ms | 520 µs | 55 µs |
| 25 | — | *49 s (projected)* | 130 ms | 650 µs | 43 µs |
| 26 | — | *107 s (projected)* | — | — | — |
| 50 | — | — | 510 ms | 4.8 ms | 67 µs |
| 100 | — | — | 1.2 s | 34 ms | 72 µs |

- **Brute force** stays practical up to n = 11 (8.8 s). Its median at n = 12 is 111.5 s, so the 60-second rule stopped it there. Each extra song multiplied its time by 9.9, 10.6, 12.0 and 12.6 from n = 9 to 12: about n per song, as O(n · n!) predicts.
- **Held-Karp** ran every length up to n = 23 (10.5 s); each extra song multiplied its time by about 2.2 (2.1–2.5 for n = 19–23), as O(n² · 2ⁿ) predicts. At its measured cost per table update, it would pass 60 s at n = 26 (49 s at 25, 107 s at 26), given a machine with enough memory (13.2).
- **Crossover:** brute force is faster up to n = 6 (less bookkeeping: 60 orders vs 160 table updates at n = 5). Held-Karp is faster from n = 7 on, and 55,000× faster at n = 12 (2.0 ms vs 111.5 s).
- **The heuristics stay fast.** The GA needs at most 1.2 s (n = 100), greedy 34 ms (its time grew 7.1× from n = 50 to 100, close to the 8× of O(n³)), and the shuffle about 50 µs at every length. The GA's time flattens at n ≥ 80 because nearly all runs hit the 3,000-generation budget (42 of 50 at n = 80, 49 of 50 at n = 100) instead of stopping early.
- **The exact methods' times barely depend on the songs.** The five playlists of a length took nearly identical times (brute force at n = 12: 111.4–111.6 s; Held-Karp at n = 23: 10.37–10.59 s), because both do the same amount of work on any input.

### 13.2 Memory

![Peak memory by playlist length](../results/graphs/memory_vs_n.png)

- **Held-Karp's memory is its table.** At n = 23 the tracemalloc peak was 1.79 GB, of which 1.74 GB is the table (9 bytes per entry: an 8-byte cost and a 1-byte parent); the process's peak resident memory was 1.85 GB. The peak per table entry fell from 9.86 to 9.50 to 9.28 bytes over n = 21–23 as the fixed working arrays became a smaller share. The table more than doubles with every song.
- **Projected:** 3.6 GB at n = 24, 7.55 GB (table) / about 7.8 GB (peak) at n = 25, and 15.7 / 16.2 GB at n = 26. So Held-Karp passes the 8 GB line at **n = 26**.
- **On our laptop the memory guard stopped it first:** at n = 24 the table (3.6 GB) needed more than half of the 5.9 GB that was free (2.95 GB), so n ≥ 24 was not run (`skipped_memory`).
- **The others need almost nothing:** brute force 2.2–3.8 KB (n ≤ 9; it keeps only the current and best order), the GA 79 KB at n = 4 to 1.0 MB at n = 100, greedy at most 330 KB, the shuffle about 2–3 KB.

### 13.3 Computational effort

![Computational effort by playlist length](../results/graphs/effort_vs_n.png)

Each algorithm counts its own unit, so the graph compares growth, not height: brute force checks n!/2 orders (12 at n = 4; 239.5 million at n = 12; 1.2 × 10¹⁸ at n = 20), Held-Karp does n(n − 1)·2ⁿ⁻² table updates (48 at n = 4; 135,168 at n = 12; 1.06 billion at n = 23), and the GA performs fitness evaluations (median 39,300 at n = 4, 294,100 at n = 100, bounded by its budget of 100 orders per generation for at most 3,000 generations). By count, Held-Karp does less work than brute force from n = 7 (1,344 vs 2,520), the same crossover as in time. At n = 4 the GA evaluates 39,300 orders where brute force checks all 12.

### 13.4 When each exact method stops being practical (RQ1)

| | 60-second limit | 8 GB limit | What stopped it on our laptop |
|---|---|---|---|
| Brute force | **n = 12** (measured: 8.8 s at 11, 112 s at 12) | never: a few KB at any n | the time limit, after n = 12 |
| Held-Karp | **n = 26** (projected: 49 s at 25, 107 s at 26) | **n = 26** (projected: 7.55 GB table at 25, 15.7 GB at 26) | the memory guard, from n = 24 (3.6 GB > half of 5.9 GB free) |

On a laptop with 8 GB actually free, both of Held-Karp's limits arrive at the same length, n = 26. On ours, with about 6 GB free and other applications running, memory came first.

### 13.5 How the projections were made

- **Time** = (seconds per operation) × (operation count at that length). Seconds per operation is the median of `time_s / operations` over all runs at the three largest measured lengths: brute force n = 10–12 (15 runs) gives **442 ns per order**; Held-Karp n = 21–23 (15 runs) gives **9.77 ns per table update**. The operation counts are exact: n!/2 and n(n − 1)·2ⁿ⁻².
  - Example: brute force at n = 15 = 442 × 10⁻⁹ s × 15!/2 (6.54 × 10¹¹ orders) = 2.9 × 10⁵ s ≈ 3.3 days. Held-Karp at n = 26 = 9.77 × 10⁻⁹ s × 26·25·2²⁴ (1.09 × 10¹⁰ updates) = 107 s.
  - Brute force's time per order still grows slowly with n (406, 442 and 466 ns at n = 10, 11, 12; each order is n − 1 additions), so its projections are **lower bounds**. Modeling time as proportional to n · n!/2 instead (40.2 ns per order per song) gives 4.6 days at n = 15 and 31,000 years at n = 20, instead of 3.3 days and 17,000 years. The conclusion is the same either way.
  - Held-Karp's time per update was flat at the largest lengths (9.4–9.9 ns at n = 21–23). Its projected times assume the table fits in memory.
- **Memory** = 9.28 bytes (the tracemalloc peak per table entry at n = 23, the largest measured) × n · 2ⁿ entries. The table alone is exactly 9 bytes per entry, so this slightly overestimates; the 8 GB crossing is n = 26 with either value.
- **Effort** uses the exact formulas, with no fitting.

### 13.6 TSPLIB check

Held-Karp's round trip reproduced all five published optimal tour lengths (`results/raw_data/tsplib_check.csv`; optima from TSPLIB's optimal-values page, Section 9):

| Instance | Cities | Published optimum | Held-Karp | Time |
|---|---|---|---|---|
| ulysses16 | 16 | 6859 | 6859 | 0.01 s |
| gr17 | 17 | 2085 | 2085 | 0.03 s |
| gr21 | 21 | 2707 | 2707 | 0.96 s |
| ulysses22 | 22 | 7013 | 7013 | 2.1 s |
| gr24 | 24 | 1272 | 1272 | 11.0 s |

### GA quality and RQ3

*To be added: the GA's gap from the optimum and success rate (RQ2), and the population size / mutation rate experiment (RQ3).*

AI Statement: Generative AI (Claude Opus 5.5) was used while making this document
