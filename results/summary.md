# Results summary

The answers to the three research questions ([proposal](../docs/proposal.md), Section 6), with the key numbers and graphs. Every number here comes from [`summary.json`](summary.json), which `make plots` computes from the raw measurements in [`raw_data/`](raw_data/). How the measurements were made: [docs/experiments.md](../docs/experiments.md).

**Machine:** Qualcomm Oryon (ARM64), 10 cores online, 16.2 GB RAM (6.1 GB free at the start), Python 3.13.5, NumPy 2.2.4. The scaling experiment wrote 3,220 rows in 13.6 minutes (3,085 finished runs; 95 skipped by the 60-second rule and 40 by the memory guard).

**Measured vs projected.** Every number is measured unless it is marked *projected*. A projection is the measured time per operation times the operation count at a larger length (or, for Held-Karp's memory, the measured bytes per table entry times the table size). Projections are shown dashed in the graphs and are never measurements.

**Terms.** Gap = 100 × (cost − reference) / reference. The reference is the proven optimum (brute force or Held-Karp) for n ≤ 23; above that it is the **best known** cost, the lowest cost any run of any experiment found, which is *not* a proven optimum. A run *reaches* the reference when its cost equals it to within a relative 10⁻⁹. GA numbers are over 5 playlists × 10 seeds = 50 runs per length.

## RQ1: run time, memory, and where the exact methods stop

**Answer.** Brute force is practical up to **11 songs** (median 8.8 s) and crosses the one-minute limit at **12** (111.5 s, measured). Held-Karp was measured up to **23 songs** (median 10.5 s, peak memory 1.79 GB); its 60-second and 8 GB limits are both *projected* at n = 26. On this laptop memory stopped it first: from n = 24 its table (3.62 GB) was larger than the run's memory guard allowed. Held-Karp is faster than brute force from n = 7, and 54,975× faster at n = 12.

| | Brute force | Held-Karp |
|---|---|---|
| Largest length with median ≤ 60 s (measured) | 11 songs: 8.8 s | 23 songs: 10.5 s |
| Stopped at | 12 songs: median 111.5 s, over 60 s (measured) | 24 songs, by the memory guard: table 3.62 GB > 2.95 GB (half of the 5.9 GB free) |
| Measured time per operation | 442.2 ns per order checked (fit on n = 10–12) | 9.77 ns per table update (fit on n = 21–23) |
| Peak memory at the largest measured length | O(n): only the current and best order | 1.79 GB at n = 23 (table 1.74 GB; 9.28 bytes per table entry) |
| First length over 60 s | 12 (measured) | 26 (*projected*) |
| First length over 8 GB | never (O(n) memory) | 26 (*projected*) |

*Projected*, not measured: brute force beyond 12 songs, Held-Karp beyond 23.

| n | Brute force (*projected*) |
|---|---|
| 13 | 23 minutes |
| 14 | 5.4 hours |
| 15 | 3.3 days |
| 16 | 54 days |
| 20 | 17,000 years |

| n | Held-Karp time (*projected*) | Held-Karp table (*projected*) |
|---|---|---|
| 24 | 22.6 s | 3.62 GB |
| 25 | 49.2 s | 7.55 GB |
| 26 | 106.5 s | 15.70 GB |
| 27 | 230.1 s |  |
| 28 | 495.7 s |  |
| 29 | 1,064.8 s |  |
| 30 | 2,281.8 s | 290 GB |

Brute-force projections use 442.2 ns per order; they are lower bounds: time per order grows slowly with n. Held-Karp's use 9.77 ns per update and 9.28 bytes per table entry.

The heuristics stay fast at 100 songs: median 1.2 s for the GA, 34 ms for greedy, 72 µs for a shuffle.

**Correctness check (TSPLIB).** Held-Karp's round trip matched the published optimum on 5 of 5 benchmark files:

| File | Cities | Published optimum | Held-Karp | Time |
|---|---|---|---|---|
| ulysses16 | 16 | 6,859 | 6,859 | 0.015 s |
| gr17 | 17 | 2,085 | 2,085 | 0.029 s |
| gr21 | 21 | 2,707 | 2,707 | 0.956 s |
| ulysses22 | 22 | 7,013 | 7,013 | 2.112 s |
| gr24 | 24 | 1,272 | 1,272 | 11.022 s |

![Run time by playlist length](graphs/runtime_vs_n.png)

![Peak memory by playlist length](graphs/memory_vs_n.png)

![Operations by playlist length](graphs/effort_vs_n.png)

## RQ2: how close the genetic algorithm gets

**Answer.** Where the optimum is known (n ≤ 23), the GA's mean gap is at most **1.41%**: **758 of 1,000** single runs found the optimum, and the best of 10 runs was optimal on 99 of 100 playlists (the miss is at n = 18). Single runs first miss the optimum at n = 11. Above 23 songs, against the best known cost, the mean gap grows: 2.61% at 30 songs, 5.81% at 50, 13.5% at 100. **At 80 and 100 songs greedy beats the GA's mean** (6.98% vs 8.36%; 0.58% vs 13.5%): there the GA is budget-limited, with 84% and 98% of runs stopped by the 3,000-generation cap rather than by running out of patience, that is, while still improving.

| n | Reference | GA mean gap (sd) | GA runs reaching it | GA best of 10 | GA median time | GA runs at the cap | Greedy gap | Shuffle gap |
|---|---|---|---|---|---|---|---|---|
| 4 | optimum | 0.00% (0.00) | 100% | 0.00% | 0.036 s | 0% | 0.00% | 24.2% |
| 8 | optimum | 0.00% (0.00) | 100% | 0.00% | 0.043 s | 0% | 0.00% | 61.4% |
| 11 | optimum | 0.06% (0.31) | 96% | 0.00% | 0.055 s | 0% | 2.98% | 93.8% |
| 12 | optimum | 0.17% (0.54) | 90% | 0.00% | 0.056 s | 0% | 3.81% | 91.5% |
| 15 | optimum | 0.67% (1.34) | 64% | 0.00% | 0.064 s | 0% | 5.43% | 162.8% |
| 18 | optimum | 0.93% (1.22) | 36% | 0.09% | 0.087 s | 0% | 2.91% | 134.3% |
| 20 | optimum | 1.36% (1.73) | 40% | 0.00% | 0.088 s | 0% | 3.79% | 145.7% |
| 23 | optimum | 1.41% (1.58) | 34% | 0.00% | 0.118 s | 0% | 4.61% | 158.3% |
| 24 | best known | 1.61% (1.95) | 44% | 0.00% | 0.129 s | 0% | 6.61% | 148.7% |
| 25 | best known | 1.76% (1.70) | 30% | 0.00% | 0.130 s | 0% | 5.79% | 170.3% |
| 30 | best known | 2.61% (2.18) | 10% | 0.00% | 0.172 s | 0% | 6.07% | 201.5% |
| 40 | best known | 5.08% (4.46) | 10% | 0.00% | 0.290 s | 0% | 6.80% | 305.5% |
| 50 | best known | 5.81% (3.70) | 6% | 0.64% | 0.510 s | 10% | 8.37% | 267.0% |
| 60 | best known | 5.48% (4.24) | 10% | 0.00% | 0.700 s | 26% | 7.27% | 292.0% |
| 80 | best known | 8.36% (5.52) | 8% | 0.23% | 1.018 s | 84% | 6.98% | 360.3% |
| 100 | best known | 13.50% (5.88) | 2% | 3.65% | 1.180 s | 98% | 0.58% | 380.7% |

<details><summary>Every length</summary>

| n | Reference | GA mean gap (sd) | GA runs reaching it | GA best of 10 (playlists optimal) | GA mean generations | GA runs at the cap | Greedy gap (playlists optimal) | Greedy beats GA mean | Shuffle gap |
|---|---|---|---|---|---|---|---|---|---|
| 4 | optimum | 0.00% (0.00) | 100% | 0.00% (5 of 5) | 400 | 0% | 0.00% (5 of 5) | 0 of 5 | 24.2% |
| 5 | optimum | 0.00% (0.00) | 100% | 0.00% (5 of 5) | 400 | 0% | 0.38% (4 of 5) | 0 of 5 | 43.1% |
| 6 | optimum | 0.00% (0.00) | 100% | 0.00% (5 of 5) | 402 | 0% | 0.00% (5 of 5) | 0 of 5 | 46.1% |
| 7 | optimum | 0.00% (0.00) | 100% | 0.00% (5 of 5) | 406 | 0% | 4.00% (3 of 5) | 0 of 5 | 61.6% |
| 8 | optimum | 0.00% (0.00) | 100% | 0.00% (5 of 5) | 409 | 0% | 0.00% (5 of 5) | 0 of 5 | 61.4% |
| 9 | optimum | 0.00% (0.00) | 100% | 0.00% (5 of 5) | 424 | 0% | 1.62% (1 of 5) | 0 of 5 | 75.6% |
| 10 | optimum | 0.00% (0.00) | 100% | 0.00% (5 of 5) | 423 | 0% | 2.82% (1 of 5) | 0 of 5 | 85.7% |
| 11 | optimum | 0.06% (0.31) | 96% | 0.00% (5 of 5) | 472 | 0% | 2.98% (0 of 5) | 0 of 5 | 93.8% |
| 12 | optimum | 0.17% (0.54) | 90% | 0.00% (5 of 5) | 478 | 0% | 3.81% (2 of 5) | 0 of 5 | 91.5% |
| 13 | optimum | 0.00% (0.00) | 100% | 0.00% (5 of 5) | 503 | 0% | 2.26% (2 of 5) | 0 of 5 | 117.0% |
| 14 | optimum | 0.56% (1.06) | 74% | 0.00% (5 of 5) | 517 | 0% | 2.22% (0 of 5) | 1 of 5 | 100.6% |
| 15 | optimum | 0.67% (1.34) | 64% | 0.00% (5 of 5) | 540 | 0% | 5.43% (0 of 5) | 0 of 5 | 162.8% |
| 16 | optimum | 0.91% (1.99) | 68% | 0.00% (5 of 5) | 588 | 0% | 4.07% (0 of 5) | 1 of 5 | 166.2% |
| 17 | optimum | 0.59% (1.42) | 76% | 0.00% (5 of 5) | 610 | 0% | 4.69% (0 of 5) | 0 of 5 | 134.0% |
| 18 | optimum | 0.93% (1.22) | 36% | 0.09% (4 of 5) | 645 | 0% | 2.91% (0 of 5) | 1 of 5 | 134.3% |
| 19 | optimum | 0.85% (1.48) | 64% | 0.00% (5 of 5) | 656 | 0% | 4.62% (0 of 5) | 0 of 5 | 151.3% |
| 20 | optimum | 1.36% (1.73) | 40% | 0.00% (5 of 5) | 641 | 0% | 3.79% (0 of 5) | 1 of 5 | 145.7% |
| 21 | optimum | 1.06% (1.35) | 36% | 0.00% (5 of 5) | 732 | 0% | 3.55% (0 of 5) | 1 of 5 | 149.7% |
| 22 | optimum | 1.33% (1.82) | 38% | 0.00% (5 of 5) | 816 | 0% | 6.26% (0 of 5) | 0 of 5 | 177.9% |
| 23 | optimum | 1.41% (1.58) | 34% | 0.00% (5 of 5) | 760 | 0% | 4.61% (0 of 5) | 1 of 5 | 158.3% |
| 24 | best known | 1.61% (1.95) | 44% | 0.00% (5 of 5) | 874 | 0% | 6.61% (0 of 5) | 0 of 5 | 148.7% |
| 25 | best known | 1.76% (1.70) | 30% | 0.00% (5 of 5) | 832 | 0% | 5.79% (0 of 5) | 0 of 5 | 170.3% |
| 30 | best known | 2.61% (2.18) | 10% | 0.00% (5 of 5) | 1,007 | 0% | 6.07% (0 of 5) | 0 of 5 | 201.5% |
| 40 | best known | 5.08% (4.46) | 10% | 0.00% (5 of 5) | 1,479 | 0% | 6.80% (0 of 5) | 2 of 5 | 305.5% |
| 50 | best known | 5.81% (3.70) | 6% | 0.64% (2 of 5) | 2,198 | 10% | 8.37% (0 of 5) | 1 of 5 | 267.0% |
| 60 | best known | 5.48% (4.24) | 10% | 0.00% (5 of 5) | 2,508 | 26% | 7.27% (0 of 5) | 1 of 5 | 292.0% |
| 80 | best known | 8.36% (5.52) | 8% | 0.23% (4 of 5) | 2,953 | 84% | 6.98% (1 of 5) | 4 of 5 | 360.3% |
| 100 | best known | 13.50% (5.88) | 2% | 3.65% (1 of 5) | 2,990 | 98% | 0.58% (4 of 5) | 5 of 5 | 380.7% |

</details>

Reading the table above 23 songs:

- The best known cost is usually the GA's own best run (found by main-experiment GA runs on 5 of the 5 playlists at n = 30, main-experiment GA runs on 5 at n = 60), so "GA best of 10" is 0% there by construction. It is not a proven optimum.
- At n = 50 the best known costs come from the RQ3 sweeps' extra GA runs (found by RQ3 GA runs on 5, main-experiment GA runs on 2; a tie counts for both), a stronger reference than at the neighboring lengths.
- At n = 100 greedy found the best known cost on most playlists (found by greedy on 4, main-experiment GA runs on 1).
- Greedy beats the GA's mean on 19 of 140 playlists overall, and its mean gap is below the GA's at n = 80 and 100.
- A random shuffle costs 24.2% to 177.9% more than the optimum for n ≤ 23 (median over lengths 108.8%), and 380.7% more than the best known at 100 songs: ordering matters.

One GA run at three lengths (replicate 0 on the first playlist):

| n | Reference | Gap at generation 0 | Final gap | Best found in generation | Generations run | Stopped by | Mean gap of all 10 runs |
|---|---|---|---|---|---|---|---|
| 20 | optimum | 84.90% | 0.00% | 588 | 988 | patience | 0.52% |
| 50 | best known | 232.62% | 13.61% | 1,234 | 1,634 | patience | 3.82% |
| 100 | best known | 322.23% | 11.00% | 2,964 | 3,000 | max generations | 13.37% |

![GA gap from the optimum](graphs/ga_gap_vs_n.png)

![GA success rate](graphs/ga_success_vs_n.png)

![Quality of GA, greedy and shuffle at every length](graphs/quality_all_n.png)

![GA convergence](graphs/ga_convergence.png)

## RQ3: population size and mutation rate

**Answer.** Population 100 (the proposal's) had the lowest mean gap at both 20 and 50 songs (1.36% and 5.81%). Larger populations cost more time and, under the fixed 3,000-generation budget, lose quality at 50 songs (13.68% at 200, 15.04% at 400, with 38% and 48% of runs stopped by the cap). At 50 songs population 25 came within 0.5 points (5.86%) in 0.134 s instead of 0.482 s. A mutation rate of 0 collapses (17.44% at 20 songs, 73.36% at 50); rates 0.1 to 0.5 are tied at 50 songs (5.71% to 5.90%, 95% intervals about ±1 point), 0.5 is best at 20 songs (1.36%), and 0.75 and 1.0 are slower and worse at 50 songs.

Each setting: 5 playlists × 10 seeds = 50 runs. The other parameters stay at the main settings (mutation 0.5 when population varies, population 100 when mutation varies; patience 400, at most 3,000 generations). Bold = lowest mean gap. n = 20 is measured against the optimum, n = 50 against the best known cost.

The center setting (population 100, mutation 0.5) reruns the main experiment's seeds, so its gaps equal the RQ2 table's (1.36% at n = 20, 5.81% at n = 50). Its times come from a separate session and differ slightly (0.083 s vs 0.088 s at n = 20; 0.482 s vs 0.510 s at n = 50).

**Population size, n = 20**

| Population | Mean gap ± 95% CI | Runs reaching the reference | Median time | Mean generations | Runs at the cap |
|---|---|---|---|---|---|
| 10 | 3.23% ± 0.74 | 8% | 0.042 s | 683 | 0% |
| 25 | 2.28% ± 0.56 | 14% | 0.041 s | 579 | 0% |
| 50 | 1.86% ± 0.49 | 28% | 0.052 s | 605 | 0% |
| **100** | 1.36% ± 0.48 | 40% | 0.083 s | 641 | 0% |
| 200 | 1.62% ± 0.47 | 26% | 0.184 s | 824 | 0% |
| 400 | 2.36% ± 0.60 | 16% | 0.369 s | 842 | 0% |

**Population size, n = 50**

| Population | Mean gap ± 95% CI | Runs reaching the reference | Median time | Mean generations | Runs at the cap |
|---|---|---|---|---|---|
| 10 | 7.76% ± 1.13 | 0% | 0.141 s | 2,054 | 6% |
| 25 | 5.86% ± 0.96 | 2% | 0.134 s | 1,424 | 0% |
| 50 | 6.59% ± 0.91 | 2% | 0.165 s | 1,180 | 0% |
| **100** | 5.81% ± 1.02 | 6% | 0.482 s | 2,198 | 10% |
| 200 | 13.68% ± 1.58 | 0% | 1.265 s | 2,617 | 38% |
| 400 | 15.04% ± 1.50 | 0% | 2.862 s | 2,641 | 48% |

**Mutation rate, n = 20**

| Mutation rate | Mean gap ± 95% CI | Runs reaching the reference | Median time | Mean generations | Runs at the cap |
|---|---|---|---|---|---|
| 0 | 17.44% ± 1.92 | 0% | 0.052 s | 428 | 0% |
| 0.05 | 2.54% ± 0.67 | 18% | 0.066 s | 545 | 0% |
| 0.1 | 2.14% ± 0.54 | 20% | 0.062 s | 505 | 0% |
| 0.2 | 2.46% ± 0.73 | 12% | 0.061 s | 498 | 0% |
| 0.3 | 2.27% ± 0.60 | 20% | 0.065 s | 529 | 0% |
| **0.5** | 1.36% ± 0.48 | 40% | 0.083 s | 641 | 0% |
| 0.75 | 1.93% ± 0.47 | 22% | 0.114 s | 838 | 0% |
| 1 | 1.80% ± 0.45 | 18% | 0.149 s | 1,049 | 0% |

**Mutation rate, n = 50**

| Mutation rate | Mean gap ± 95% CI | Runs reaching the reference | Median time | Mean generations | Runs at the cap |
|---|---|---|---|---|---|
| 0 | 73.36% ± 4.39 | 0% | 0.094 s | 459 | 0% |
| 0.05 | 7.99% ± 1.00 | 0% | 0.306 s | 1,541 | 2% |
| 0.1 | 5.84% ± 0.99 | 0% | 0.269 s | 1,264 | 0% |
| **0.2** | 5.71% ± 0.90 | 0% | 0.207 s | 996 | 0% |
| 0.3 | 5.90% ± 0.97 | 4% | 0.212 s | 983 | 0% |
| 0.5 | 5.81% ± 1.02 | 6% | 0.482 s | 2,198 | 10% |
| 0.75 | 11.43% ± 1.56 | 0% | 0.700 s | 2,617 | 46% |
| 1 | 16.07% ± 1.63 | 0% | 0.735 s | 2,807 | 66% |

**Pilot study** (separate instances, n = 15 and 30). It chose mutation rate 0.5 and patience 400 by its pre-registered rule: mean gap 2.81% at n = 30 and 0.60% at n = 15 (73.3% of n = 15 runs optimal). With mutation 0.5, longer patience kept helping at n = 30 (4.98% at patience 100, 3.66% at patience 200, 2.81% at patience 400), and 400 was the largest value in the grid, so a longer patience might do better still.

![Population size](graphs/ga_population.png)

![Mutation rate](graphs/ga_mutation.png)

![Pilot study](graphs/ga_pilot.png)

## Data behind this page

- [`raw_data/ga_convergence.json`](raw_data/ga_convergence.json)
- [`raw_data/ga_optima.json`](raw_data/ga_optima.json)
- [`raw_data/ga_parameters.csv`](raw_data/ga_parameters.csv)
- [`raw_data/ga_pilot.csv`](raw_data/ga_pilot.csv)
- [`raw_data/scaling_memory.csv`](raw_data/scaling_memory.csv)
- [`raw_data/scaling_runs.csv`](raw_data/scaling_runs.csv)
- [`raw_data/tsplib_check.csv`](raw_data/tsplib_check.csv)
- [`summary.json`](summary.json): every number on this page, written by `make plots`
- [`environment.json`](environment.json): machine, software and settings of each experiment session

AI Statement: Generative AI (Claude Opus 5.5) was used while making this document
