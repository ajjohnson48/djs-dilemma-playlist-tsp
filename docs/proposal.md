# The DJ’s Dilemma: Ordering Playlists for Smooth Transitions

CSC2400 Term Project — Part I: Research Proposal · Anthony Johnson, Christian Bolton, Trevor Snyder · Oct 14, 2026

> Converted to Markdown from the approved proposal PDF. The wording is unchanged.

We will compare brute force, a genetic algorithm and Held-Karp dynamic programming on one problem: ordering a set of songs so every song-to-song transition is as smooth as possible. It is the Traveling Salesperson Problem in disguise [1], and we will test all three algorithms on real Spotify playlists.

## 1. Problem

Given a set of songs, find the playing order that makes the transitions between consecutive songs as smooth as possible, as a DJ does when planning a set. With songs as cities and transition roughness as distance, this is the Traveling Salesperson Problem (TSP) [1]. A playlist never returns to its first song, so it is the *shortest Hamiltonian path* version: the cheapest route that visits every song exactly once.

**Input.** n songs with three Spotify audio features: tempo in beats per minute (BPM), key and mode (major or minor), and energy (0 to 1). From these we score every pair of songs from 0 (seamless) to 100 (jarring):

- **Tempo (40%):** the relative BPM gap. Half or double tempo counts as a match; a gap of 16% or more gets the full penalty.
- **Key (35%):** steps apart on the Camelot wheel used for harmonic mixing [3]. The same key, a neighboring key, or the relative major/minor (keys with the same notes, like C major and A minor) cost nothing; each further step adds a sixth of the penalty.
- **Energy (25%):** the difference in energy scores.

**Solution.** Any order that plays every song once is valid. Its cost is the sum of its n − 1 transition costs, which we **minimize**. The problem arises in DJ set planning and streaming apps’ auto-mix features [2], and the same math schedules machine jobs with changeover costs.

**Small example.** Four real songs from the playlist *Big Room House | Festival Bangers* [7]:

| Song | Tempo (BPM) | Key (Camelot) | Energy |
|---|---|---|---|
| A. Caribbean Rave (Instrumental Mix), W&W | 128.0 | E minor (9A) | 0.95 |
| B. Tremor, Dimitri Vegas & Like Mike | 128.0 | F# minor (11A) | 0.94 |
| C. Spack Jarrow, W&W | 191.9 | G major (9B) | 0.98 |
| D. Louder, Dimitri Vegas & Like Mike | 128.0 | C# major (3B) | 0.99 |

The transition costs are A–B 6, A–C 41, A–D 36, B–C 53, B–D 25 and C–D 70, the same in either direction. Of the 4!/2 = 12 distinct orders, the best, C → A → B → D, costs 41 + 6 + 25 = **72**; the worst, A → D → C → B, costs 36 + 70 + 53 = **159**.

## 2. Why This Problem?

It joins something we all use, music playlists, with the algorithms in this course. Everyone has heard a playlist lurch from a ballad into a 190 BPM track; DJs avoid that by ear, and streaming apps try to avoid it automatically [2].

Efficiency matters because the number of orders explodes: a 20-song set has about 1.2 × 10¹⁸. A feature that re-orders a playlist as a listener adds songs must answer within about a second, and an hour-long set of 15–20 songs sits right where exact methods start to struggle.

## 3. Brute-Force Approach

Brute force builds every possible order, totals each one’s transition costs with n − 1 additions, and keeps the cheapest, so its answer is guaranteed optimal. A playlist and its reverse cost the same, so it must check n!/2 orders: 60 for 5 songs, 1.8 million for 10, 6.5 × 10¹¹ for 15 and 1.2 × 10¹⁸ for 20. That is **O(n · n!)** time and O(n) memory.

Each added song multiplies the work by about n. Even at a billion orders per second, 20 songs would take about 39 years. We expect a Python version to become impractical at about 11 songs.

## 4. Genetic Algorithm

Optional at this stage. We plan a GA whose individuals are song orderings, using tournament selection, order crossover and inversion mutation [5].

## 5. Proposed Third Algorithm: Held-Karp Dynamic Programming

**How it works.** Held-Karp [4] builds the cheapest *partial* playlists and reuses them. We add a “silence” node 0 that costs nothing to leave or enter, so a round trip through silence is exactly a playlist. Let C(S, j) be the cost of the cheapest path that starts at silence, plays exactly the songs in set S, and ends on song j:

- **Start:** C({j}, j) = cost(0, j) = 0 for every song j
- **Step:** C(S, j) = min over k ∈ S ∖ {j} of [ C(S ∖ {j}, k) + cost(k, j) ]

The answer is the minimum over j of C(all songs, j); tracing back the k behind each minimum recovers the order.

**Why it fits.** It always returns the optimal order, giving us ground truth for grading the genetic algorithm at sizes brute force cannot reach.

**How it differs from brute force.** Both are exact, but brute force enumerates whole answers while Held-Karp combines optimal sub-answers, trading memory for time. It runs in O(n² · 2ⁿ) time, about 4 × 10⁸ steps at 20 songs against 1.2 × 10¹⁸ orders, but stores O(n · 2ⁿ) table entries, which double with every song. Its time and memory both double with each added song, so we expect it to become impractical in the low 20s, whichever limit it reaches first.

## 6. Research Questions

1. **Main question:** As a playlist grows from 4 to 100 songs, how do the run time and solution quality of brute force, Held-Karp and a genetic algorithm change, and at what length does each exact method stop being practical (over a minute, or more memory than an 8 GB laptop has)?
2. How close to the optimal cost does the genetic algorithm get, and how often does a single run reach it as playlists get longer?
3. How do the genetic algorithm’s population size and mutation rate trade solution quality against run time?

## 7. Experimental Plan

**Data.** The Spotify Songs dataset [7]: 32,833 rows from 471 real playlists in six genres, with tempo, key, mode and energy per track. Spotify closed these features to new apps in November 2024 [8], so a published snapshot is the practical source. We drop tracks with a zero tempo.

**Instances.** For each length (4 to 21 songs, then 25, 30, 40, 50, 60, 80 and 100), five sets of songs, each drawn from a randomly chosen playlist with fixed seeds so every algorithm sees the same songs.

**Runs.** Each exact method runs at increasing lengths while it stays practical; beyond that we project from its measured time per operation. The GA’s main runs use a population of 100, tournament selection among 3, a crossover rate of 0.9, and the best 2 playlists carried over each generation. Every run gets the same budget, at most 3,000 generations, and stops early once it stops improving; a small pilot study will tune the mutation rate and how long to wait before stopping. Because the GA is random, it gets 10 seeded runs per instance.

**Measurements.** Run time (the median over each length’s five instances, and for the GA over all 50 of its runs), operation counts (orders checked for brute force, table updates for Held-Karp, fitness evaluations for the GA), peak memory and total cost. For the GA we also record its percent gap from the Held-Karp optimum, its success rate and the generations it used, with the mean and standard deviation over runs. Above about 20 songs, where no optimum is known, we compare with the best cost any method found, a random shuffle, and a greedy rule that always plays the most compatible song next.

**GA settings (RQ3).** On the 20- and 50-song instances we vary population size (10 to 400) and, separately, mutation rate (0 to 1, the chance that a child gets one inversion), with 10 seeded runs per setting per instance.

## 8. Expected Challenges

1. **Designing a fair transition cost.** The weights are a judgment call, and a poor cost makes the “optimal” playlist meaningless. We base each part on DJ practice [3] and will listen to a few optimized playlists as a sanity check.
2. **Comparing random and deterministic algorithms fairly.** The GA gives a different answer each run and can run as long as we allow, so we use many seeds, identical instances and a fixed budget, and report time next to quality.
3. **Verifying correctness.** A bug could make an algorithm look better than it is. We will check that brute force and Held-Karp agree on many small inputs, that Held-Karp matches published optimal answers on TSPLIB benchmark problems [6], and that every output plays each song exactly once.

## 9. Sources

Sources 1–3 cover the problem, 4–6 the algorithms, and 7–8 the data.

1. Pohle, T., Pampalk, E., & Widmer, G. (2005). Generating similarity-based playlists using traveling salesman algorithms. *Proceedings of the 8th International Conference on Digital Audio Effects (DAFx-05)*, Madrid, Spain, 220–225. [PDF](https://dafx.de/paper-archive/2005/P_220.pdf)
2. Bittner, R. M., Gu, M., Hernandez, G., Humphrey, E. J., Jehan, T., McCurry, P. H., & Montecchio, N. (2017). Automatic playlist sequencing and transitions. *Proceedings of the 18th International Society for Music Information Retrieval Conference (ISMIR)*, Suzhou, China, 442–448. [PDF](https://archives.ismir.net/ismir2017/paper/000086.pdf)
3. Mixed In Key. (n.d.). *How to use the Camelot wheel for harmonic mixing.* Retrieved October 14, 2026, from [mixedinkey.com](https://mixedinkey.com/workflows/how-to-use-the-camelot-wheel/)
4. Held, M., & Karp, R. M. (1962). A dynamic programming approach to sequencing problems. *Journal of the Society for Industrial and Applied Mathematics*, 10(1), 196–210. [doi:10.1137/0110015](https://doi.org/10.1137/0110015)
5. Larrañaga, P., Kuijpers, C. M. H., Murga, R. H., Inza, I., & Dizdarevic, S. (1999). Genetic algorithms for the travelling salesman problem: A review of representations and operators. *Artificial Intelligence Review*, 13(2), 129–170. [doi:10.1023/A:1006529012972](https://doi.org/10.1023/A:1006529012972)
6. Reinelt, G. (1991). TSPLIB—A traveling salesman problem library. *ORSA Journal on Computing*, 3(4), 376–384. [doi:10.1287/ijoc.3.4.376](https://doi.org/10.1287/ijoc.3.4.376)
7. R for Data Science Online Learning Community. (2020). *Tidy Tuesday: Spotify Songs* (2020-01-21). [GitHub](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-01-21)
8. Spotify for Developers. (2024, November 27). *Introducing some changes to our Web API.* [developer.spotify.com](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api)

## 10. Group Expectations (Group Contract)

**1. Division of work.** One owner per algorithm, with shared work split evenly. We analyze results together, and each of us writes up our own algorithm.

| Member | Owns | Also responsible for |
|---|---|---|
| Anthony Johnson | Brute force | Data loading, the transition cost, greedy and shuffle baselines, correctness tests |
| Christian Bolton | Held-Karp | Memory measurements, TSPLIB checks, the main scaling experiment |
| Trevor Snyder | Genetic algorithm | GA pilot study and the population/mutation experiments (RQ3) |

**2. Meetings and milestones.** 45 minutes every other week, after class or on a call, plus a working session the week before each deadline. All three algorithms pass their tests by our third meeting; experiments finish two weeks before the final deadline; a full draft is ready one week before.

**3. Communication.** A group chat for questions, a shared GitHub repository for code, and a shared document for writing. We reply within 24 hours on weekdays and warn early, not on the due date, if we fall behind.

**4. Resolving conflicts.** Raise problems directly and politely in the chat or at the next meeting. Technical disagreements are settled by testing both options on a small example; other decisions by majority vote. If someone misses two milestones or is silent for more than four days, the others send a written check-in; if nothing changes within a week, we contact the instructor together.

AI Statement: Generative AI (Claude Opus 5.5) was used while making this document
