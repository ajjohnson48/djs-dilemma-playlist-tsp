# References

Sources [1]–[8] are the proposal's, with the same numbers (the proposal cites them by number): [1]–[3] cover the problem, [4]–[6] the algorithms, and [7]–[8] the data. Sources [9]–[12] were added during the project. Each entry says how this project uses it.

1. Pohle, T., Pampalk, E., & Widmer, G. (2005). Generating similarity-based playlists using traveling salesman algorithms. In *Proceedings of the 8th International Conference on Digital Audio Effects (DAFx-05)* (pp. 220–225). Madrid, Spain. <https://dafx.de/paper-archive/2005/P_220.pdf>
   *Use:* the framing of the whole project: songs as cities and song-to-song dissimilarity as distance, so ordering a playlist is a traveling salesperson problem. They used heuristics only and never computed a true optimum. (Their "greedy" heuristic adds the cheapest remaining edge; it is not the same rule as our greedy baseline.)

2. Bittner, R. M., Gu, M., Hernandez, G., Humphrey, E. J., Jehan, T., McCurry, P. H., & Montecchio, N. (2017). Automatic playlist sequencing and transitions. In *Proceedings of the 18th International Society for Music Information Retrieval Conference (ISMIR 2017)* (pp. 442–448). Suzhou, China. <https://doi.org/10.5281/zenodo.1417028> (open-access PDF: <https://archives.ismir.net/ismir2017/paper/000086.pdf>)
   *Use:* motivation and real-world relevance. Spotify researchers frame playlist sequencing as a shortest Hamiltonian path, as we do, and use greedy approximations; their "nearest unvisited song" sequencer (HAM-1) is essentially our greedy baseline (`src/baselines/greedy.py`). Their key layout (circle-of-fifths neighbors and relative major/minor are close) and optional half/double-tempo matching independently support two of our cost rules.

3. Mixed In Key. (n.d.). *How to use the Camelot Wheel for harmonic mixing.* Retrieved October 14, 2026, from <https://mixedinkey.com/workflows/how-to-use-the-camelot-wheel/>
   *Use:* the key part of the transition cost: the Camelot code of each key (chart: <https://mixedinkey.com/camelot-wheel/>) and the rule that the same key, a neighbor, or the relative major/minor mix smoothly (`src/common/camelot.py`, `src/common/cost.py`). The page gives no numbers, so the sliding penalty ("each further step adds a sixth") and the 40/35/25 weights are our own design choices.

4. Held, M., & Karp, R. M. (1962). A dynamic programming approach to sequencing problems. *Journal of the Society for Industrial and Applied Mathematics, 10*(1), 196–210. <https://doi.org/10.1137/0110015>
   *Use:* the dynamic programming recurrence of our third algorithm, exact in O(n² · 2ⁿ) time and O(n · 2ⁿ) memory (`src/held_karp/`). The zero-cost "silence" node that turns our open playlist into a round trip is our own modeling step. That this bound is still the best known for general TSP is supported by [10], not by [4] alone; Bellman [11] found the same method independently.

5. Larrañaga, P., Kuijpers, C. M. H., Murga, R. H., Inza, I., & Dizdarevic, S. (1999). Genetic algorithms for the travelling salesman problem: A review of representations and operators. *Artificial Intelligence Review, 13*(2), 129–170. <https://doi.org/10.1023/A:1006529012972>
   *Use:* the genetic algorithm's design (`src/genetic/`): the path (permutation) representation, order crossover (OX1, §4.3.3, pp. 140–141) and the mutation, which is what they call **simple inversion** (SIM, after Holland 1975; p. 150): reverse the songs between two random cut points, in place. (Their "inversion mutation", IVM, also moves the reversed segment to a random position; we do not.) It also backs the proposal's remark that the same math applies to scheduling (§3.1, p. 132). Tournament selection is cited to [12], not to this paper, and elitism is a standard GA device we do not attribute to either.

6. Reinelt, G. (1991). TSPLIB—A traveling salesman problem library. *ORSA Journal on Computing, 3*(4), 376–384. <https://doi.org/10.1287/ijoc.3.4.376>
   *Use:* the benchmark library whose instances (`tests/test_inputs/tsplib/`) check that Held-Karp is correct on problems we did not make ourselves. The optimal values we compare against come from the current library pages [9], since some were not yet known in 1991.

7. R for Data Science Online Learning Community. (2020). *Tidy Tuesday: Spotify songs (2020-01-21)* [Data set]. GitHub. <https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-01-21>
   *Use:* the dataset every instance is drawn from: tempo, key, mode and energy of 32,833 playlist tracks (`data/fetch_dataset.py`, `src/common/dataset.py`).

8. Spotify for Developers. (2024, November 27). *Introducing some changes to our Web API.* <https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api>
   *Use:* explains why we use a published snapshot: as of this announcement, new apps can no longer request audio features from Spotify's Web API.

9. Reinelt, G. (n.d.). *TSPLIB 95* [Documentation and library]. Universität Heidelberg. Retrieved November 3, 2026, from <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/> (optimal values: <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html>; FAQ: <https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSPFAQ.html>)
   *Use:* the published optimal tour lengths of our TSPLIB instances (gr17 = 2085, gr21 = 2707, gr24 = 1272, ulysses16 = 6859, ulysses22 = 7013; these are round trips, not open paths) and the exact distance rules (the `LOWER_DIAG_ROW` matrix format and the `GEO` great-circle distance, where the FAQ's truncation of degrees is the convention that reproduces the optimum).

10. Nederlof, J. (2020). Bipartite TSP in O(1.9999ⁿ) time, assuming quadratic time matrix multiplication. In *Proceedings of the 52nd Annual ACM SIGACT Symposium on Theory of Computing (STOC '20)* (pp. 40–53). <https://doi.org/10.1145/3357713.3384264>
    *Use:* supports the claim that Held-Karp's 2ⁿ-type bound is still the best known worst case for exact general TSP: beating it with a (2 − ε)ⁿ algorithm is an open problem (Open Question 1, p. 40), solved so far only for special cases.

11. Bellman, R. (1962). Dynamic programming treatment of the travelling salesman problem. *Journal of the ACM, 9*(1), 61–63. <https://doi.org/10.1145/321105.321111>
    *Use:* credits the independent discovery of the same dynamic program in the same year as [4].

12. Miller, B. L., & Goldberg, D. E. (1995). Genetic algorithms, tournament selection, and the effects of noise. *Complex Systems, 9*(3), 193–212.
    *Use:* the source for tournament selection (our GA holds tournaments of 3): a robust, common selection method whose selection pressure grows with the tournament size.

## Data and benchmark files

- **Spotify Songs CSV** (`data/raw/spotify_songs.csv`, downloaded by `make data`, not committed). The TidyTuesday 2020-01-21 file [7], SHA-256 `9902920cfe4940f0914ebb6716801a42f7f19ac88fbd6693eaae7e2822b16845`, from <https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv>. Its README says the data was collected from Spotify's Web API with the `spotifyr` R package (by Charlie Thompson, Josiah Parry, Donal Phipps and Tom Wolff), following Kaylin Pavlik's genre-classification blog post. The audio features (tempo, key, mode, energy) are Spotify's own estimates. Spotify closed these features to new apps in November 2024 [8], so this snapshot cannot be re-collected from the API by a new app. (TidyTuesday is now run by the Data Science Learning Community, <https://tidytues.day>.)
- **TSPLIB instances** (`tests/test_inputs/tsplib/`: `gr17`, `gr21`, `gr24`, `ulysses16`, `ulysses22`). From TSPLIB [6], Gerhard Reinelt, Universität Heidelberg; optimal values and distance conventions from the TSPLIB 95 website [9].

## Software

- [NumPy](https://numpy.org/): the cost matrix and array work in `src/`.
- [Matplotlib](https://matplotlib.org/): the graphs in `results/graphs/`.
- [psutil](https://github.com/giampaolo/psutil): peak memory measurements in the experiments.
- [pytest](https://pytest.org/): the test suite in `tests/`.

All other code uses only the Python standard library.

AI Statement: Generative AI (Claude Opus 5.5) was used while making this document
