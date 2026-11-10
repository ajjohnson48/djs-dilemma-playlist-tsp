"""The shared test instances: exactly which songs every algorithm is given.

An instance is n songs drawn from one real Spotify playlist. All algorithms solve the
same instance files, so their costs and run times can be compared directly.

Sets
----
main     lengths 4-25, 30, 40, 50, 60, 80 and 100; 5 instances per length (140
         files) in tests/test_inputs/instances/n{NNN}_{k}.json, e.g. n015_3.json
pilot    lengths 15 and 30; 3 instances each, in tests/test_inputs/pilot/, used only to
         tune the genetic algorithm. They never use a playlist that appears anywhere in
         the main set, so the GA is tuned on different songs than it is evaluated on
example  the proposal's 4-song example, tests/test_inputs/example4.json

How an instance is drawn (reproducibly)
---------------------------------------
For length n and instance number k (1, 2, ...):
  1. seed = seed_base * 10_000 + n * 10 + k     (seed_base 2400 for main, 2401 for
     pilot; so main n015_3 uses seed 24_000_153)
  2. rng = random.Random(seed)
  3. eligible = the playlists with at least n songs after cleaning (see dataset.py),
     sorted by playlist_id, minus the playlists already used at this length. So the
     instances of one length always come from different playlists. The pilot set also
     skips every playlist used anywhere in the main set.
  4. playlist = rng.choice(eligible); songs = rng.sample(playlist.songs, n).
     The sampled order is the instance's song order (song index 0 .. n-1).

Nothing else is random, so `python3 experiments/make_instances.py` rewrites
byte-identical files from the same CSV (its SHA-256 is stored in every file). Python's
`random` module returns the same numbers for the same integer seed on every platform;
tests/test_instances.py regenerates all instances and compares them with the files.

Instance file schema (JSON)
---------------------------
{
  "name": "n015_3", "set": "main", "n": 15, "seed": 24000153,
  "playlist_id": "...", "playlist_name": "...", "playlist_genre": "edm",
  "playlist_songs": 87,              # songs in the source playlist after cleaning
  "dataset_sha256": "9902920c...",
  "songs": [ {"track_id": "...", "track_name": "...", "track_artist": "...",
              "tempo": 127.99, "key": 4, "mode": 0, "camelot": "9A",
              "energy": 0.95}, ... ]  # n entries; list position = song index
}
"""

import json
import random
from pathlib import Path

import numpy as np

from src.common.camelot import to_camelot
from src.common.cost import cost_matrix
from src.common.dataset import REPO_ROOT, Playlist, Song

# --- what to generate ----------------------------------------------------------------
# The proposal planned 4-21 and then 25; 22-24 were added so Held-Karp is measured as close
# to its limits as this machine allows instead of being projected from 21.
INSTANCE_LENGTHS = tuple(range(4, 26)) + (30, 40, 50, 60, 80, 100)
INSTANCES_PER_LENGTH = 5
MAIN_SEED_BASE = 2400  # the course number

PILOT_LENGTHS = (15, 30)
PILOT_INSTANCES_PER_LENGTH = 3
PILOT_SEED_BASE = 2401

INSTANCES_DIR = REPO_ROOT / "tests" / "test_inputs" / "instances"
PILOT_DIR = REPO_ROOT / "tests" / "test_inputs" / "pilot"
EXAMPLE_PATH = REPO_ROOT / "tests" / "test_inputs" / "example4.json"

# The proposal's 4-song example (songs A-D) from "Big Room House | Festival Bangers".
EXAMPLE_PLAYLIST_ID = "5Bx5niVgi3qGQQw06C0RKq"
EXAMPLE_TRACK_IDS = (
    "506dJMMkoPkz92gynWj0pJ",  # A  Caribbean Rave - Instrumental Mix, W&W
    "6AE0G24YXnDyEgE4L0efpB",  # B  Tremor - Sensation 2014 Anthem, Dimitri Vegas & Like Mike
    "2NfGnOgsGCDj6nPWblgKEc",  # C  Spack Jarrow - Original Mix, W&W
    "0zaaWhjBOtcxaTFvhL6znM",  # D  Louder - Radio Edit, Dimitri Vegas & Like Mike
)

SONG_FIELDS = ("track_id", "track_name", "track_artist", "tempo", "key", "mode", "energy")


# --- names and seeds -----------------------------------------------------------------
def instance_name(n: int, k: int) -> str:
    """File stem of instance k of length n: instance_name(15, 3) == "n015_3"."""
    return f"n{n:03d}_{k}"


def instance_seed(seed_base: int, n: int, k: int) -> int:
    """The random seed of instance k (1-9) of length n (at most 999)."""
    return seed_base * 10_000 + n * 10 + k


# --- drawing songs -------------------------------------------------------------------
def eligible_playlists(playlists: dict[str, Playlist], n: int, exclude=()) -> list[Playlist]:
    """Playlists with at least n songs, not in `exclude`, sorted by playlist_id.

    Sorting makes the list (and so rng.choice) independent of dictionary order.
    """
    return sorted(
        (p for p in playlists.values() if len(p.songs) >= n and p.playlist_id not in exclude),
        key=lambda p: p.playlist_id,
    )


def draw_instance(playlists: dict[str, Playlist], n: int, seed: int, exclude=()):
    """Draw n songs from one random eligible playlist. Returns (playlist, songs)."""
    rng = random.Random(seed)
    candidates = eligible_playlists(playlists, n, exclude)
    if not candidates:
        raise ValueError(f"no playlist with at least {n} songs is left to draw from")
    playlist = rng.choice(candidates)
    songs = rng.sample(playlist.songs, n)
    return playlist, songs


def song_to_dict(song: Song) -> dict:
    """The JSON form of one song (playlist fields live once at the instance level)."""
    return {
        "track_id": song.track_id,
        "track_name": song.track_name,
        "track_artist": song.track_artist,
        "tempo": song.tempo,
        "key": song.key,
        "mode": song.mode,
        "camelot": song.camelot,
        "energy": song.energy,
    }


def make_instance(name, set_name, seed, playlist: Playlist, songs, dataset_sha256) -> dict:
    """Build the JSON-ready dict for one instance (see the schema in the module docstring)."""
    return {
        "name": name,
        "set": set_name,
        "n": len(songs),
        "seed": seed,
        "playlist_id": playlist.playlist_id,
        "playlist_name": playlist.playlist_name,
        "playlist_genre": playlist.playlist_genre,
        "playlist_songs": len(playlist.songs),
        "dataset_sha256": dataset_sha256,
        "songs": [song_to_dict(song) for song in songs],
    }


def generate_set(
    playlists, set_name, lengths, per_length, seed_base, dataset_sha256, avoid=None
) -> list[dict]:
    """Generate per_length instances for each length in `lengths`.

    `avoid` maps a length to playlist ids that must not be used at that length (the
    pilot set passes every main-set playlist). Within a length every instance comes
    from a different playlist.
    """
    avoid = avoid or {}
    instances = []
    for n in lengths:
        used = set(avoid.get(n, ()))
        for k in range(1, per_length + 1):
            seed = instance_seed(seed_base, n, k)
            playlist, songs = draw_instance(playlists, n, seed, exclude=used)
            used.add(playlist.playlist_id)
            instances.append(
                make_instance(instance_name(n, k), set_name, seed, playlist, songs, dataset_sha256)
            )
    return instances


def generate_main_instances(playlists, dataset_sha256) -> list[dict]:
    """The 140 main instances (lengths 4-25, 30, 40, 50, 60, 80, 100; 5 each)."""
    return generate_set(
        playlists, "main", INSTANCE_LENGTHS, INSTANCES_PER_LENGTH, MAIN_SEED_BASE, dataset_sha256
    )


def generate_pilot_instances(playlists, main_instances, dataset_sha256) -> list[dict]:
    """The 6 pilot instances, drawn only from playlists the main set never uses."""
    main_playlist_ids = {instance["playlist_id"] for instance in main_instances}
    return generate_set(
        playlists,
        "pilot",
        PILOT_LENGTHS,
        PILOT_INSTANCES_PER_LENGTH,
        PILOT_SEED_BASE,
        dataset_sha256,
        avoid={n: main_playlist_ids for n in PILOT_LENGTHS},
    )


def make_example_instance(playlists, dataset_sha256) -> dict:
    """The proposal's 4-song example as an instance: songs A, B, C, D = indices 0-3."""
    playlist = playlists[EXAMPLE_PLAYLIST_ID]
    by_id = {song.track_id: song for song in playlist.songs}
    songs = [by_id[track_id] for track_id in EXAMPLE_TRACK_IDS]
    return make_instance("example4", "example", None, playlist, songs, dataset_sha256)


# --- reading and writing files -------------------------------------------------------
def save_instance(instance: dict, path: Path) -> None:
    """Write one instance as pretty-printed UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(instance, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


def read_instance(path: Path) -> dict:
    """Read an instance file as a plain dict (no cost matrix)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_instance(path: Path) -> tuple[list[Song], np.ndarray, dict]:
    """Load an instance file and build its cost matrix.

    Returns (songs, cost, meta):
      songs  list of Song, in file order (index i = row/column i of `cost`)
      cost   n x n float64 transition-cost matrix (see src/common/cost.py)
      meta   everything in the file except "songs" (name, set, n, seed, playlist ...)
    """
    data = read_instance(path)
    meta = {key: value for key, value in data.items() if key != "songs"}
    songs = []
    for position, entry in enumerate(data["songs"]):
        song = Song(
            **{column: entry[column] for column in SONG_FIELDS},
            playlist_id=meta["playlist_id"],
            playlist_name=meta["playlist_name"],
            playlist_genre=meta["playlist_genre"],
        )
        # The stored Camelot code is for people reading the file; make sure it agrees
        # with key and mode, which are what the cost actually uses.
        if entry.get("camelot", song.camelot) != to_camelot(song.key, song.mode):
            raise ValueError(f"{path}: song {position} has camelot {entry['camelot']!r}, "
                             f"but key {song.key} / mode {song.mode} is {song.camelot}")
        songs.append(song)
    if meta.get("n", len(songs)) != len(songs):
        raise ValueError(f"{path}: n = {meta['n']} but the file lists {len(songs)} songs")
    return songs, cost_matrix(songs), meta

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
