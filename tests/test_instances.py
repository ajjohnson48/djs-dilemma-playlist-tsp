"""Data loading and the shared instance files: valid, as specified, and reproducible."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from src.common.camelot import to_camelot
from src.common.dataset import DEFAULT_CSV_PATH, file_sha256, load_playlists, load_songs
from src.common.instances import (
    EXAMPLE_PATH,
    INSTANCE_LENGTHS,
    INSTANCES_DIR,
    INSTANCES_PER_LENGTH,
    MAIN_SEED_BASE,
    PILOT_DIR,
    PILOT_INSTANCES_PER_LENGTH,
    PILOT_LENGTHS,
    PILOT_SEED_BASE,
    generate_main_instances,
    generate_pilot_instances,
    instance_name,
    instance_seed,
    load_instance,
    make_example_instance,
    read_instance,
)

MAIN_FILES = sorted(INSTANCES_DIR.glob("*.json"))
PILOT_FILES = sorted(PILOT_DIR.glob("*.json"))

needs_dataset = pytest.mark.skipif(
    not DEFAULT_CSV_PATH.exists(), reason="dataset missing: run `make data` first"
)


# --- the committed files (no dataset needed) -----------------------------------------
def test_every_length_has_its_instances():
    expected = {
        instance_name(n, k) for n in INSTANCE_LENGTHS for k in range(1, INSTANCES_PER_LENGTH + 1)
    }
    assert {path.stem for path in MAIN_FILES} == expected
    assert len(MAIN_FILES) == 28 * 5  # 28 lengths: 4-25, 30, 40, 50, 60, 80, 100
    expected_pilot = {
        instance_name(n, k) for n in PILOT_LENGTHS for k in range(1, PILOT_INSTANCES_PER_LENGTH + 1)
    }
    assert {path.stem for path in PILOT_FILES} == expected_pilot


@pytest.mark.parametrize("path", MAIN_FILES + PILOT_FILES + [EXAMPLE_PATH], ids=lambda p: p.stem)
def test_instance_file_loads_and_is_consistent(path):
    songs, cost, meta = load_instance(path)
    n = meta["n"]
    assert len(songs) == n and cost.shape == (n, n)
    assert meta["name"] == path.stem
    assert len({song.track_id for song in songs}) == n  # no song twice
    titles = [(s.track_name.lower(), s.track_artist.lower()) for s in songs if s.track_name != "NA"]
    assert len(titles) == len(set(titles))
    assert meta["playlist_songs"] >= n
    assert all(song.tempo > 0 for song in songs)
    assert all(song.camelot == to_camelot(song.key, song.mode) for song in songs)
    assert np.array_equal(cost, cost.T) and np.all(np.diag(cost) == 0)


@pytest.mark.parametrize(
    "files, seed_base", [(MAIN_FILES, MAIN_SEED_BASE), (PILOT_FILES, PILOT_SEED_BASE)]
)
def test_seeds_follow_the_documented_formula(files, seed_base):
    for path in files:
        meta = read_instance(path)
        k = int(path.stem.split("_")[1])
        assert meta["seed"] == instance_seed(seed_base, meta["n"], k)


def test_instances_of_one_length_come_from_different_playlists():
    playlists_by_length = defaultdict(list)
    for path in MAIN_FILES:
        meta = read_instance(path)
        playlists_by_length[meta["n"]].append(meta["playlist_id"])
    for n, playlist_ids in playlists_by_length.items():
        assert len(set(playlist_ids)) == len(playlist_ids), f"length {n} repeats a playlist"


def test_pilot_playlists_never_appear_in_the_main_set():
    main_ids = {read_instance(path)["playlist_id"] for path in MAIN_FILES}
    pilot_ids = [read_instance(path)["playlist_id"] for path in PILOT_FILES]
    assert not main_ids & set(pilot_ids)
    assert len(set(pilot_ids)) == len(pilot_ids)


def test_example_instance_gives_the_proposals_matrix():
    expected_path = Path(__file__).resolve().parent / "expected_outputs" / "example4.json"
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    _, cost, _ = load_instance(EXAMPLE_PATH)
    np.testing.assert_array_equal(np.round(cost), np.array(expected["rounded_cost_matrix"]))
    np.testing.assert_allclose(cost, np.array(expected["exact_cost_matrix_4dp"]), atol=1e-4)


def test_example_instance_is_the_proposals_four_songs():
    songs, _, meta = load_instance(EXAMPLE_PATH)
    assert meta["playlist_name"] == "Big Room House | Festival Bangers"
    assert [song.track_name for song in songs] == [
        "Caribbean Rave - Instrumental Mix",
        "Tremor - Sensation 2014 Anthem",
        "Spack Jarrow - Original Mix",
        "Louder - Radio Edit",
    ]
    assert [song.camelot for song in songs] == ["9A", "11A", "9B", "3B"]
    assert [round(song.tempo, 1) for song in songs] == [128.0, 128.0, 191.9, 128.0]


# --- data loading and reproducibility (need data/raw/spotify_songs.csv) --------------
@pytest.fixture(scope="module")
def playlists():
    return load_playlists(DEFAULT_CSV_PATH)


@needs_dataset
def test_csv_is_the_expected_snapshot():
    assert file_sha256(DEFAULT_CSV_PATH) == read_instance(EXAMPLE_PATH)["dataset_sha256"]


@needs_dataset
def test_zero_tempo_rows_are_dropped():
    songs = load_songs(DEFAULT_CSV_PATH)
    assert len(songs) == 32_833 - 1  # the snapshot has exactly one zero-tempo row
    assert min(song.tempo for song in songs) > 0


@needs_dataset
def test_playlists_have_no_duplicate_songs(playlists):
    assert len(playlists) == 471
    for playlist in playlists.values():
        track_ids = [song.track_id for song in playlist.songs]
        assert len(track_ids) == len(set(track_ids))
        titles = [
            (s.track_name.lower(), s.track_artist.lower())
            for s in playlist.songs
            if s.track_name != "NA"
        ]
        assert len(titles) == len(set(titles))


@needs_dataset
def test_a_playlist_listed_under_three_genres_is_counted_once(playlists):
    # This playlist has 247 rows in the CSV (100 tracks under 3 genre labels).
    playlist = playlists["4JkkvMpVl4lSioqQjeAL0q"]
    assert len(playlist.songs) == 100


@needs_dataset
def test_regenerating_gives_identical_instances(playlists):
    sha = file_sha256(DEFAULT_CSV_PATH)
    main = generate_main_instances(playlists, sha)
    pilot = generate_pilot_instances(playlists, main, sha)
    example = make_example_instance(playlists, sha)
    for instance in main:
        assert instance == read_instance(INSTANCES_DIR / f"{instance['name']}.json"), instance["name"]
    for instance in pilot:
        assert instance == read_instance(PILOT_DIR / f"{instance['name']}.json"), instance["name"]
    assert example == read_instance(EXAMPLE_PATH)


@needs_dataset
def test_saved_files_are_byte_identical_to_a_fresh_dump(playlists):
    # Same content is not enough for git: the bytes on disk must not change either.
    sha = file_sha256(DEFAULT_CSV_PATH)
    instance = generate_main_instances(playlists, sha)[0]
    text = json.dumps(instance, indent=2, ensure_ascii=False) + "\n"
    assert text == Path(INSTANCES_DIR / f"{instance['name']}.json").read_text(encoding="utf-8")

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
