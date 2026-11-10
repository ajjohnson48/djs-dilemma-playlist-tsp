"""Load the Spotify Songs CSV into song records and group them into playlists.

Data flow:  CSV row  ->  Song (one per row)  ->  Playlist (one per playlist_id)

The CSV (TidyTuesday, 2020-01-21) has one row per (track, playlist) pair, so a track
on three playlists appears in three rows. Two kinds of cleaning happen here:

1. Rows whose tempo is 0 are dropped (Spotify could not detect a beat; a zero tempo
   would also divide by zero in the tempo penalty). The snapshot has exactly one.
2. Each playlist keeps a song only once. A row is skipped if its playlist already
   has the same track_id (8 playlists are listed under two or three genre/subgenre
   labels, which repeats their rows), or the same title and artist ignoring case
   (the same song released twice, e.g. as a single and on an album, under two
   track_ids). The first row in CSV order wins, so the result is deterministic.

Missing titles/artists appear in the CSV as the text "NA" (5 rows). Those rows are
kept (their audio features are fine), but they are only de-duplicated by track_id:
two different unknown songs must not be merged just because both are named "NA".
"""

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from src.common.camelot import to_camelot

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV_PATH = REPO_ROOT / "data" / "raw" / "spotify_songs.csv"

MISSING_TEXT = "NA"  # how the CSV marks a missing track name or artist


@dataclass(frozen=True)
class Song:
    """One song, with the three audio features the transition cost uses."""

    track_id: str
    track_name: str
    track_artist: str
    tempo: float  # beats per minute (BPM)
    key: int  # pitch class of the tonic: 0 = C, 1 = C#, ..., 11 = B
    mode: int  # 1 = major, 0 = minor
    energy: float  # Spotify's intensity score, 0.0 (calm) to 1.0 (intense)
    playlist_id: str
    playlist_name: str
    playlist_genre: str

    @property
    def camelot(self) -> str:
        """Camelot wheel code of the song's key, e.g. "9A" for E minor."""
        return to_camelot(self.key, self.mode)


@dataclass
class Playlist:
    """A Spotify playlist and its de-duplicated songs, in CSV order."""

    playlist_id: str
    playlist_name: str
    playlist_genre: str  # the first genre the playlist is listed under in the CSV
    songs: list[Song] = field(default_factory=list)


def file_sha256(path: Path = DEFAULT_CSV_PATH) -> str:
    """SHA-256 of a file as hex; stored in every instance file to record its source."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(csv_path: Path = DEFAULT_CSV_PATH) -> list[dict[str, str]]:
    """Read every row of the CSV as a dict of column name -> text."""
    with open(csv_path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def song_from_row(row: dict[str, str]) -> Song:
    """Turn one CSV row into a Song, converting the numeric columns."""
    return Song(
        track_id=row["track_id"],
        track_name=row["track_name"],
        track_artist=row["track_artist"],
        tempo=float(row["tempo"]),
        key=int(row["key"]),
        mode=int(row["mode"]),
        energy=float(row["energy"]),
        playlist_id=row["playlist_id"],
        playlist_name=row["playlist_name"],
        playlist_genre=row["playlist_genre"],
    )


def load_songs(csv_path: Path = DEFAULT_CSV_PATH) -> list[Song]:
    """Load every row as a Song, dropping rows with a zero tempo.

    Songs are not de-duplicated here; see group_by_playlist.
    """
    songs = [song_from_row(row) for row in read_rows(csv_path)]
    return [song for song in songs if song.tempo > 0]


def _title_key(song: Song):
    """(title, artist) in lowercase, or None if either is missing in the CSV."""
    if song.track_name in (MISSING_TEXT, "") or song.track_artist in (MISSING_TEXT, ""):
        return None
    return (song.track_name.strip().lower(), song.track_artist.strip().lower())


def group_by_playlist(songs: list[Song]) -> dict[str, Playlist]:
    """Group songs by playlist_id, keeping each song once per playlist.

    Returns {playlist_id: Playlist} in order of first appearance. A song is skipped
    if its playlist already holds the same track_id or the same (title, artist)
    ignoring case; the first occurrence is kept.
    """
    playlists: dict[str, Playlist] = {}
    seen_track_ids: dict[str, set[str]] = {}
    seen_titles: dict[str, set[tuple[str, str]]] = {}

    for song in songs:
        playlist_id = song.playlist_id
        if playlist_id not in playlists:
            playlists[playlist_id] = Playlist(playlist_id, song.playlist_name, song.playlist_genre)
            seen_track_ids[playlist_id] = set()
            seen_titles[playlist_id] = set()

        title = _title_key(song)
        if song.track_id in seen_track_ids[playlist_id] or title in seen_titles[playlist_id]:
            continue  # duplicate within this playlist
        seen_track_ids[playlist_id].add(song.track_id)
        if title is not None:
            seen_titles[playlist_id].add(title)
        playlists[playlist_id].songs.append(song)

    return playlists


def load_playlists(csv_path: Path = DEFAULT_CSV_PATH) -> dict[str, Playlist]:
    """Load the CSV and return its de-duplicated playlists ({playlist_id: Playlist})."""
    return group_by_playlist(load_songs(csv_path))

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
