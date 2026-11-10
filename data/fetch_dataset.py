"""Download the Spotify Songs dataset and check that it is the exact file we used.

    python3 data/fetch_dataset.py            # or: make data
    python3 data/fetch_dataset.py --force    # download again even if the file is fine

The dataset is the TidyTuesday "Spotify Songs" snapshot of 2020-01-21 (32,833 rows,
471 playlists). It is not committed to the repository; this script puts it at
data/raw/spotify_songs.csv. Every test instance was generated from this exact file,
so the script checks its SHA-256 fingerprint. If the file is already there and the
fingerprint matches, nothing is downloaded.

Standard library only, so it runs before `make setup`.
"""

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

DATASET_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
    "data/2020/2020-01-21/spotify_songs.csv"
)
EXPECTED_SHA256 = "9902920cfe4940f0914ebb6716801a42f7f19ac88fbd6693eaae7e2822b16845"
DEFAULT_PATH = Path(__file__).resolve().parent / "raw" / "spotify_songs.csv"


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file as a hex string, reading it in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_dataset(path: Path = DEFAULT_PATH, url: str = DATASET_URL, force: bool = False) -> Path:
    """Make sure `path` holds the verified dataset, downloading it only if needed.

    Raises RuntimeError if the downloaded file does not match EXPECTED_SHA256 (the
    partial download is deleted, so a bad file never sits at `path`).
    """
    path = Path(path)
    if path.exists() and not force:
        if sha256_of(path) == EXPECTED_SHA256:
            print(f"{path} is already present and its SHA-256 matches; nothing to download.")
            return path
        print(f"{path} exists but its SHA-256 does not match; downloading it again.")

    path.parent.mkdir(parents=True, exist_ok=True)
    # Download next to the target and rename at the end, so an interrupted
    # download never leaves a half-written CSV under the real name.
    partial = path.with_name(path.name + ".part")
    print(f"Downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        actual = sha256_of(partial)
        if actual != EXPECTED_SHA256:
            raise RuntimeError(
                f"downloaded file has SHA-256 {actual}, expected {EXPECTED_SHA256}; "
                "the upstream file may have changed"
            )
        os.replace(partial, path)
    finally:
        if partial.exists():
            partial.unlink()
    print(f"Saved {path} (SHA-256 verified).")
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH, help="where to save the CSV")
    parser.add_argument("--force", action="store_true", help="download even if the file is fine")
    args = parser.parse_args(argv)
    try:
        fetch_dataset(args.output, force=args.force)
    except (OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
