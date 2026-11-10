"""Generate the shared test instances from the Spotify Songs CSV.

    python3 experiments/make_instances.py          # or: make instances

Writes (overwriting) the 140 main instances to tests/test_inputs/instances/, the
6 GA-pilot instances to tests/test_inputs/pilot/ and the proposal's 4-song example to
tests/test_inputs/example4.json, then prints how many playlists were long enough for
each length. The seeds are fixed (see src/common/instances.py), so running it again
on the same CSV rewrites identical files. Run `make data` first if the CSV is missing.
"""

import argparse
import sys
from pathlib import Path

# Make `import src...` work when this file is run as a script from any directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.dataset import DEFAULT_CSV_PATH, file_sha256, load_playlists, read_rows  # noqa: E402
from src.common.instances import (  # noqa: E402
    EXAMPLE_PATH,
    INSTANCE_LENGTHS,
    INSTANCES_DIR,
    PILOT_DIR,
    eligible_playlists,
    generate_main_instances,
    generate_pilot_instances,
    make_example_instance,
    save_instance,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate the shared test instances.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="Spotify Songs CSV")
    args = parser.parse_args(argv)
    if not args.csv.exists():
        print(f"error: {args.csv} not found; run `make data` first", file=sys.stderr)
        return 1

    dataset_sha256 = file_sha256(args.csv)
    playlists = load_playlists(args.csv)
    total_rows = len(read_rows(args.csv))
    kept_songs = sum(len(p.songs) for p in playlists.values())
    print(f"CSV rows: {total_rows:,}; playlists: {len(playlists)}; "
          f"songs after cleaning (zero tempo dropped, de-duplicated per playlist): {kept_songs:,}")

    main_instances = generate_main_instances(playlists, dataset_sha256)
    pilot_instances = generate_pilot_instances(playlists, main_instances, dataset_sha256)
    example = make_example_instance(playlists, dataset_sha256)

    for instance in main_instances:
        save_instance(instance, INSTANCES_DIR / f"{instance['name']}.json")
    for instance in pilot_instances:
        save_instance(instance, PILOT_DIR / f"{instance['name']}.json")
    save_instance(example, EXAMPLE_PATH)

    print("\n  n  playlists with >= n songs  instances")
    for n in INSTANCE_LENGTHS:
        written = sum(1 for instance in main_instances if instance["n"] == n)
        print(f"{n:3d}  {len(eligible_playlists(playlists, n)):24d}  {written:9d}")
    print(f"\nWrote {len(main_instances)} main instances to {INSTANCES_DIR.relative_to(REPO_ROOT)}/, "
          f"{len(pilot_instances)} pilot instances to {PILOT_DIR.relative_to(REPO_ROOT)}/ "
          f"and {EXAMPLE_PATH.relative_to(REPO_ROOT)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
