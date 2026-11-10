"""Camelot wheel mapping and step distance, checked against hand-made tables."""

import pytest

from src.common.camelot import camelot_steps, key_name, parse_camelot, to_camelot

# Written out by hand from the Camelot wheel (Mixed In Key), independent of the module.
MAJOR = {"C": "8B", "C#": "3B", "D": "10B", "D#": "5B", "E": "12B", "F": "7B",
         "F#": "2B", "G": "9B", "G#": "4B", "A": "11B", "A#": "6B", "B": "1B"}
MINOR = {"C": "5A", "C#": "12A", "D": "7A", "D#": "2A", "E": "9A", "F": "4A",
         "F#": "11A", "G": "6A", "G#": "1A", "A": "8A", "A#": "3A", "B": "10A"}
PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@pytest.mark.parametrize("key", range(12))
def test_major_keys_map_to_b_codes(key):
    assert to_camelot(key, 1) == MAJOR[PITCHES[key]]


@pytest.mark.parametrize("key", range(12))
def test_minor_keys_map_to_a_codes(key):
    assert to_camelot(key, 0) == MINOR[PITCHES[key]]


def test_all_24_keys_get_different_codes():
    codes = {to_camelot(key, mode) for key in range(12) for mode in (0, 1)}
    assert len(codes) == 24


@pytest.mark.parametrize("key", range(12))
def test_relative_minor_shares_the_number(key):
    # The relative minor is 3 semitones below the major (C major <-> A minor).
    major_number, _ = parse_camelot(to_camelot(key, 1))
    minor_number, _ = parse_camelot(to_camelot((key + 9) % 12, 0))
    assert major_number == minor_number


@pytest.mark.parametrize("key", range(12))
def test_one_step_clockwise_is_a_fifth_up(key):
    # 8B (C) -> 9B (G): a perfect fifth (7 semitones) up is the next number.
    number, _ = parse_camelot(to_camelot(key, 1))
    next_number, _ = parse_camelot(to_camelot((key + 7) % 12, 1))
    assert next_number == number % 12 + 1


def test_example_songs_keys():
    # The proposal's table: A E minor (9A), B F# minor (11A), C G major (9B), D C# major (3B)
    assert to_camelot(4, 0) == "9A"
    assert to_camelot(6, 0) == "11A"
    assert to_camelot(7, 1) == "9B"
    assert to_camelot(1, 1) == "3B"
    assert key_name(6, 0) == "F# minor"
    assert key_name(1, 1) == "C# major"


@pytest.mark.parametrize(
    "a, b, steps",
    [
        ("9A", "9A", 0),    # same key
        ("9A", "10A", 1),   # neighbor
        ("9A", "8A", 1),    # neighbor, other direction
        ("9A", "9B", 1),    # relative major/minor
        ("12B", "1B", 1),   # the wheel wraps: 12 is next to 1
        ("1A", "11A", 2),   # wrap the short way: 1 -> 12 -> 11
        ("9A", "11A", 2),   # example A-B
        ("9B", "10A", 2),   # one around + letter change
        ("11A", "9B", 3),   # example B-C
        ("11A", "3B", 5),   # example B-D: 11 -> 12 -> 1 -> 2 -> 3, plus letter
        ("9B", "3B", 6),    # example C-D: opposite side of the wheel
        ("9A", "3B", 7),    # example A-D: the farthest possible
    ],
)
def test_camelot_steps_hand_checked(a, b, steps):
    assert camelot_steps(a, b) == steps
    assert camelot_steps(b, a) == steps


def test_steps_never_exceed_seven():
    codes = [to_camelot(key, mode) for key in range(12) for mode in (0, 1)]
    assert max(camelot_steps(a, b) for a in codes for b in codes) == 7


@pytest.mark.parametrize("key, mode", [(12, 1), (-1, 0), (3, 2)])
def test_invalid_key_or_mode_is_rejected(key, mode):
    with pytest.raises(ValueError):
        to_camelot(key, mode)


@pytest.mark.parametrize("code", ["13A", "0B", "9C", "A", "", "9"])
def test_invalid_codes_are_rejected(code):
    with pytest.raises(ValueError):
        parse_camelot(code)

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
