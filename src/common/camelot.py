"""Spotify key/mode to the Camelot wheel, and distance between two keys on the wheel.

Spotify describes a song's key with two numbers:
  * key:  the pitch class of the tonic, 0-11 (0 = C, 1 = C#, 2 = D, ..., 11 = B)
  * mode: 1 = major, 0 = minor

DJs use the Camelot wheel instead [Mixed In Key, reference 3]. It is a clock face
with the numbers 1-12 and two rings: letter A for minor keys and B for major keys.
It is arranged so that:
  * one step around the clock (e.g. 8B -> 9B, or 12B -> 1B) is a key with one more
    or one fewer sharp/flat (a perfect fifth away), which mixes smoothly;
  * the same number with the other letter (8B <-> 8A, C major <-> A minor) is the
    relative major/minor: the same seven notes, so it also mixes smoothly.

Camelot codes are kept as short strings such as "9A" because that is how DJs write
them and how they are stored in the instance JSON files.
"""

PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

MAJOR_LETTER = "B"
MINOR_LETTER = "A"
WHEEL_SIZE = 12  # numbers on the wheel; 12 sits next to 1

# Camelot number of each major key, indexed by Spotify pitch class.
MAJOR_CAMELOT_NUMBER = {
    0: 8,    # C   -> 8B
    1: 3,    # C#  -> 3B
    2: 10,   # D   -> 10B
    3: 5,    # D#  -> 5B
    4: 12,   # E   -> 12B
    5: 7,    # F   -> 7B
    6: 2,    # F#  -> 2B
    7: 9,    # G   -> 9B
    8: 4,    # G#  -> 4B
    9: 11,   # A   -> 11B
    10: 6,   # A#  -> 6B
    11: 1,   # B   -> 1B
}

# Camelot number of each minor key, indexed by Spotify pitch class.
MINOR_CAMELOT_NUMBER = {
    0: 5,    # C   minor -> 5A
    1: 12,   # C#  minor -> 12A
    2: 7,    # D   minor -> 7A
    3: 2,    # D#  minor -> 2A
    4: 9,    # E   minor -> 9A
    5: 4,    # F   minor -> 4A
    6: 11,   # F#  minor -> 11A
    7: 6,    # G   minor -> 6A
    8: 1,    # G#  minor -> 1A
    9: 8,    # A   minor -> 8A
    10: 3,   # A#  minor -> 3A
    11: 10,  # B   minor -> 10A
}


def to_camelot(key: int, mode: int) -> str:
    """Return the Camelot code ("9A", "12B", ...) of a Spotify key and mode.

    >>> to_camelot(4, 0)   # E minor
    '9A'
    >>> to_camelot(7, 1)   # G major
    '9B'
    """
    if key not in MAJOR_CAMELOT_NUMBER:
        raise ValueError(f"key must be a pitch class 0-11, got {key!r}")
    if mode == 1:
        return f"{MAJOR_CAMELOT_NUMBER[key]}{MAJOR_LETTER}"
    if mode == 0:
        return f"{MINOR_CAMELOT_NUMBER[key]}{MINOR_LETTER}"
    raise ValueError(f"mode must be 1 (major) or 0 (minor), got {mode!r}")


def key_name(key: int, mode: int) -> str:
    """Return a readable key name such as "E minor" or "C# major"."""
    if key not in MAJOR_CAMELOT_NUMBER or mode not in (0, 1):
        raise ValueError(f"invalid key/mode: {key!r}/{mode!r}")
    return f"{PITCH_NAMES[key]} {'major' if mode == 1 else 'minor'}"


def parse_camelot(code: str) -> tuple[int, str]:
    """Split a Camelot code into its number and letter: "11A" -> (11, "A")."""
    number_text, letter = code[:-1], code[-1:]
    if (
        letter not in (MINOR_LETTER, MAJOR_LETTER)
        or not number_text.isdigit()
        or not 1 <= int(number_text) <= WHEEL_SIZE
    ):
        raise ValueError(f"not a Camelot code: {code!r}")
    return int(number_text), letter


def camelot_steps(code_a: str, code_b: str) -> int:
    """Count the steps between two keys on the Camelot wheel (0 to 7).

    Steps = how far apart the numbers are going the short way around the clock
    (0-6), plus 1 if one key is major and the other minor.

    >>> camelot_steps("9A", "9A")    # same key
    0
    >>> camelot_steps("12B", "1B")   # neighbors: the wheel wraps around
    1
    >>> camelot_steps("9A", "3B")    # opposite side of the wheel, other letter
    7
    """
    number_a, letter_a = parse_camelot(code_a)
    number_b, letter_b = parse_camelot(code_b)
    clockwise = abs(number_a - number_b)
    number_steps = min(clockwise, WHEEL_SIZE - clockwise)  # go the short way round
    letter_steps = 0 if letter_a == letter_b else 1
    return number_steps + letter_steps

# AI Statement: Generative AI (Claude Opus 5.5) was used while making this code
