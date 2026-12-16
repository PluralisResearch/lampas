"""vast CLI 1.5.1's argument parser as the stand-ins for it read a call, so a stand-in refuses what 1.5.1 refuses
with its usage exit 2 at the calls the rental tools make: an option the command lacks, an option with no value or with
one of a type 1.5.1 doesn't read, and a positional missing, extra or of the wrong type. A word after a value option
that argparse reads as an option, as it reads `-x`, `-h box1` and `--env=a b` (`_option_like`), leaves that option with
no value. The `--option=value` form isn't read as a value of its option, since the tools pass none.

The options and positionals are each command's in 1.5.1's `--help`, limited to the ones the tools pass, and an option
the tools start to pass joins only once that help lists it. A query's words aren't read: the clis lane
(`tools/testing/tests/clis`) runs the tools' own calls, queries among them, on the real 1.5.1, which answers a query it
can't read with an exit 0.
"""

import re
from collections.abc import Sequence
from typing import Final

# why: the options each vast CLI 1.5.1 command the tools call takes beside the global --raw, each read from that
# command's --help in 1.5.1, with the type its parser reads the value as, "" for a flag; and the positionals each takes
# by type, None for any number of words (a search's query); an option the tools start to pass joins only once that
# help lists it
OPTIONS: Final[dict[tuple[str, str], dict[str, str]]] = {
    ("search", "offers"): {"-o": "str", "--limit": "int", "--storage": "float"},
    ("create", "instance"): {
        "--image": "str",
        "--disk": "float",
        "--ssh": "",
        "--direct": "",
        "--env": "str",
        "--label": "str",
        "--onstart-cmd": "str",
        "--cancel-unavail": "",
        "--retry": "int",
    },
    ("show", "instances"): {"--limit": "int", "--next-token": "str"},
    ("destroy", "instance"): {"-y": ""},
    ("show", "invoices"): {"--only_charges": "", "--instance_label": "str"},
}
POSITIONALS: Final[dict[tuple[str, str], tuple[str, ...] | None]] = {
    ("search", "offers"): None,
    ("create", "instance"): ("int",),
    ("show", "instance"): ("int",),
    ("show", "instances"): (),
    ("attach", "ssh"): ("int", "str"),
    ("destroy", "instance"): ("int",),
    ("show", "user"): (),
    ("show", "invoices"): (),
}
# why: the grammar of int() and float(), the types 1.5.1's parser reads values with, so a value is judged without
# catching their ValueError
NUMBERS: Final[dict[str, re.Pattern[str]]] = {
    "int": re.compile(r"\s*[+-]?\d(?:_?\d)*\s*"),
    "float": re.compile(
        r"\s*[+-]?(?:(?:\d(?:_?\d)*(?:\.(?:\d(?:_?\d)*)?)?|\.\d(?:_?\d)*)(?:e[+-]?\d(?:_?\d)*)?|inf(?:inity)?|nan)\s*",
        re.IGNORECASE,
    ),
}
# why: the dash-led words argparse reads as values rather than options, a negative number as Python 3.12's
# `_negative_number_matcher` reads one, the Python the clis job runs 1.5.1 on; 3.13 and later take any word that starts
# with a dash and a digit as a number, so under them the stand-ins refuse more than 1.5.1 does, never less
NEGATIVE: Final = re.compile(r"-\d+|-\d*\.\d+")
# why: the short options each command's 1.5.1 help declares, -h on every one; argparse reads a dash-led word whose
# first two characters name one of them as that option before it reads a word holding a space as a value
# (`_get_option_tuples`)
SHORT: Final[dict[tuple[str, str], frozenset[str]]] = {
    ("search", "offers"): frozenset({"-b", "-d", "-h", "-i", "-n", "-o", "-r", "-t"}),
    ("create", "instance"): frozenset({"-h"}),
    ("show", "instance"): frozenset({"-h", "-q"}),
    ("show", "instances"): frozenset({"-a", "-h", "-l", "-q", "-s", "-t", "-v"}),
    ("attach", "ssh"): frozenset({"-h"}),
    ("destroy", "instance"): frozenset({"-h", "-y"}),
    ("show", "user"): frozenset({"-h", "-q"}),
    ("show", "invoices"): frozenset({"-c", "-e", "-h", "-p", "-q", "-s"}),
}


def refusal(words: Sequence[str]) -> str | None:
    """What vast CLI 1.5.1's parser says of a call it refuses with its usage exit 2: an option the command lacks, an
    option with no value or one of the wrong type, or a positional missing, extra or of the wrong type; None when it
    takes the call."""
    head = [*words[:2], "", ""]
    command, rest = (head[0], head[1]), [word for word in words[2:] if word != "--raw"]
    options = OPTIONS.get(command, {})
    positionals: list[str] = []
    while rest:
        word = rest.pop(0)
        if not _option_like(word, command):
            positionals.append(word)
        elif word not in options:
            return f"unrecognized arguments: {word}"
        elif options[word] and (not rest or _option_like(rest[0], command)):
            return f"argument {word}: expected one argument"
        elif options[word] and not _reads(options[word], value := rest.pop(0)):
            return f"argument {word}: invalid {options[word]} value: '{value}'"
    kinds = POSITIONALS.get(command, ())
    if kinds is not None and len(positionals) != len(kinds):
        return f"{' '.join(command)} takes {len(kinds)} arguments, not {len(positionals)}"
    pairs = zip(kinds, positionals, strict=True) if kinds is not None else iter(())
    wrong = [(kind, value) for kind, value in pairs if not _reads(kind, value)]
    return f"invalid {wrong[0][0]} value: '{wrong[0][1]}'" if wrong else None


def _reads(kind: str, value: str) -> bool:
    """Whether 1.5.1's parser reads `value` as the type `kind` names."""
    return kind == "str" or NUMBERS[kind].fullmatch(value) is not None


def _option_like(word: str, command: tuple[str, str]) -> bool:
    """Whether 1.5.1's argparse reads `word` as an option of `command` rather than as a value or a positional
    (`_parse_optional`): it starts with a dash and isn't a lone dash, and either its first two characters name one of
    the command's short options, or it is `--name=value` with no space in the name, or it is neither a negative number
    nor a word holding a space. argparse reads `--name=value` as the option it names or abbreviates before it reads a
    word holding a space as a value, and as a value when the command has no such option, so for a name the command
    lacks the stand-ins refuse more than 1.5.1 does, never less."""
    if not word.startswith("-") or word == "-":
        return False
    name, equals, _ = word.partition("=")
    return (
        word[:2] in SHORT.get(command, frozenset())
        or (name.startswith("--") and equals == "=" and " " not in name)
        or (NEGATIVE.fullmatch(word) is None and " " not in word)
    )
