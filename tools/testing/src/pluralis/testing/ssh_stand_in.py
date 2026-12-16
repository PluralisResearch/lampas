"""A stand-in for ssh and scp on this machine, with the interface the remote launcher calls, so the tests run the
launcher's own commands against a "box" that is a folder here.

`install(folder)` writes two executables named `ssh` and `scp` into `folder`; a test puts the folder first on PATH,
which changes the environment and nothing of our code, so `pluralis.cli.remote` runs its real argument lists.
`ssh [-F FILE] [-i KEY] [-o OPTION]... [-p PORT] USER@HOST COMMAND...` runs the command words, joined by spaces as
ssh joins them, with `/bin/sh -c` in its own place, so the command's stdin, stdout and stderr are the caller's pipes
and closing ssh's stdin closes the command's, as ssh passes the end of its input on.
`scp [-q] [-r] [-F FILE] [-i KEY] [-o OPTION]... [-P PORT] SOURCE... TARGET` copies with `cp`, `-r` as `cp -R`, and a
`USER@HOST:` prefix names a path on this machine. Each refuses an option outside that subset, a key file that does not
exist, and a `-F` file or an `-o` option the real ssh refuses, read with `ssh -G` over no configuration file but the
call's own, each with ssh's exit status 255, so a launcher that passed an option the stand-in would ignore, or a
misspelt `-o`, fails here rather than on a rented box. The port and the known-hosts file are read and not used. With
`keys`, the host is checked as a box's sshd checks the key a client offers: a call to a host `keys` doesn't name, or
with any key file but that host's own, fails with ssh's status 255 and its words for a refused key, so a test sees
every box reached over its own key alone and none over another's. On a host without util-linux's `setsid`, as macOS
is, `install` writes a stand-in for it too: `setsid -f COMMAND...` runs the command in a session of its own and
returns at once, as the detached start (`pluralis.cli.detached`) calls it.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, NoReturn

SSH_FAILED: Final = 255
# why: the options the remote launcher passes; each takes a value except -q and -r
VALUE_OPTIONS: Final = {"ssh": frozenset({"-F", "-i", "-o", "-p"}), "scp": frozenset({"-F", "-i", "-o", "-P"})}
FLAGS: Final = {"ssh": frozenset[str](), "scp": frozenset({"-q", "-r"})}
SETSID: Final = "setsid"
# why: the system's OpenSSH client, at this path on macOS and on Ubuntu, which parses an `-o` option as every ssh does
REAL_SSH: Final = "/usr/bin/ssh"
LAUNCHER: Final = '#!/bin/sh\nexec "@PYTHON@" -m pluralis.testing.ssh_stand_in @NAME@ @KEYS@ "$@"\n'
# why: the file beside the stand-ins that maps each host to the one key file its sshd takes, written by `install`
KEYS_FILE: Final = "keys.json"


def install(folder: Path, keys: Mapping[str, Path] | None = None) -> Path:
    """Write the `ssh` and `scp` stand-ins, and `setsid` where the host lacks one, into `folder`, made if missing, and
    return it for the front of PATH; with `keys`, each host takes only its own key file there."""
    folder.mkdir(parents=True, exist_ok=True)
    held = folder / KEYS_FILE
    if keys is not None:
        held.write_text(json.dumps({host: str(key) for host, key in keys.items()}), encoding="utf-8")
    for name in [*VALUE_OPTIONS, *([SETSID] if shutil.which(SETSID) is None else [])]:
        launcher = folder / name
        text = LAUNCHER.replace("@PYTHON@", sys.executable).replace("@NAME@", name)
        launcher.write_text(text.replace("@KEYS@", shlex.quote(str(held))), encoding="utf-8")
        launcher.chmod(0o755)
    return folder


def refuse(name: str, why: str) -> NoReturn:
    """End as ssh does when it cannot run, with its exit status and one line on stderr."""
    sys.stderr.write(f"{name} stand-in: {why}\n")
    raise SystemExit(SSH_FAILED)


def operands(name: str, argv: Sequence[str]) -> tuple[frozenset[str], str | None, list[str]]:
    """The flags given, the key file offered and the words after the options, refusing an unknown option, a key file
    that is missing and a `-F` file or an `-o` option the real ssh refuses."""
    flags: set[str] = set()
    settings: list[str] = []
    key: str | None = None
    words = list(argv)
    while words and words[0].startswith("-"):
        option = words.pop(0)
        if option in FLAGS[name]:
            flags.add(option)
        elif option in VALUE_OPTIONS[name] and words:
            value = words.pop(0)
            if option == "-i" and not Path(value).is_file():
                refuse(name, f"no key file at {value}")
            key = value if option == "-i" else key
            settings += [option, value] if option in {"-F", "-o"} else []
        else:
            refuse(name, f"the option {option!r} is outside the launcher's subset")
    if settings and (refused := ssh_refusal(settings)) is not None:
        refuse(name, refused)
    return frozenset(flags), key, words


def check_key(name: str, held: Path, host: str, key: str | None) -> None:
    """Refuse, as a box's sshd refuses a key it doesn't hold, a call to `host` that offers any key file but the one
    `held` maps it to, once `install` wrote that map; a host the map doesn't name holds no key."""
    if not held.is_file():
        return
    keys: dict[str, str] = json.loads(held.read_text(encoding="utf-8"))
    if key is None or keys.get(host) != key:
        refuse(name, f"root@{host}: Permission denied (publickey).")


def host_of(word: str) -> str:
    """The host a `USER@HOST` or `USER@HOST:PATH` operand names."""
    return word.partition("@")[2].partition(":")[0]


def ssh_refusal(settings: Sequence[str]) -> str | None:
    """What the real ssh says when it refuses these `-F` and `-o` settings, read with `ssh -G`, which parses its
    command line and prints the configuration it makes without connecting, over no configuration file but a `-F` of
    the settings; None when it takes them. scp hands its `-F` and `-o` settings to ssh, so scp's are read the same
    way."""
    argv = [REAL_SSH, "-G", "-F", os.devnull, *settings, "box"]
    done = subprocess.run(argv, capture_output=True, text=True, check=False)  # noqa: S603  # why: a fixed program
    return None if done.returncode == 0 else " ".join(done.stderr.split())


def local_path(word: str) -> str:
    """The path a `USER@HOST:PATH` operand names on this machine; a plain path is itself."""
    remote, colon, path = word.partition(":")
    return path if colon and "@" in remote else word


def detach(command: Sequence[str]) -> NoReturn:
    """Run `command` in a session of its own, in the background, and end at once, as `setsid -f` does."""
    if os.fork() == 0:
        os.setsid()
        os.execvp(command[0], list(command))  # noqa: S606  # why: setsid runs the command it is given, as the box's does
    raise SystemExit(0)


def main(argv: Sequence[str]) -> NoReturn:
    """Run as `ssh` or `scp`, named by the first argument, in this process's place, the hosts' keys in the file the
    second names."""
    name, held, *rest = argv
    if name == SETSID:
        detach(rest[1:] if rest[:1] == ["-f"] else rest)
    flags, key, words = operands(name, rest)
    if name == "ssh":
        if len(words) < 2:  # noqa: PLR2004  # why: a destination and at least one command word
            refuse(name, "a destination and a command are needed")
        check_key(name, Path(held), host_of(words[0]), key)
        os.execv("/bin/sh", ["/bin/sh", "-c", " ".join(words[1:])])  # noqa: S606  # why: ssh runs the command so
    if len(words) < 2:  # noqa: PLR2004  # why: at least one source and the target
        refuse(name, "a source and a target are needed")
    for word in words:
        if "@" in word.partition(":")[0] and ":" in word:
            check_key(name, Path(held), host_of(word), key)
    recursive = ["-R"] if "-r" in flags else []
    os.execv("/bin/cp", ["/bin/cp", *recursive, *(local_path(word) for word in words)])  # noqa: S606  # why: as scp


if __name__ == "__main__":
    main(sys.argv[1:])
