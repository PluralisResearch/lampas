"""The terminal `up`'s chat holds while it's open (`chat`). From the chat's opening to its close the terminal reads
raw, as prompt_toolkit reads it at a prompt (`prompt_toolkit.input.vt100.raw_mode`), so no key typed at it is a signal:
none reaches this process or the children in its process group, and Ctrl-\\ or Ctrl-Z can't end or stop the serving.
Its keys are read on a thread of their own (`Keys`), and its settings come back as the chat closes (`restored`).

The chat opens only on a terminal this process holds, checked as it opens (`held`), an hour or so after the run's
start: not while `up` runs in the background, where a read or a setting of the terminal would stop the whole process,
the serving loop with it. A terminal that has closed by the time the chat opens keeps it closed, and one that closes
under the open chat ends it, each with one line (`gone`) while the ring serves on.

Unverified: the chat's threads block SIGTTIN and SIGTTOU (`job_control_blocked`), so a terminal that goes to another
job under the open chat fails a read, which ends the chat, rather than stopping the process.
"""

import contextlib
import errno
import os
import select
import signal
import termios
import threading
import tty
from collections.abc import Callable
from typing import Any, Final

from pluralis.cli.names import command

# why: what becomes of the ring when the chat can't hold the terminal, or loses it
SERVES_ON: Final = f"the ring keeps serving, and `{command()} down` ends it"
BACKGROUND: Final = f"not opened: `{command()} up` runs in the background; {SERVES_ON}"
# why: what prompt_toolkit's own raw mode turns off: the echo, the line editing and the keys that signal, so Ctrl-C,
# Ctrl-\ and Ctrl-Z come as bytes; flow control on Ctrl-S and Ctrl-Q; and the CR to NL translation, so Enter comes
# as CR
RAW_LFLAG: Final = termios.ECHO | termios.ICANON | termios.IEXTEN | termios.ISIG
RAW_IFLAG: Final = termios.IXON | termios.IXOFF | termios.ICRNL | termios.INLCR | termios.IGNCR
# units: bytes one read of the keys takes
READ_BYTES: Final = 1024

# why: a terminal's settings as termios gives and takes them
type Settings = list[Any]


class Keys:
    """The keys typed at the terminal on `fd`, read raw on a thread of their own (`thread`) and each read handed to
    `route`, until `stop`; a terminal that closes or fails a read ends the reads, and `lost` hears what failed."""

    def __init__(self, fd: int, *, route: Callable[[bytes], None], lost: Callable[[str], None]) -> None:
        self._fd, self._route, self._lost = fd, route, lost
        self._wake_read, self._wake_write = os.pipe()
        self.thread = threading.Thread(target=self._reads, name="chat-keys", daemon=True)

    def stop(self) -> None:
        """End the reads, at once or as the thread next looks."""
        os.write(self._wake_write, b"\0")

    def close(self) -> None:
        """Close the pipe `stop` wakes the thread through, once the thread has ended."""
        os.close(self._wake_read)
        os.close(self._wake_write)

    def _reads(self) -> None:
        """The thread: each read of the keys handed on until `stop` wakes it or the terminal fails a read."""
        job_control_blocked()
        while True:
            ready, _, _ = select.select([self._fd, self._wake_read], [], [])
            if self._wake_read in ready:
                return
            typed = _typed(self._fd)
            if isinstance(typed, str):
                self._lost(typed)
                return
            self._route(typed)


def held(fd: int) -> Settings | str:
    """The terminal on `fd` reading raw for the chat once this process holds it (`_holds`), and its settings before;
    or the line that says why the chat doesn't open, as `up` runs in the background or the terminal has closed.
    Unverified: SIGTTOU blocked meanwhile, as in `restored`, so a move to the background between the look and the
    setting never stops the run, and a second look after the setting gives such a terminal its settings back and says
    the run is in the background."""
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTOU})
    try:  # boundary: the terminal, which may have closed in the hour since the run started
        before = termios.tcgetattr(fd)
        if not _holds(fd):
            return BACKGROUND
        raw = termios.tcgetattr(fd)
        raw[tty.IFLAG] &= ~RAW_IFLAG
        raw[tty.LFLAG] &= ~RAW_LFLAG
        raw[tty.CC][termios.VMIN] = 1
        termios.tcsetattr(fd, termios.TCSANOW, raw)
        if not _holds(fd):
            # why: the blocked SIGTTOU lets a process in the background set the terminal, so the job that took it
            # between the two looks would otherwise keep the chat's raw settings
            termios.tcsetattr(fd, termios.TCSANOW, before)
            return BACKGROUND
    except (termios.error, OSError) as error:
        return gone(named(error))
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, blocked)
    return before


def restored(fd: int, before: Settings) -> None:
    """The terminal on `fd` given its settings `before` the chat back while this process holds it; a terminal that
    closed keeps what it has. Unverified: a terminal another job holds by then keeps that job's settings, and SIGTTOU
    is blocked meanwhile, so a move to the background between the look and the setting never stops the teardown."""
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTOU})
    try:  # why: the thread's signal mask comes back however the restore ends
        # why: a terminal that closed under the run has no settings to take back
        with contextlib.suppress(termios.error, OSError):
            if _holds(fd):
                termios.tcsetattr(fd, termios.TCSANOW, before)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, blocked)


def job_control_blocked() -> None:
    """SIGTTIN and SIGTTOU blocked in this thread and the threads it starts, Rich's and prompt_toolkit's among them, so
    a terminal that went to another job fails a read with EIO and takes a write, where either signal would stop the
    whole process, the serving loop and the ring's teardown with it."""
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTIN, signal.SIGTTOU})


def gone(why: str) -> str:
    """The chat's line for a terminal that closed under it, `why` saying what failed."""
    return f"closed: the terminal closed ({why}); {SERVES_ON}"


def named(error: termios.error | OSError) -> str:
    """What `error` says failed, its message without its number."""
    return str(error.args[-1]) if error.args else type(error).__name__


def _holds(fd: int) -> bool:
    """Whether this process holds the terminal on `fd`: its process group is the terminal's foreground one, or the
    terminal isn't its controlling terminal, which job control doesn't reach. A terminal that closed raises."""
    try:  # boundary: tcgetpgrp refuses a terminal that isn't this process's controlling one with ENOTTY
        return os.tcgetpgrp(fd) == os.getpgrp()
    except OSError as error:
        if error.errno != errno.ENOTTY:
            raise
        return True


def _typed(fd: int) -> bytes | str:
    """The keys typed on `fd` since the last read, or what failed: a terminal that closed reads its end or fails with
    EIO, as one that went to another job does under a blocked SIGTTIN (`job_control_blocked`)."""
    try:  # boundary: the terminal, which may close or go to another job under the run
        typed = os.read(fd, READ_BYTES)
    except OSError as error:
        return named(error)
    return typed or "end of input"
