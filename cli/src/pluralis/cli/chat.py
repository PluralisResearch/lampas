"""`up`'s chat with the model, in the terminal `up` runs in, once the endpoint is up: one more client of the endpoint
(`chat_stream`).

`up` asks for it when stdin, stdout and stderr are all terminals and `--no-chat` isn't given (`console.terminal_of`),
and it opens only on a terminal this process holds, checked as it opens (`chat_terminal.held`). Everything it draws
goes to stderr, so stdout holds the endpoint alone. While it's open it holds the terminal (`Lines.lend`): a line the
run says prints above the prompt, and each serving status goes to the toolbar under it, which shows the stages up, the
spend so far and the ring's USD an hour, the time left and other clients' requests in flight (`console.Status`).
prompt_toolkit draws the input line and the toolbar, and the chat's pane (`Pane`) everything else.

    key      while a reply streams   at the prompt                             at the footer, the chat closed
    Ctrl-C   stops the reply         clears the line                           ends the ring, as without the chat
    Ctrl-D   -                       leaves the chat; the ring keeps serving   -
    Enter    -                       sends                                     opens the chat again

`/exit` leaves as Ctrl-D does, and each turn is sent with the turns before it, their reasoning left out. From its
opening to its close the chat holds the terminal raw (`chat_terminal`), so no key typed at it is a signal. One thread
reads every key and sends it where the chat is (`Chat._route`): to the prompt, which prompt_toolkit reads through a
pipe; Ctrl-C to the reply that streams; and at the footer Enter, which opens the chat again, and Ctrl-C, which this
process sends itself as SIGINT, so the run's own handler ends the ring. Another thread draws the chat, so the serving's
loop keeps the main thread, where every stop's handler runs (`stops`). A terminal that closes under the open chat ends
it with one line in the run's log while the ring serves on. One line under each reply gives its tok/s per sequence,
its first token's time from Enter, its E[C], its tokens and the context it fills of the model's (`numbers`); the run's
log gets that line and no text of the conversation.

Unverified: other programs reach the endpoint while the chat is open, the chat queueing behind their requests; a line
the run says while a line is typed doesn't break it, and one said while a reply streams prints after it; prompt_toolkit
and the pane draw one at a time; `/new` clears the history, `/think` shows the reasoning in full or collapses it again
and `/help` lists the commands; Alt-Enter adds a line, a pasted block stays whole and Up recalls an earlier message, as
prompt_toolkit does; the history outlives a reopen, and a reply stopped at Ctrl-C stays in it as far as it came, until
`/new`; a streaming reply drops every key but Ctrl-C; SIGTERM from `down` and the run's own ends (its deadline, a
lost stage) close the chat wherever it is, its prompt first, the terminal's settings given back; a terminal that
fails a read or a write without closing ends the chat as a closed one does; and a reply shows what it waits on before
its first token (another client's request, its prompt being read), then its reasoning dim, its two newest rows live,
collapsed to one `think` line with its time and tokens once the answer starts, and the answer as plain text.
"""

import asyncio
import contextlib
import os
import signal
import textwrap
import threading
import time
from collections.abc import Callable, Generator, Sequence
from typing import Final, Protocol, TextIO

from prompt_toolkit import PromptSession
from prompt_toolkit.application import run_in_terminal
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.output import ColorDepth, create_output
from prompt_toolkit.styles import Style as ToolkitStyle

from pluralis.cli import stops
from pluralis.cli.chat_stream import Admitted, Conversation, Ended, Piece, Stopped, Timing, Turn, Waiting
from pluralis.cli.chat_terminal import Keys, Settings, gone, held, job_control_blocked, named, restored
from pluralis.cli.console import WORD_WIDTH, Lines, Span, Status, Style, Terminal, duration, step_line, stop_line
from pluralis.cli.metrics import interval_rate
from pluralis.cli.names import command

PROMPT: Final = "> "
OPENING: Final = "type to talk to the ring; Ctrl-D leaves the chat and the ring keeps serving; /help"
CLOSED: Final = f"closed; the ring keeps serving. Enter reopens it, Ctrl-C or `{command()} down` ends the ring"
HELP: Final = (
    ("chat", "Enter sends, Alt-Enter adds a line, Up recalls an earlier message"),
    ("", "/new clears the history; /think shows the reasoning in full, or collapses it again"),
    ("", "Ctrl-C stops a reply or clears the line; Ctrl-D or /exit leaves, and the ring keeps serving"),
    ("", f"at the footer, Enter opens the chat again; Ctrl-C or `{command()} down` ends the ring"),
)
# why: the endpoint's code for a conversation the model's context can't hold with room for a reply
CONTEXT_TOO_LONG: Final = "context_too_long"
# why: the byte Ctrl-C types on a terminal that reads raw
CTRL_C: Final = b"\x03"
# units: seconds between the prompt's looks at the lines the run said meanwhile, which print above it
DRAIN_S: Final = 0.2
# units: seconds between the prompt's redraws, so the toolbar's time left moves between the serving's looks
TOOLBAR_S: Final = 1.0
# units: seconds the run waits for each of the chat's threads to end once the serving has, before its teardown goes on
CLOSE_S: Final = 5.0
# units: characters of the reasoning's end the live rows are cut from, many times the two rows a terminal shows
TAIL_CHARS: Final = 4096
# units: seconds under which a wait reads to a tenth
TENTHS_UNDER_S: Final = 10.0


class RingEndedError(Exception):
    """The chat ended while the prompt was open, which closes it."""


class Pane(Protocol):
    """Where the chat draws on its terminal: whole lines, coloured at their spans in the rich form, a reply's text as
    it streams, and its live region before the answer, which `settle` ends."""

    def show(self, line: str, spans: Sequence[Span]) -> None:
        """One whole line."""
        ...

    def text(self, text: str, *, dim: bool) -> None:
        """`text` as it streams, no line break added."""
        ...

    def pending(self, rows: Callable[[int], list[str]], doing: Callable[[], str]) -> None:
        """A reply's live region: `rows` at a width once it gives any, else what `doing` says."""
        ...

    def settle(self) -> None:
        """End the live region."""
        ...


class PlainPane:
    """The chat in the plain form on `stream`: lines and text as they are, and no live region."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream

    def show(self, line: str, spans: Sequence[Span]) -> None:
        """`line` alone, since the plain form has no colour."""
        self.text(f"{line}\n", dim=False)

    def text(self, text: str, *, dim: bool) -> None:
        """`text` as it is."""
        self._stream.write(text)
        self._stream.flush()

    def pending(self, rows: Callable[[int], list[str]], doing: Callable[[], str]) -> None:
        """Nothing: the plain form doesn't redraw."""

    def settle(self) -> None:
        """Nothing draws, so nothing ends."""


def dim(word: str, text: str) -> tuple[str, list[Span]]:
    """A step line drawn whole as secondary text, as the chat's own lines under a reply are."""
    line = f"{word:<{WORD_WIDTH}}{text}"
    return line, [(0, len(line), Style.SECONDARY)]


def numbers(timing: Timing, max_positions: int) -> list[str]:
    """What a reply's line under it says, from its stream's timing: its tok/s per sequence, committed tokens after the
    first delivery over the seconds from the first delivery to the last (`metrics.interval_rate`); the first text's
    time from Enter; E[C], said as tokens a step, the tokens after the first delivery over the deliveries after it; its
    tokens; and the context its conversation fills of the model's `max_positions`, once the usage came."""
    deliveries = timing.deliveries
    rate = interval_rate(deliveries)
    said = [f"{rate:.1f} tok/s per sequence" if rate is not None else "one delivery, so no rate"]
    if timing.first_text_s is not None:
        said.append(f"first token {timing.first_text_s:.2f} s")
    if later := deliveries[1:]:
        said.append(f"{sum(delivery.tokens for delivery in later) / len(later):.1f} tokens a step")
    tokens = sum(delivery.tokens for delivery in deliveries)
    said.append(f"{tokens} token{'' if tokens == 1 else 's'}")
    if timing.usage is not None:
        said.append(f"context {timing.usage.total_tokens:,} of {max_positions:,}")
    return said


def thought(timing: Timing) -> str:
    """The `think` line's text: the seconds from the first delivery to the answer's start, or to the last delivery
    when no answer came, and the tokens of the deliveries before the answer."""
    deliveries = timing.deliveries
    before = deliveries if timing.answer_after is None else deliveries[: timing.answer_after]
    end_s = timing.answer_s if timing.answer_s is not None else (deliveries[-1].at_s if deliveries else 0.0)
    start_s = deliveries[0].at_s if deliveries else end_s
    tokens = sum(delivery.tokens for delivery in before)
    return f"{end_s - start_s:.1f} s, {tokens} token{'' if tokens == 1 else 's'}"


def toolbar(shown: tuple[Status, float] | None, mine: set[str], now_s: float) -> str:
    """The toolbar's text from the last status and when it came on the monotonic clock: the stages up, the spend so
    far and the ring's USD an hour, the time left, and the sessions in flight that aren't the chat's own (`mine`),
    other clients' requests."""
    if shown is None:
        return " serving; the first look at the ring comes within a minute"
    status, at_s = shown
    hourly = f", {status.usd_per_hour:.2f} USD/h" if status.usd_per_hour is not None else ""
    left_s = status.minutes_left * 60 - (now_s - at_s)
    said = [
        f"{status.stages_up} of {status.stages} stages up",
        f"{status.spent_usd:.2f} USD so far{hourly}",
        f"{duration(left_s)} left",
    ]
    if others := len(status.in_flight - mine):
        said.append(f"{others} other request{'' if others == 1 else 's'}")
    return f" {'   '.join(said)}"


class _Shown:
    """What a reply's live region draws: what it waits on, since when, and the reasoning so far, its rows left out
    when `/think` shows it in full."""

    def __init__(self, *, full: bool) -> None:
        self._full = full
        self._doing, self._since_s = "sending the turn", time.monotonic()
        self.reasoning: list[str] = []

    def waiting(self) -> None:
        """Another client's request is ahead, from the first time the turn hears so."""
        if not self._doing.startswith("waiting"):
            self._doing, self._since_s = "waiting behind another client's request", time.monotonic()

    def admitted(self, prompt_tokens: int) -> None:
        """The endpoint admitted the turn and reads its prompt."""
        self._doing, self._since_s = f"reading {prompt_tokens:,} prompt tokens", time.monotonic()

    def doing(self) -> str:
        """What the reply waits on and for how long."""
        waited_s = time.monotonic() - self._since_s
        return f"{self._doing}, {f'{waited_s:.1f} s' if waited_s < TENTHS_UNDER_S else duration(waited_s)}"

    def rows(self, width: int) -> list[str]:
        """The reasoning's two newest rows at `width`, none while it shows in full or hasn't begun."""
        if self._full or not self.reasoning:
            return []
        tail = "".join(self.reasoning)[-TAIL_CHARS:].rstrip("\n")
        wrapped = [row for line in tail.splitlines() for row in textwrap.wrap(line, max(width, 1)) or [""]]
        return wrapped[-2:]


def _keys() -> KeyBindings:
    """The prompt's own keys over prompt_toolkit's: Ctrl-C clears the line, and Alt-Enter adds one."""
    keys = KeyBindings()

    @keys.add("c-c")
    def _clear(event: KeyPressEvent) -> None:
        event.current_buffer.reset()

    @keys.add("escape", "enter")
    def _new_line(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    return keys


class Chat:
    """The chat on `terminal` with the model `model` at the endpoint `url`, its turns kept in `conversation`, while
    `lines` lends it the terminal; a `console.Borrower`."""

    def __init__(self, lines: Lines, terminal: Terminal, *, url: str, model: str, conversation: Conversation) -> None:
        self._lines, self._terminal = lines, terminal
        self._url, self._model, self._conversation = url, model, conversation
        self._pane: Pane = PlainPane(terminal.shows)
        if lines.rich:
            from pluralis.cli import views  # noqa: PLC0415  # why: Rich loads only for a terminal the rich form draws on

            self._pane = views.RichPane(terminal.shows)
        self._fd = terminal.keys.fileno()
        self._lock = threading.Lock()
        # why: the footer waits on it for Enter, the serving's end or a terminal that closed
        self._changed = threading.Condition(self._lock)
        self._mine: set[str] = set()
        self._held: list[tuple[str, Sequence[Span]]] = []
        self._shown: tuple[Status, float] | None = None
        self._turn: Turn | None = None
        self._session: PromptSession[str] | None = None
        self._before: Settings | None = None
        self._prompting = self._footer = self._entered = self._ended = self._done = self._think = False
        self._reader = Keys(self._fd, route=self._route, lost=self._lose)
        # why: prompt_toolkit's pipe of the keys and the keys' wake, closed once both of the chat's threads have ended
        self._pipes = contextlib.ExitStack()
        self._input = self._pipes.enter_context(create_pipe_input())
        self._pipes.callback(self._reader.close)
        self._threads = (threading.Thread(target=self._draw, name="chat", daemon=True), self._reader.thread)

    def start(self) -> None:
        """Open the chat on a terminal this process holds (`chat_terminal.held`), read raw, with a thread reading its
        keys and one drawing the chat; otherwise one line says why not, and the ring serves without it."""
        before = held(self._fd)
        if isinstance(before, str):
            self._lines.step("chat", before)
            return
        self._before = before
        for thread in self._threads:
            thread.start()

    def show(self, line: str, spans: Sequence[Span]) -> None:
        """A line the run says, held until the prompt prints it above itself or the reply streaming ends."""
        with self._lock:
            self._held.append((line, spans))

    def status(self, status: Status) -> None:
        """The serving status, for the toolbar."""
        with self._lock:
            self._shown = status, time.monotonic()
            session = self._session if self._prompting else None
        if session is not None:
            session.app.invalidate()

    def close(self) -> None:
        """End the chat, once the serving has: whatever it waits on woken (`_wake`), each of its threads given CLOSE_S
        to end, the terminal's settings back (`_give_back`) and the terminal handed back to `lines`."""
        with self._lock:
            self._ended = self._done = True
        self._wake()
        started = [thread for thread in self._threads if thread.ident is not None]
        for thread in started:
            thread.join(CLOSE_S)
        self._give_back()
        if not any(thread.is_alive() for thread in started):
            self._pipes.close()
        self._lines.take_back(footer=False)

    def _wake(self) -> None:
        """Wake what the chat waits on as it ends: the keys' read, the footer's wait, a reply's stream and the prompt,
        which its own loop closes (`_exit_prompt`)."""
        with self._changed:
            self._changed.notify_all()
            turn, session = self._turn, self._session if self._prompting else None
        self._reader.stop()
        if turn is not None:
            turn.cancel()
        if session is not None and (loop := session.app.loop) is not None:
            # why: a prompt that ended meanwhile closed its loop, and the thread then sees the chat ended itself
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._exit_prompt)

    def _lose(self, why: str) -> None:
        """End the chat on a terminal that closed under it, with one line in the run's log saying what failed; the
        ring serves on."""
        with self._lock:
            if self._done:
                return
            self._done = True
        self._lines.note("chat", gone(why))
        self._wake()

    def _give_back(self) -> None:
        """The terminal's settings before the chat back, once (`chat_terminal.restored`)."""
        with self._lock:
            before, self._before = self._before, None
        if before is not None:
            restored(self._fd, before)

    def _over(self) -> bool:
        """Whether the chat has ended, with the serving or with its terminal."""
        with self._lock:
            return self._done

    def _exit_prompt(self) -> None:
        """End the open prompt with RingEndedError, on its own loop."""
        app = self._session.app if self._session is not None else None
        if app is not None and app.is_running and app.future is not None and not app.future.done():
            app.exit(exception=RingEndedError())

    def _route(self, typed: bytes) -> None:
        """Keys typed while the chat holds the terminal, sent where the chat is: at the footer Enter opens the chat
        again, and Ctrl-C interrupts this process alone, so the run's own handler ends the ring, as Ctrl-C does without
        the chat; while a reply streams Ctrl-C stops it and other keys are dropped; elsewhere each key goes to the
        prompt, which reads it at once or at its next opening. Once the chat has ended, keys are dropped."""
        with self._changed:
            if self._done:
                return
            footer, turn = self._footer, self._turn
            if footer and (b"\r" in typed or b"\n" in typed):
                self._entered = True
                self._changed.notify_all()
        if footer and CTRL_C in typed:
            os.kill(os.getpid(), signal.SIGINT)
        elif turn is not None and CTRL_C in typed:
            turn.cancel()
        elif not footer and turn is None:
            self._input.send_bytes(typed)

    def _draw(self) -> None:
        """The chat's thread: the chat open until the user leaves (`_talk`), then the footer until Enter
        (`_footer_waits`), again, until the chat ends. A terminal that fails a write ends the chat (`_lose`), and the
        ring serves on. However the thread ends, the terminal gets its settings back, so Ctrl-C ends the ring again."""
        job_control_blocked()
        try:  # boundary: the terminal, whose writes fail once it closes under the run; the ring serves on
            self._session = PromptSession(
                input=self._input,
                output=create_output(self._terminal.shows),
                bottom_toolbar=self._toolbar,
                key_bindings=_keys(),
                style=ToolkitStyle.from_dict({"bottom-toolbar": "noreverse dim"}),
                color_depth=ColorDepth.DEPTH_4_BIT,
                refresh_interval=TOOLBAR_S,
            )
            while self._talk() and self._footer_waits():
                continue
        except OSError as error:
            self._lose(named(error))
        finally:
            with self._lock:
                self._prompting, self._done, ended = False, True, self._ended
            self._wake()
            self._give_back()
            self._lines.take_back(footer=not ended)

    def _talk(self) -> bool:
        """The chat open, from its opening line until the user leaves it, then its `closed` line and the footer back:
        True to wait at the footer, False once the chat has ended."""
        with self._lock:
            if self._done:
                return False
            self._footer = False
        self._lines.lend(self)
        self._say("chat", OPENING)
        while not self._over():
            typed = self._prompted()
            if typed is None or (typed.startswith("/") and self._command(typed)):
                break
            if typed and not typed.startswith("/"):
                self._reply(typed)
        with self._lock:
            if self._done:
                return False
            self._footer, self._entered = True, False
        self._flush_held()
        self._say("chat", CLOSED)
        self._lines.take_back()
        return True

    def _footer_waits(self) -> bool:
        """Wait at the footer until Enter, True, or until the chat has ended, False."""
        with self._changed:
            self._changed.wait_for(lambda: self._entered or self._done)
            return not self._done

    def _prompted(self) -> str | None:
        """The line typed at the prompt, stripped, once lines held meanwhile are printed; None at Ctrl-D or once the
        chat has ended."""
        self._flush_held()
        session = self._session
        if session is None:
            return None
        try:  # boundary: prompt_toolkit's Ctrl-D, and the chat's end, each end the prompt with their exception
            # why: a redraw that fails is a terminal that closed, which the keys' read finds; prompt_toolkit's own
            # handler would print it and wait for Enter on a terminal of its own
            return session.prompt(PROMPT, pre_run=self._prompt_opened, set_exception_handler=False).strip()
        except (EOFError, RingEndedError):
            return None
        finally:
            with self._lock:
                self._prompting = False

    def _prompt_opened(self) -> None:
        """At the prompt's start, on its own loop: closed at once once the chat has ended, else the lines the run says
        printed above it every DRAIN_S."""
        with self._lock:
            self._prompting = True
            done = self._done
        if done:
            self._exit_prompt()
        elif self._session is not None:
            self._session.app.create_background_task(self._drained())

    async def _drained(self) -> None:
        """Print the lines the run said above the prompt every DRAIN_S, until prompt_toolkit cancels this as the prompt
        ends; a line taken is printed in the same step, so none is lost to the cancel."""
        # why: a background task of the prompt, which prompt_toolkit cancels when the prompt ends
        while True:
            await asyncio.sleep(DRAIN_S)
            with self._lock:
                waiting = bool(self._held)
            if waiting:
                await run_in_terminal(self._flush_held)

    def _flush_held(self) -> None:
        """Print the lines the run said meanwhile, in the order it said them."""
        with self._lock:
            said, self._held = self._held, []
        for line, spans in said:
            self._pane.show(line, spans)

    def _toolbar(self) -> str:
        """The toolbar's text now (`toolbar`)."""
        with self._lock:
            shown, mine = self._shown, set(self._mine)
        return toolbar(shown, mine, time.monotonic())

    def _say(self, word: str, text: str, *drawn: tuple[str, Sequence[Span]]) -> None:
        """One step line in the run's log, then on the terminal as the lines `drawn`, or as the step line itself. The
        log comes first, so a line on the terminal is in the log already, and a line logged on another thread once it
        shows, as a closed terminal's, comes after it."""
        self._lines.note(word, text)
        for line, spans in drawn or (step_line(word, text),):
            self._pane.show(line, spans)

    def _command(self, typed: str) -> bool:
        """Run the command `typed`; whether it leaves the chat."""
        match typed.split(maxsplit=1)[0]:
            case "/exit":
                return True
            case "/new":
                self._conversation.clear()
                self._say("chat", "history cleared")
            case "/think":
                self._think = not self._think
                self._say("think", "the reasoning shows in full" if self._think else "the reasoning shows as one line")
            case "/help":
                for word, text in HELP:
                    self._pane.show(*step_line(word, text))
            case other:
                self._pane.show(*stop_line(f"refused: {other} isn't a chat command; /help lists them"))
        return False

    def _reply(self, typed: str) -> None:
        """One turn: the request with the turns before it, the reply drawn as it streams (`_streamed`), then its line,
        and the turn kept in the history once its answer came, or as far as it came before a Ctrl-C."""
        turn = self._conversation.turn(self._url, self._model, typed)
        with self._lock:
            if self._done:
                return
            self._turn = turn
        try:  # why: the turn is the chat's to cancel only while it runs
            answer, end = self._streamed(turn)
        finally:
            with self._lock:
                self._turn = None
        if answer and (isinstance(end, Ended) or end.outcome == "stopped"):
            self._conversation.keep(typed, answer, turn.timing)
        self._said(turn.timing, end)

    def _streamed(self, turn: Turn) -> tuple[str, Ended | Stopped]:
        """The reply drawn as its events come: the live region until the answer, or until the reasoning when it shows
        in full, the `think` line as the answer starts, and the answer's text; the answer and the turn's end."""
        shown, answer = _Shown(full=self._think), list[str]()
        end: Ended | Stopped = Stopped("failed", "the stream ended before the reply did")
        self._pane.pending(shown.rows, shown.doing)
        try:  # why: the live region ends however the stream does
            for event in turn.events():
                match event:
                    case Waiting():
                        shown.waiting()
                    case Admitted(session_id=session, prompt_tokens=prompt):
                        with self._lock:
                            self._mine.add(session)
                        shown.admitted(prompt)
                    case Piece(reasoning=reasoning, content=content):
                        self._piece(shown, answer, reasoning, content, turn.timing)
                    case Ended() | Stopped():
                        end = event
        finally:
            self._pane.settle()
        written = "".join(answer) or ("".join(shown.reasoning) if self._think else "")
        if written and not written.endswith("\n"):
            self._pane.text("\n", dim=False)
        if shown.reasoning and not answer and not self._think:
            self._pane.show(*dim("think", thought(turn.timing)))
        return "".join(answer), end

    def _piece(self, shown: _Shown, answer: list[str], reasoning: str, content: str, timing: Timing) -> None:
        """One chunk's text drawn: reasoning into the live region, or in full and dim under `/think`, and the answer
        as plain text, the live region ended and the `think` line drawn as it starts."""
        if reasoning:
            if self._think and not shown.reasoning:
                self._pane.settle()
            shown.reasoning.append(reasoning)
            if self._think:
                self._pane.text(reasoning, dim=True)
        if not content:
            return
        if not answer:
            self._pane.settle()
            if shown.reasoning:
                end = "\n" if self._think and not "".join(shown.reasoning).endswith("\n") else ""
                hint = "" if self._think else "; /think shows them"
                self._pane.text(end, dim=False)
                self._pane.show(*dim("think", f"{thought(timing)}{hint}"))
        answer.append(content)
        self._pane.text(content, dim=False)

    def _said(self, timing: Timing, end: Ended | Stopped) -> None:
        """The reply's line in the log and under it (`_say`): its numbers once it ended, and why its limit cut it, or
        why it stopped short, with the fix for a conversation the context can't hold."""
        if isinstance(end, Ended):
            said = numbers(timing, self._conversation.positions)
            self._say("reply", ", ".join(said), dim("", "   ".join(said)))
            if (cut := self._conversation.cut(end.finish, timing)) is not None:
                self._say("reply", cut, stop_line(cut))
            return
        count = sum(delivery.tokens for delivery in timing.deliveries)
        tokens = f"{count} token{'' if count == 1 else 's'}"
        code = f" ({end.code})" if end.code else ""
        logged = f"{end.outcome} after {tokens}{code}"
        if end.code == CONTEXT_TOO_LONG:
            refused = f"refused: the conversation doesn't fit {self._conversation.context}"
            self._say("reply", logged, stop_line(f"{refused}{code}; start a new one"), step_line("fix", "/new"))
        elif end.outcome == "stopped":
            self._say("reply", logged, stop_line(f"stopped: {end.reason} after {tokens}; the ring keeps serving"))
        else:
            self._say("reply", logged, stop_line(f"{end.outcome}: {end.reason}{code}; ask again"))


@contextlib.contextmanager
def opened(lines: Lines, terminal: Terminal, *, url: str, model: str, conversation: Conversation) -> Generator[None]:
    """The chat on `terminal` for the block, open while this process holds the terminal (`Chat.start`), and closed
    however the block ends, so the terminal's settings come back: a stop is held while the chat opens (`stops.held`),
    so none lands between the terminal read raw and its settings kept, and only noted while it closes
    (`stops.shielded`)."""
    chat = Chat(lines, terminal, url=url, model=model, conversation=conversation)
    try:  # why: the chat closes, and the terminal's settings come back, however the serving ends
        with stops.held():
            chat.start()
        yield
    finally:
        with stops.shielded():
            chat.close()
