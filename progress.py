"""Progress reporting and cooperative Ctrl+C, for long native-code loops.

Deliberately dependency-free. tqdm would do this better, but this package
is a handful of modules with a scientific-python dependency set already,
and adding a runtime dependency to draw a bar is a poor trade.

Everything goes to **stderr**, so piping a command's stdout to a file or
another process stays clean.

Two rendering modes, chosen automatically:

* attached to a terminal -- an in-place bar redrawn on a carriage return,
  rate-limited to ~10 Hz so it costs nothing on fast loops;
* redirected (log file, CI, ``tee``) -- periodic one-line updates, because
  a few thousand carriage returns in a log file is unreadable.
"""
from __future__ import annotations

import os
import shutil
import signal
import sys
import threading
import time
from types import FrameType, TracebackType
from typing import Optional, TextIO, Type

__all__ = ["Progress", "Cancellable", "fmt_duration"]


def fmt_duration(seconds: float) -> str:
    """Compact duration: ``4.2s``, ``1m12s``, ``2h05m``."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


class Progress:
    """Progress bar / periodic reporter.

    Parameters
    ----------
    total:
        Expected number of steps. ``None`` or 0 gives a spinner-style
        counter with no percentage, which is the right behaviour when the
        count is only known once the work is done.
    label:
        Short prefix, e.g. ``"geometry"``.
    enabled:
        ``None`` (default) enables it whenever stderr is a TTY *or* the
        work is long enough to warrant log lines; pass a bool to force.
    """

    def __init__(
        self,
        total: Optional[int],
        label: str = "",
        stream: Optional[TextIO] = None,
        enabled: Optional[bool] = None,
        min_interval: float = 0.1,
        log_interval: float = 5.0,
    ) -> None:
        self.total = total or 0
        self.label = label
        self.stream = stream if stream is not None else sys.stderr
        self.min_interval = min_interval
        self.log_interval = log_interval
        self.n = 0
        self.start = time.monotonic()
        self._last_draw = 0.0
        self._dirty = False
        self._suffix = ""

        self.isatty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.enabled = self.isatty if enabled is None else bool(enabled)

    # -- lifecycle --------------------------------------------------------
    def __enter__(self) -> "Progress":
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self.close(interrupted=exc_type is not None)

    # -- reporting --------------------------------------------------------
    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def update(self, n: int = 1, suffix: str = "") -> None:
        self.n += n
        self._dirty = True
        now = time.monotonic()
        interval = self.min_interval if self.isatty else self.log_interval
        if now - self._last_draw < interval and self.n != self.total:
            return
        self._last_draw = now
        self._suffix = suffix
        self._draw(suffix)

    def note(self, message: str) -> None:
        """Print a standalone line without disturbing the bar."""
        if not self.enabled:
            return
        if self.isatty:
            self.stream.write("\r\x1b[K")
        self.stream.write(f"{message}\n")
        self.stream.flush()
        self._last_draw = 0.0

    def _render(self, suffix: str) -> str:
        elapsed = self.elapsed
        rate = self.n / elapsed if elapsed > 0 else 0.0
        parts = [self.label] if self.label else []

        if self.total:
            frac = min(self.n / self.total, 1.0)
            if self.isatty:
                width = max(shutil.get_terminal_size((80, 20)).columns, 40)
                bar_w = max(10, min(30, width - 60 - len(self.label) - len(suffix)))
                filled = int(bar_w * frac)
                parts.append(
                    "[" + "#" * filled + "-" * (bar_w - filled) + f"] {frac * 100:3.0f}%"
                )
            else:
                parts.append(f"{frac * 100:3.0f}%")
            parts.append(f"{self.n}/{self.total}")
            # ETA from the mean rate. Per-element cost in an IFC model is
            # wildly uneven (one swept solid can outweigh a hundred walls),
            # so this is indicative, not a promise.
            if 0 < frac < 1 and rate > 0:
                parts.append(f"eta {fmt_duration((self.total - self.n) / rate)}")
        else:
            parts.append(str(self.n))

        parts.append(fmt_duration(elapsed))
        if rate >= 1:
            parts.append(f"{rate:.0f}/s")
        elif rate > 0:
            parts.append(f"{1 / rate:.1f}s each")
        if suffix:
            parts.append(suffix)
        return "  ".join(parts)

    def _draw(self, suffix: str = "") -> None:
        if not self.enabled:
            return
        line = self._render(suffix)
        if self.isatty:
            self.stream.write("\r\x1b[K" + line)
        else:
            self.stream.write(line + "\n")
        self.stream.flush()

    def close(self, interrupted: bool = False) -> None:
        if not self.enabled or not self._dirty:
            return
        if self.isatty:
            self._draw(self._suffix)
            self.stream.write("\n")
        elif interrupted:
            self._draw(self._suffix)
        self.stream.flush()
        self._dirty = False


class Cancellable:
    """Make a native-code loop respond to Ctrl+C, at iteration boundaries.

    Why this is needed
    ------------------
    Python only runs signal handlers between bytecodes **in the main
    thread**. While execution is inside a long C-extension call it cannot,
    so the SIGINT sits pending until that call returns. IfcOpenShell's
    geometry iterator is exactly this shape: ``initialize()`` and
    ``next()`` block in OpenCASCADE, by default across every core, and a
    single awkward swept solid can hold the interpreter for a long time.
    The practical symptom is Ctrl+C doing nothing and the process needing
    ``kill``.

    This does not make the *current* element interruptible - nothing short
    of killing the thread can - but it does let the loop stop cleanly at
    the next boundary, keeping whatever has already been produced.

    Second Ctrl+C restores the default handler and re-raises, so an
    impatient user always retains the usual escape hatch. A third is the
    OS's problem.

        with Cancellable() as cancel:
            while True:
                do_one_item()
                if cancel.requested:
                    break
    """

    def __init__(self, on_request: Optional[callable] = None) -> None:
        self.requested = False
        self.on_request = on_request
        self._previous = None
        self._installed = False

    def __enter__(self) -> "Cancellable":
        # signal.signal() only works in the main thread of the main
        # interpreter; in a worker thread this degrades to a no-op rather
        # than raising.
        if threading.current_thread() is threading.main_thread():
            try:
                self._previous = signal.signal(signal.SIGINT, self._handle)
                self._installed = True
            except ValueError:  # pragma: no cover - not the main interpreter
                pass
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._installed:
            signal.signal(signal.SIGINT, self._previous or signal.default_int_handler)

    def _handle(self, signum: int, frame: Optional[FrameType]) -> None:
        if self.requested:
            # Already asked once and still here: give the user their
            # normal Ctrl+C back rather than trapping them.
            signal.signal(signal.SIGINT, self._previous or signal.default_int_handler)
            raise KeyboardInterrupt
        self.requested = True
        if self.on_request is not None:
            self.on_request()
