"""A dependency-free progress indicator.

Writes to stderr so the summary on stdout stays pipeable. On a terminal it
redraws one line per task; when redirected it prints a single line per task on
completion, which keeps logs readable.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterable, Iterator
from types import TracebackType

BAR_WIDTH = 24
_FILLED = "█"
_EMPTY = "░"


def _elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m{secs:02d}s"


class Task:
    """One named unit of work. Use as a context manager, or call `close()`."""

    def __init__(self, reporter: "Progress", label: str, total: int | None) -> None:
        self._reporter = reporter
        self.label = label
        self.total = total if total and total > 0 else None
        self.done = 0
        self._started = time.perf_counter()
        self._last_draw = 0.0
        self._closed = False
        self._draw(force=True)

    def update(self, n: int = 1) -> None:
        self.done += n
        self._draw()

    def set(self, done: int) -> None:
        self.done = done
        self._draw()

    def _render(self) -> str:
        elapsed = _elapsed(time.perf_counter() - self._started)
        if self.total:
            frac = min(self.done / self.total, 1.0)
            filled = int(round(frac * BAR_WIDTH))
            bar = _FILLED * filled + _EMPTY * (BAR_WIDTH - filled)
            return (f"  {self.label:<26} {bar} {frac:>4.0%} "
                    f"{self.done:>7,}/{self.total:<7,} {elapsed:>6}")
        return f"  {self.label:<26} {self.done:>7,} {elapsed:>6}"

    def _draw(self, *, force: bool = False) -> None:
        if not self._reporter.enabled or not self._reporter.interactive:
            return
        now = time.perf_counter()
        if not force and now - self._last_draw < self._reporter.min_interval:
            return
        self._last_draw = now
        self._reporter.write("\r" + self._render().ljust(self._reporter.width)[:self._reporter.width])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if not self._reporter.enabled:
            return
        if self.total:
            self.done = max(self.done, self.total)
        if self._reporter.interactive:
            self._draw(force=True)
            self._reporter.write("\n")
        else:
            self._reporter.write(self._render() + "\n")
        self._reporter.flush()

    def __enter__(self) -> "Task":
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.close()


class _NullTask(Task):
    def __init__(self) -> None:  # noqa: D107 - deliberately skips Task.__init__
        self.label = ""
        self.total = None
        self.done = 0
        self._closed = True

    def update(self, n: int = 1) -> None:
        self.done += n

    def set(self, done: int) -> None:
        self.done = done

    def close(self) -> None:
        return


class Progress:
    """Creates tasks. `Progress(enabled=False)` makes every call a no-op."""

    def __init__(self, enabled: bool = True, stream=None, min_interval: float = 0.08) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.enabled = bool(enabled)
        self.min_interval = min_interval
        try:
            self.interactive = bool(self.stream.isatty())
        except (AttributeError, ValueError):
            self.interactive = False
        # A caller reading the pipe (e.g. a viewer) asks for the live redraws too.
        if os.environ.get("ALERTGRAPH_PROGRESS") == "live":
            self.interactive = True
        self.width = 100

    def write(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except (ValueError, OSError):  # stream closed underneath us
            self.enabled = False

    def flush(self) -> None:
        try:
            self.stream.flush()
        except (ValueError, OSError):
            pass

    def task(self, label: str, total: int | None = None) -> Task:
        if not self.enabled:
            return _NullTask()
        return Task(self, label, total)

    def iter(self, iterable: Iterable, label: str, total: int | None = None) -> Iterator:
        """Wrap an iterable, updating once per item."""
        if total is None:
            try:
                total = len(iterable)  # type: ignore[arg-type]
            except TypeError:
                total = None
        task = self.task(label, total)
        try:
            for item in iterable:
                yield item
                task.update()
        finally:
            task.close()

    def note(self, text: str) -> None:
        if self.enabled:
            self.write(f"  {text}\n")


def null_progress() -> Progress:
    return Progress(enabled=False)
