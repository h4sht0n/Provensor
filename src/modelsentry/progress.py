"""Progress reporting.

Scanning code calls phase() and advance() as it reads. Those calls go to the FileProgress object
of the file being scanned, if any, which forwards a throttled fraction to a sink. In a parallel scan
the sink is a queue to the main process; there, a Display draws the progress bar.
"""

from __future__ import annotations

import contextvars
import shutil
import sys
import time

_CURRENT: contextvars.ContextVar = contextvars.ContextVar("modelsentry_progress", default=None)


class FileProgress:
    """Progress of one file. A scan has one or more phases (weight blocks, full-file pass, download)."""

    def __init__(self, emit, slot: int, interval: float = 0.2):
        self.emit, self.slot, self.interval = emit, slot, interval
        self.planned = 1
        self.done = 0
        self.name = ""
        self.total = 0
        self.cur = 0
        self.last = 0.0

    def phase(self, name: str, total: int, remaining_after: int = 0) -> None:
        if self.total:
            self.done += 1
        self.name, self.total, self.cur = name, max(int(total), 1), 0
        self.planned = max(self.planned, self.done + 1 + remaining_after)
        self._send(True)

    def advance(self, n: int) -> None:
        if self.total:
            self.cur += n
            self._send(False)

    def fraction(self) -> float:
        cur = min(1.0, self.cur / self.total) if self.total else 0.0
        return min(1.0, (self.done + cur) / self.planned)

    def _send(self, force: bool) -> None:
        now = time.monotonic()
        if force or now - self.last >= self.interval:
            self.last = now
            self.emit(self.slot, self.fraction(), self.name)


def activate(fp):
    return _CURRENT.set(fp)


def deactivate(token) -> None:
    _CURRENT.reset(token)


def phase(name: str, total: int, remaining_after: int = 0) -> None:
    fp = _CURRENT.get()
    if fp is not None:
        fp.phase(name, total, remaining_after)


def advance(n: int) -> None:
    fp = _CURRENT.get()
    if fp is not None:
        fp.advance(n)


def flush() -> None:
    fp = _CURRENT.get()
    if fp is not None:
        fp._send(True)


class NullSink:
    def begin(self, items):
        pass

    def start(self, slot):
        pass

    def update(self, slot, frac, name):
        pass

    def finish(self, slot, verdict):
        pass

    def end(self):
        pass


def _hsize(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _htime(s: float) -> str:
    s = int(s)
    if s >= 3600:
        return f"{s // 3600}h {s % 3600 // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s}s"


class Display:
    """Draws overall and per-file progress on a terminal, or prints one line per finished file
    when the output is not a terminal (logs, CI)."""

    OVERHEAD = 256 * 1024  # weight of a file beyond its size, so many small files still move the bar

    def __init__(self, stream=None, title: str = "Scanning", tty: bool | None = None):
        self.stream = stream or sys.stderr
        self.tty = self.stream.isatty() if tty is None else tty
        self.title = title
        enc = (getattr(self.stream, "encoding", "") or "").lower()
        self.full, self.empty, self.arrow = ("█", "░", "▸") if "utf" in enc else ("#", "-", ">")
        self.items: list = []
        self.active: dict = {}
        self.finished: set = set()
        self.done_weight = 0
        self.done_bytes = 0
        self.tally: dict = {}
        self.lines = 0
        self.last = 0.0
        self.t0 = time.monotonic()

    # -- sink interface
    def begin(self, items) -> None:
        self.items = [(label, max(int(size or 0), 0)) for label, size in items]
        self.total_weight = sum(s + self.OVERHEAD for _, s in self.items) or 1
        self.total_bytes = sum(s for _, s in self.items)
        self.t0 = time.monotonic()
        self._render(True)

    def start(self, slot: int) -> None:
        if slot not in self.finished and slot not in self.active:
            self.active[slot] = [0.0, "starting"]
            self._render(False)

    def update(self, slot: int, frac: float, name: str) -> None:
        a = self.active.get(slot)
        if a is not None:
            a[0] = max(a[0], frac)  # never move backwards when a new phase is added
            a[1] = name
            self._render(False)

    def finish(self, slot: int, verdict) -> None:
        if slot in self.finished:
            return
        self.active.pop(slot, None)
        self.finished.add(slot)
        label, size = self.items[slot]
        self.done_weight += size + self.OVERHEAD
        self.done_bytes += size
        if verdict:
            self.tally[verdict] = self.tally.get(verdict, 0) + 1
        if not self.tty:
            if verdict:
                self.stream.write(f"[{len(self.finished)}/{len(self.items)}] {verdict:<11} {label}\n")
                self.stream.flush()
        else:
            self._render(True)

    def end(self) -> None:
        if self.tty and self.lines:
            self._clear()
            self.stream.flush()

    # -- drawing
    def _bar(self, frac: float, width: int) -> str:
        n = int(round(max(0.0, min(1.0, frac)) * width))
        return self.full * n + self.empty * (width - n)

    def _overall(self) -> tuple:
        w = self.done_weight
        b = self.done_bytes
        for slot, (frac, _) in self.active.items():
            size = self.items[slot][1]
            w += (size + self.OVERHEAD) * frac
            b += size * frac
        return min(1.0, w / self.total_weight), b

    def text(self) -> list:
        frac, nbytes = self._overall()
        elapsed = time.monotonic() - self.t0
        rate = nbytes / elapsed if elapsed > 0.5 else 0
        eta = elapsed * (1 - frac) / frac if frac > 0.02 and elapsed > 2 else None
        n = len(self.items)
        done = len(self.finished)
        waiting = n - done - len(self.active)
        lines = [
            f"{self.title}  {self._bar(frac, 30)} {frac * 100:3.0f}%  "
            f"{_hsize(nbytes)} of {_hsize(self.total_bytes)}"
            + (f"  {_hsize(rate)}/s" if rate else "") + (f"  ETA {_htime(eta)}" if eta is not None else "")
            + f"  elapsed {_htime(elapsed)}",
            f"Files     {done} of {n} done, {len(self.active)} in progress, {waiting} remaining"
            + ("" if not self.tally else "   |   " + "  ".join(
                f"{k} {v}" for k, v in sorted(self.tally.items(), key=lambda kv: -_RANK.get(kv[0], 0)))),
        ]
        for slot in sorted(self.active):
            frac_f, name = self.active[slot]
            label, size = self.items[slot]
            lines.append(f"  {self.arrow} {self._bar(frac_f, 12)} {frac_f * 100:3.0f}%  {name:<15} "
                         f"{_hsize(size):>9}  {label}")
        return lines

    def _clear(self) -> None:
        out = []
        if self.lines > 1:
            out.append(f"\033[{self.lines - 1}A")
        out.append("\r")
        for i in range(self.lines):
            out.append("\033[2K")
            if i < self.lines - 1:
                out.append("\n")
        if self.lines > 1:
            out.append(f"\033[{self.lines - 1}A")
        out.append("\r")
        self.stream.write("".join(out))
        self.lines = 0

    def _render(self, force: bool) -> None:
        if not self.tty:
            return
        now = time.monotonic()
        if not force and now - self.last < 0.1:
            return
        self.last = now
        width = max(40, shutil.get_terminal_size((100, 20)).columns) - 1
        lines = [ln if len(ln) <= width else ln[: width - 1] + "…" for ln in self.text()]
        self._clear()
        self.stream.write("\n".join(lines))
        self.stream.flush()
        self.lines = len(lines)


_RANK = {"PASS": 0, "INCOMPLETE": 1, "UNSUPPORTED": 2, "ERROR": 3, "REVIEW": 4, "UNSAFE": 5}
