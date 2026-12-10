"""Where a request's time goes: named spans, sent back as a Server-Timing header (shown in the
browser's developer tools, Network → Timing) and written to the log for slow requests.

    with timing.span("probable"):
        ...

Outside a request (CLI, tests, background threads) spans cost next to nothing and are not kept.
"""

from __future__ import annotations

import contextvars
import re
import time
from contextlib import contextmanager

_spans: contextvars.ContextVar[list | None] = contextvars.ContextVar("timing_spans", default=None)
_inner: contextvars.ContextVar[list | None] = contextvars.ContextVar("timing_inner", default=None)

SLOW = 0.5   # seconds: requests at least this long are written to the log


def start() -> list:
    """Begin collecting for this request (the middleware calls this). Returns the list of
    (name, seconds) the request's spans add to."""
    spans: list = []
    _spans.set(spans)
    _inner.set([])
    return spans


@contextmanager
def span(name: str):
    """Time this block. A span inside another counts only for itself: the outer one gets its own
    time without it, so the times add up."""
    spans, stack = _spans.get(), _inner.get()
    if spans is None or stack is None:
        yield
        return
    stack.append(0.0)          # time spent in spans inside this one
    t = time.perf_counter()
    try:
        yield
    finally:
        took = time.perf_counter() - t
        inner = stack.pop()
        spans.append((name, took - inner))
        if stack:
            stack[-1] += took


def totals(spans: list) -> list[tuple[str, float]]:
    """Seconds per span name, in the order first seen (a name can occur several times)."""
    out: dict[str, float] = {}
    for name, sec in spans:
        out[name] = out.get(name, 0.0) + sec
    return list(out.items())


def header(spans: list, total: float) -> str:
    parts = [f"{re.sub(r'[^A-Za-z0-9_-]', '_', n)};dur={sec * 1000:.1f}" for n, sec in totals(spans)]
    return ", ".join(parts + [f"total;dur={total * 1000:.1f}"])


def summary(spans: list) -> str:
    return ", ".join(f"{n} {sec:.2f}s" for n, sec in totals(spans))
