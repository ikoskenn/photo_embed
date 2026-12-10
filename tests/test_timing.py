"""Server timing: spans per request, nested ones counted once."""
import contextvars
import time

from photo_embed import timing


def test_spans_outside_a_request_do_nothing():
    with timing.span("x"):
        pass                                   # no error, nothing kept


def test_nested_spans_add_up():
    def request():
        spans = timing.start()
        with timing.span("outer"):
            time.sleep(0.02)
            with timing.span("inner"):
                time.sleep(0.08)
        with timing.span("inner"):
            time.sleep(0.01)
        return spans

    spans = contextvars.copy_context().run(request)
    got = dict(timing.totals(spans))
    assert set(got) == {"outer", "inner"}
    assert got["outer"] >= 0.015 and got["inner"] >= 0.085
    assert got["outer"] < 0.08 < got["inner"]                                 # outer without inner
    h = timing.header(spans, 0.07)
    assert h.startswith("inner;dur=") and h.endswith("total;dur=70.0") and "outer;dur=" in h
