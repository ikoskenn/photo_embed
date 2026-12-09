"""Render search results as a local HTML contact sheet."""

from __future__ import annotations

import html
from pathlib import Path

from .store import Hit


def write_html(hits: list[Hit], title: str, out: Path, query_image: str | None = None) -> Path:
    def uri(p: str | None) -> str:
        return Path(p).resolve().as_uri() if p else ""

    cards = []
    for rank, h in enumerate(hits, 1):
        name = html.escape(Path(h.path).name)
        when = html.escape(h.taken_at or "")
        text = f'<br><mark>{html.escape(h.text)}</mark>' if h.text else ""
        cards.append(
            f'<a class="card" href="{uri(h.path)}" title="{html.escape(h.path)}">'
            f'<img loading="lazy" src="{uri(h.thumb or h.path)}">'
            f'<div class="meta"><b>#{rank}</b> {h.score:.3f}<br>{name}<br><span>{when}</span>{text}</div></a>'
        )
    query_block = ""
    if query_image:
        query_block = (f'<div class="query"><img src="{uri(query_image)}">'
                       f'<div>{html.escape(query_image)}</div></div>')
    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
 body {{ font: 14px system-ui, sans-serif; margin: 24px; background: #fafafa; color: #222; }}
 h1 {{ font-size: 20px; font-weight: 600; }}
 .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }}
 .card {{ background: #fff; border: 1px solid #e3e3e3; border-radius: 8px; overflow: hidden;
          text-decoration: none; color: inherit; }}
 .card img {{ width: 100%; aspect-ratio: 1; object-fit: cover; display: block; }}
 .meta {{ padding: 6px 8px; font-size: 12px; line-height: 1.4; word-break: break-all; }}
 .meta span {{ color: #777; }}
 .meta mark {{ background: #fff3b0; padding: 0 3px; border-radius: 3px; }}
 .query {{ margin-bottom: 16px; }} .query img {{ max-height: 220px; border-radius: 8px; }}
</style></head><body>
<h1>{html.escape(title)}</h1>{query_block}
<div class="grid">{''.join(cards)}</div>
</body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
