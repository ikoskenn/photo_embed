"""Can other photos from the same day tell where a WhatsApp image (no GPS) was taken?

    uv run python scripts/geo_eval.py review          # http://127.0.0.1:8790 (a sample is made on first run)
    uv run python scripts/geo_eval.py report

The sample: random photos without GPS whose date comes from the file name, on days when photos
with GPS exist. The guess is where the day's GPS photos were taken (the one closest to all others).
"One place" days have every GPS photo within 20 km of the guess; others are "several places".
You mark each guess right, wrong or can't tell; answers go to data/geo_eval/answers.json.
Reads the index read-only; never writes to the photo folders.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("PHOTO_EMBED_HOME", ROOT / "data"))
OUT = DATA / "geo_eval"
ONE_PLACE_KM = 20


def connect() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{DATA / 'index.sqlite'}?mode=ro", uri=True, check_same_thread=False)


def km(a, b) -> float:
    la1, lo1, la2, lo2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float(6371 * 2 * np.arcsin(np.sqrt(h)))


def town(place: str | None) -> str:
    from photo_embed.facets import town as t

    return t(place) or "?"


def make_sample(con, one: int, several: int, seed: int) -> list[dict]:
    located = defaultdict(list)  # day -> [(id, hash, lat, lon, place, taken)]
    for iid, h, t, lat, lon, place in con.execute(
            """SELECT id, content_hash, taken_at, lat, lon, place FROM images
               WHERE lat IS NOT NULL AND taken_at IS NOT NULL AND missing_since IS NULL"""):
        located[t[:10]].append((iid, h, lat, lon, place, t))
    by_day: dict[str, dict] = {}
    for day, ps in located.items():
        pts = np.radians(np.array([(p[2], p[3]) for p in ps]))
        if len(pts) > 300:
            pts_c = pts[np.random.default_rng(0).choice(len(pts), 300, replace=False)]
        else:
            pts_c = pts
        la, lo = pts_c[:, 0], pts_c[:, 1]
        h = (np.sin((la[:, None] - la[None]) / 2) ** 2
             + np.cos(la[:, None]) * np.cos(la[None]) * np.sin((lo[:, None] - lo[None]) / 2) ** 2)
        d = 6371 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
        centre = np.degrees(pts_c[int(d.sum(1).argmin())])
        best = min(ps, key=lambda p: km((p[2], p[3]), centre))
        spread = max(km(centre, (p[2], p[3])) for p in ps)
        by_day[day] = dict(kind="one" if spread <= ONE_PLACE_KM else "several", guess=town(best[4]), place=best[4],
                           spread_km=round(spread, 1), n_day=len(ps),
                           day_towns=Counter(town(p[4]) for p in ps).most_common(5),
                           day_photos=[p[0] for p in sorted(ps, key=lambda p: p[5])][:: max(1, len(ps) // 6)][:6])
    cands = {"one": [], "several": []}
    for iid, t, rel in con.execute(
            """SELECT id, taken_at, rel_path FROM images
               WHERE lat IS NULL AND taken_at IS NOT NULL AND date_source = 'filename' AND missing_since IS NULL"""):
        g = by_day.get(t[:10])
        if g:
            cands[g["kind"]].append(dict(id=iid, rel=rel, day=t[:10], **g))
    rnd = random.Random(seed)
    picked = rnd.sample(cands["one"], min(one, len(cands["one"]))) + \
        rnd.sample(cands["several"], min(several, len(cands["several"])))
    rnd.shuffle(picked)
    print(f"candidates: {len(cands['one'])} on one-place days, {len(cands['several'])} on several-place days; "
          f"sampled {len(picked)}")
    return picked


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Where was it taken?</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root { --bg:#f6f6f4; --panel:#fff; --text:#1d1d1b; --muted:#6b6b66; --line:#e2e1dc; --accent:#1f5fbf; --soft:#e6eefb;
         --ok:#2e7d32; --bad:#c62828; }
 @media (prefers-color-scheme: dark) { :root { --bg:#161615; --panel:#20201e; --text:#ececea; --muted:#9a9a94; --line:#34342f;
         --accent:#7aa7ff; --soft:#1f2a3d; --ok:#66bb6a; --bad:#ef5350; } }
 body { margin:0; font:14px/1.45 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
 header { position:sticky; top:0; background:var(--panel); border-bottom:1px solid var(--line); padding:10px 20px;
          display:flex; gap:14px; align-items:center; z-index:2; }
 header h1 { font-size:16px; margin:0; } header .sub { color:var(--muted); }
 main { max-width:1100px; margin:0 auto; padding:16px 20px 60px; }
 .intro { color:var(--muted); margin:0 0 14px; }
 .item { display:grid; grid-template-columns: 340px 1fr; gap:16px; background:var(--panel); border:1px solid var(--line);
         border-radius:10px; padding:12px; margin-bottom:12px; }
 .item.done { opacity:.6; } .item.done:hover { opacity:1; }
 .item > a img { width:340px; height:340px; object-fit:contain; background:var(--line); border-radius:6px; display:block; }
 .guess { font-size:18px; font-weight:600; margin:2px 0 4px; }
 .k { color:var(--muted); font-size:12px; }
 .acts { display:flex; gap:8px; flex-wrap:wrap; margin:10px 0 6px; }
 button { font:inherit; padding:7px 12px; border:1px solid var(--line); border-radius:8px; background:var(--panel);
          color:var(--text); cursor:pointer; }
 button.on[data-a=right] { background:var(--ok); border-color:var(--ok); color:#fff; }
 button.on[data-a=wrong] { background:var(--bad); border-color:var(--bad); color:#fff; }
 button.on[data-a=unsure] { background:var(--soft); border-color:var(--accent); }
 input[type=text] { font:inherit; padding:6px 8px; border:1px solid var(--line); border-radius:6px; background:var(--bg);
                    color:var(--text); width:280px; }
 details summary { cursor:pointer; color:var(--muted); font-size:13px; margin-top:6px; }
 .day { display:flex; gap:6px; flex-wrap:wrap; margin-top:6px; }
 .day img { width:96px; height:96px; object-fit:cover; border-radius:4px; }
</style></head><body>
<header><h1>Where was it taken?</h1><span class="sub" id="count"></span></header>
<main>
<p class="intro">Each photo has no GPS. The guess comes from your photos <i>with</i> GPS from the same day
(by the file name's date). Mark <b>Right</b> if the photo was taken in or near the guessed town (within ~20 km),
<b>Wrong</b> if somewhere else (type where, if you know), or <b>Can't tell</b>. Click a photo to open it full size.
Look at the photo first: the day's other photos are folded away so they don't sway you.</p>
<div id="list"></div></main>
<script>
const $ = s => document.querySelector(s);
let items = [], answers = {};
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function save(id) {
  await fetch("/api/answer", { method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ id, ...answers[id] }) });
  count();
}
function count() {
  const n = Object.values(answers).filter(a => a.answer).length;
  $("#count").textContent = `${n} / ${items.length} marked`;
}
function render() {
  $("#list").innerHTML = items.map(it => {
    const a = answers[it.id] || {};
    return `<div class="item${a.answer ? " done" : ""}" data-id="${it.id}">
      <a href="/photo/${it.id}" target="_blank"><img loading="lazy" src="/thumb/${it.id}" alt=""></a>
      <div><div class="k">${esc(it.day)} · ${esc(it.rel)}</div>
        <div class="guess">📍 ${esc(it.guess)}?</div>
        <div class="k">${it.kind === "one" ? `all ${it.n_day} GPS photo(s) that day within ${it.spread_km} km`
          : `GPS photos that day spread over ${it.spread_km} km: ${it.day_towns.map(([t, n]) => `${esc(t)} ${n}`).join(", ")}`}</div>
        <div class="acts">
          <button data-a="right" class="${a.answer === "right" ? "on" : ""}">✓ Right</button>
          <button data-a="wrong" class="${a.answer === "wrong" ? "on" : ""}">✗ Wrong</button>
          <button data-a="unsure" class="${a.answer === "unsure" ? "on" : ""}">Can't tell</button>
          <input type="text" placeholder="where, if wrong (optional)" value="${esc(a.note || "")}">
        </div>
        <details><summary>Your photos with GPS that day</summary><div class="day">${
          it.day_photos.map(p => `<a href="/photo/${p}" target="_blank"><img loading="lazy" src="/thumb/${p}" alt=""></a>`).join("")}</div></details>
      </div></div>`;
  }).join("");
  count();
}
$("#list").addEventListener("click", e => {
  const b = e.target.closest("button[data-a]"); if (!b) return;
  const id = +b.closest(".item").dataset.id;
  answers[id] = { ...(answers[id] || {}), answer: b.dataset.a };
  const item = b.closest(".item");
  item.querySelectorAll("button[data-a]").forEach(x => x.classList.toggle("on", x === b));
  item.classList.add("done");
  save(id);
});
$("#list").addEventListener("change", e => {
  if (e.target.type !== "text") return;
  const id = +e.target.closest(".item").dataset.id;
  answers[id] = { ...(answers[id] || {}), note: e.target.value };
  save(id);
});
fetch("/api/data").then(r => r.json()).then(d => { items = d.items; answers = d.answers; render(); });
</script></body></html>"""


def load_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def cmd_review(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    con = connect()
    sample_path = OUT / "sample.json"
    if not sample_path.exists() or args.new:
        sample_path.write_text(json.dumps(make_sample(con, args.one, args.several, args.seed), ensure_ascii=False, indent=1))
    items = json.loads(sample_path.read_text())
    answers_path = OUT / "answers.json"
    answers = {int(k): v for k, v in load_json(answers_path, {}).items()}

    def file_of(iid: int, thumb: bool) -> Path | None:
        row = con.execute("""SELECT r.path, i.rel_path, i.thumb FROM images i JOIN roots r ON r.id = i.root_id
                             WHERE i.id = ?""", (iid,)).fetchone()
        if not row:
            return None
        return DATA / row[2] if thumb and row[2] else Path(row[0]) / row[1]

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parts = self.path.strip("/").split("/")
            if self.path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/api/data":
                return self.send(200, json.dumps(dict(items=items, answers=answers)).encode(), "application/json")
            if len(parts) == 2 and parts[0] in ("thumb", "photo") and parts[1].isdigit():
                f = file_of(int(parts[1]), parts[0] == "thumb")
                if f and f.is_file():
                    ext = f.suffix.lower()
                    ctype = {".png": "image/png", ".webp": "image/webp", ".gif": "image/gif"}.get(ext, "image/jpeg")
                    return self.send(200, f.read_bytes(), ctype)
            self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/answer" or self.headers.get("Content-Type") != "application/json":
                return self.send(400, b"bad request", "text/plain")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            iid = int(body["id"])
            answers[iid] = {k: body[k] for k in ("answer", "note") if body.get(k) is not None}
            answers_path.write_text(json.dumps(answers, ensure_ascii=False, indent=1))
            self.send(200, b"{}", "application/json")

        def log_message(self, *a):
            pass

    print(f"{len(items)} photos to review: http://127.0.0.1:{args.port}  (Ctrl-C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


def cmd_report(args) -> None:
    items = load_json(OUT / "sample.json", [])
    answers = {int(k): v for k, v in load_json(OUT / "answers.json", {}).items()}
    for kind, label in (("one", "days at one place"), ("several", "days at several places")):
        got = Counter(answers.get(it["id"], {}).get("answer", "unmarked") for it in items if it["kind"] == kind)
        decided = got["right"] + got["wrong"]
        print(f"{label:24}: right {got['right']}, wrong {got['wrong']}, can't tell {got['unsure']}, "
              f"unmarked {got['unmarked']}" + (f"  ->  {got['right'] / decided:.0%} right of those decided" if decided else ""))
    notes = [(it["guess"], answers[it["id"]]["note"]) for it in items
             if answers.get(it["id"], {}).get("answer") == "wrong" and answers[it["id"]].get("note")]
    for guess, note in notes:
        print(f"  guessed {guess}, was: {note}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review", help="serve the review page")
    r.add_argument("--port", type=int, default=8790)
    r.add_argument("--one", type=int, default=40, help="photos from days at one place")
    r.add_argument("--several", type=int, default=10, help="photos from days at several places")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--new", action="store_true", help="draw a new sample (answers to old photos are kept)")
    r.set_defaults(func=cmd_review)
    sub.add_parser("report", help="how often the guesses were right").set_defaults(func=cmd_report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
