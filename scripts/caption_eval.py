"""Which local vision-language model writes the best captions for this library?

    uv run python scripts/caption_eval.py run         # sample photos, caption them with every model (resumable)
    uv run python scripts/caption_eval.py review      # http://127.0.0.1:8790: rate the captions
    uv run python scripts/caption_eval.py report

The sample mixes photos with named people, photos with text, photos from named events and random
ones. Each model is given what the index knows about the photo (people left to right, time, place,
event, text: see photo_embed.captions); one model also captions without that context, to show what
the context adds. On the review page the captions are shuffled and unlabelled; you mark each one
good, OK (right but vague or clumsy) or wrong (says something false). Answers go to
data/caption_eval/answers.json; `report` reveals which model wrote what.

Works on a copy of the index (data/caption_eval/index.sqlite); reads the photo folders only.
Models are downloaded from Hugging Face on first use (a few GB each); photos never leave the machine.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sqlite3
import statistics
import sys
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("PHOTO_EMBED_HOME", ROOT / "data"))
OUT = DATA / "caption_eval"

# (name, model, given context)
VARIANTS = [
    ("qwen3-vl-4b, no context", "mlx-community/Qwen3-VL-4B-Instruct-4bit", False),
    ("qwen3-vl-4b", "mlx-community/Qwen3-VL-4B-Instruct-4bit", True),
    ("qwen3-vl-8b", "mlx-community/Qwen3-VL-8B-Instruct-4bit", True),
    ("gemma-4-e4b", "mlx-community/gemma-4-e4b-it-4bit", True),
]


def load_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    tmp.replace(path)


def open_copy():
    """A Store on a copy of the index, made on first use (the live index is never written)."""
    from photo_embed.store import Store

    db = OUT / "index.sqlite"
    if not db.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        src = sqlite3.connect(f"file:{DATA / 'index.sqlite'}?mode=ro", uri=True)
        dst = sqlite3.connect(db)
        src.backup(dst)
        dst.close()
        src.close()
    return Store(db)


def make_sample(store, n: int, seed: int) -> list[dict]:
    from photo_embed import captions, events

    ev = events.compute(store)
    guesses = store.guessed_positions()
    rows = store.conn.execute(
        """SELECT i.id, i.content_hash, i.rel_path FROM images i JOIN roots r ON r.id = i.root_id
           WHERE i.missing_since IS NULL AND r.removed_at IS NULL AND i.content_hash IS NOT NULL""").fetchall()
    named = {h for (h,) in store.conn.execute("SELECT DISTINCT content_hash FROM faces WHERE status = 'named'")}
    texty = {i for i, ln in store.conn.execute("SELECT image_id, length(norm) FROM ocr") if ln >= 12}
    titled = {i for i, u in ev.event_of.items()
              if ev.by_id[u].title_from in ("user", "folder")
              or (ev.by_id[u].trip and ev.by_id[ev.by_id[u].trip].title_from in ("user", "folder"))}
    groups = {
        "people": [r for r in rows if r[1] in named],
        "text": [r for r in rows if r[0] in texty and r[1] not in named],
        "event": [r for r in rows if r[0] in titled and r[1] not in named],
        "random": rows,
    }
    share = {"people": 0.4, "text": 0.15, "event": 0.2, "random": 0.25}
    rnd = random.Random(seed)
    picked: dict[int, dict] = {}
    for g, cands in groups.items():
        want = round(n * share[g])
        for iid, h, rel in rnd.sample(cands, len(cands)):
            if want <= 0:
                break
            if iid in picked:
                continue
            path = store.original_path(iid)
            if not path or not os.path.exists(path):
                continue
            ctx = captions.context(store, iid, ev, guesses)
            picked[iid] = dict(id=iid, rel=rel, group=g, facts=ctx.facts(), prompt=captions.prompt(ctx),
                               plain=captions.prompt(None))
            want -= 1
    items = list(picked.values())
    rnd.shuffle(items)
    return items


def cmd_run(args) -> None:
    from photo_embed import captions

    store = open_copy()
    sample_path = OUT / "sample.json"
    if not sample_path.exists() or args.new:
        save_json(sample_path, make_sample(store, args.n, args.seed))
    items = load_json(sample_path, [])
    imgs = {}
    for it in items:
        imgs[it["id"]] = captions.load_image(store.original_path(it["id"]), OUT / "img" / f"{it['id']}.jpg")
    results = load_json(OUT / "results.json", {})
    for name, model_id, with_ctx in VARIANTS:
        if args.only and name not in args.only:
            continue
        done = results.setdefault(name, {})
        todo = [it for it in items if str(it["id"]) not in done]
        if not todo:
            continue
        print(f"{name}: loading {model_id}", flush=True)
        t0 = time.time()
        try:
            cap = captions.Captioner(model_id)
        except Exception as e:  # noqa: BLE001 - a model mlx-vlm can't run is skipped, not fatal
            print(f"  could not load: {e}", flush=True)
            continue
        print(f"  loaded in {time.time() - t0:.0f} s; {len(todo)} photos", flush=True)
        for k, it in enumerate(todo, 1):
            t = time.time()
            try:
                text = cap.caption(imgs[it["id"]], it["prompt"] if with_ctx else it["plain"])
            except Exception as e:  # noqa: BLE001
                text = f"(failed: {e})"
            done[str(it["id"])] = dict(text=text, seconds=round(time.time() - t, 2))
            save_json(OUT / "results.json", results)
            print(f"  {k}/{len(todo)} {done[str(it['id'])]['seconds']:.1f} s  {text[:100]}", flush=True)
        del cap
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:  # noqa: BLE001
            pass


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Rate the captions</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 :root { --bg:#f6f6f4; --panel:#fff; --text:#1d1d1b; --muted:#6b6b66; --line:#e2e1dc; --accent:#1f5fbf; --soft:#e6eefb;
         --ok:#2e7d32; --mid:#a86b00; --bad:#c62828; }
 @media (prefers-color-scheme: dark) { :root { --bg:#161615; --panel:#20201e; --text:#ececea; --muted:#9a9a94; --line:#34342f;
         --accent:#7aa7ff; --soft:#1f2a3d; --ok:#66bb6a; --mid:#e0a030; --bad:#ef5350; } }
 body { margin:0; font:14px/1.45 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); }
 header { position:sticky; top:0; background:var(--panel); border-bottom:1px solid var(--line); padding:10px 20px;
          display:flex; gap:14px; align-items:center; z-index:2; }
 header h1 { font-size:16px; margin:0; } header .sub { color:var(--muted); }
 main { max-width:1200px; margin:0 auto; padding:16px 20px 60px; }
 .intro { color:var(--muted); margin:0 0 14px; max-width:80ch; }
 .item { display:grid; grid-template-columns: 420px 1fr; gap:18px; background:var(--panel); border:1px solid var(--line);
         border-radius:10px; padding:12px; margin-bottom:12px; }
 .item.done { opacity:.65; } .item.done:hover { opacity:1; }
 .item > div:first-child img { width:420px; max-height:420px; object-fit:contain; background:var(--line); border-radius:6px; display:block; }
 .k { color:var(--muted); font-size:12px; }
 .facts { margin:6px 0 0; padding-left:18px; color:var(--muted); font-size:12px; }
 .cap { display:grid; grid-template-columns: 22px 1fr auto; gap:8px; align-items:start; padding:8px 0;
        border-top:1px solid var(--line); }
 .cap:first-of-type { border-top:0; }
 .cap .l { font-weight:600; color:var(--muted); }
 .acts { display:flex; gap:4px; }
 button { font:inherit; font-size:13px; padding:4px 9px; border:1px solid var(--line); border-radius:7px; background:var(--panel);
          color:var(--text); cursor:pointer; }
 button.on[data-a=good] { background:var(--ok); border-color:var(--ok); color:#fff; }
 button.on[data-a=ok] { background:var(--mid); border-color:var(--mid); color:#fff; }
 button.on[data-a=wrong] { background:var(--bad); border-color:var(--bad); color:#fff; }
 input[type=text] { font:inherit; padding:6px 8px; border:1px solid var(--line); border-radius:6px; background:var(--bg);
                    color:var(--text); width:100%; box-sizing:border-box; margin-top:8px; }
</style></head><body>
<header><h1>Rate the captions</h1><span class="sub" id="count"></span></header>
<main>
<p class="intro">Each photo has captions from different local models, shuffled and unlabelled. Mark each
<b>Good</b> (right and useful for finding the photo), <b>OK</b> (right, but vague, clumsy or missing the point) or
<b>Wrong</b> (says something false: a wrong name, activity, place or object). The models were told the facts listed
under the photo; one caption was written without them. Click a photo to see it larger.</p>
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
const complete = it => it.captions.every(c => (answers[it.id]?.marks || {})[c.key]);
function count() {
  $("#count").textContent = `${items.filter(complete).length} / ${items.length} photos rated`;
}
function render() {
  $("#list").innerHTML = items.map(it => {
    const a = answers[it.id] || {}, m = a.marks || {};
    return `<div class="item${complete(it) ? " done" : ""}" data-id="${it.id}">
      <div><a href="/img/${it.id}" target="_blank"><img loading="lazy" src="/img/${it.id}" alt=""></a>
        <div class="k">${esc(it.rel)}</div>
        ${it.facts.length ? `<ul class="facts">${it.facts.map(f => `<li>${esc(f)}</li>`).join("")}</ul>` : `<div class="k">(nothing known)</div>`}</div>
      <div>${it.captions.map((c, i) => `<div class="cap" data-key="${c.key}"><span class="l">${"ABCDEFGH"[i]}</span>
          <span>${esc(c.text)}</span>
          <span class="acts">${["good", "ok", "wrong"].map(v =>
            `<button data-a="${v}" class="${m[c.key] === v ? "on" : ""}">${{good: "Good", ok: "OK", wrong: "Wrong"}[v]}</button>`).join("")}</span></div>`).join("")}
        <input type="text" placeholder="note (optional): what was wrong or missing" value="${esc(a.note || "")}">
      </div></div>`;
  }).join("");
  count();
}
$("#list").addEventListener("click", e => {
  const b = e.target.closest("button[data-a]"); if (!b) return;
  const item = b.closest(".item"), id = +item.dataset.id, key = b.closest(".cap").dataset.key;
  const a = answers[id] = { ...(answers[id] || {}) };
  a.marks = { ...(a.marks || {}), [key]: b.dataset.a };
  b.parentElement.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
  item.classList.toggle("done", complete(items.find(x => x.id === id)));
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


def review_items() -> list[dict]:
    """The sample with its captions, shuffled per photo; a caption's key hides its model."""
    items = load_json(OUT / "sample.json", [])
    results = load_json(OUT / "results.json", {})
    out = []
    for it in items:
        caps = [dict(key=f"v{k}", text=results[name][str(it["id"])]["text"])
                for k, (name, _, _) in enumerate(VARIANTS) if str(it["id"]) in results.get(name, {})]
        if not caps:
            continue
        random.Random(it["id"]).shuffle(caps)
        out.append(dict(id=it["id"], rel=it["rel"], facts=it["facts"], captions=caps))
    return out


def cmd_review(args) -> None:
    items = review_items()
    answers_path = OUT / "answers.json"
    answers = {int(k): v for k, v in load_json(answers_path, {}).items()}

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
            if len(parts) == 2 and parts[0] == "img" and parts[1].isdigit():
                f = OUT / "img" / f"{int(parts[1])}.jpg"
                if f.is_file():
                    return self.send(200, f.read_bytes(), "image/jpeg")
            self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/answer" or self.headers.get("Content-Type") != "application/json":
                return self.send(400, b"bad request", "text/plain")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            iid = int(body["id"])
            answers[iid] = {k: body[k] for k in ("marks", "note") if body.get(k) is not None}
            save_json(answers_path, answers)
            self.send(200, b"{}", "application/json")

        def log_message(self, *a):
            pass

    print(f"{len(items)} photos to rate: http://127.0.0.1:{args.port}  (Ctrl-C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


def cmd_report(args) -> None:
    items = load_json(OUT / "sample.json", [])
    results = load_json(OUT / "results.json", {})
    answers = {int(k): v for k, v in load_json(OUT / "answers.json", {}).items()}
    print(f"{'':26} {'good':>5} {'ok':>5} {'wrong':>6} {'unrated':>8}   s/photo")
    for k, (name, _, _) in enumerate(VARIANTS):
        got = Counter((answers.get(it["id"], {}).get("marks") or {}).get(f"v{k}", "unrated")
                      for it in items if str(it["id"]) in results.get(name, {}))
        secs = [r["seconds"] for r in results.get(name, {}).values()]
        rated = got["good"] + got["ok"] + got["wrong"]
        pct = f"   {got['good'] / rated:.0%} good, {got['wrong'] / rated:.0%} wrong" if rated else ""
        print(f"{name:26} {got['good']:5} {got['ok']:5} {got['wrong']:6} {got['unrated']:8}   "
              f"{statistics.median(secs) if secs else 0:5.1f}{pct}")
    notes = [(it["rel"], answers[it["id"]]["note"]) for it in items if answers.get(it["id"], {}).get("note")]
    if notes:
        print("\nnotes:")
        for rel, note in notes:
            print(f"  {rel}: {note}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="sample photos and caption them with every model")
    r.add_argument("--n", type=int, default=40, help="photos in the sample")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--new", action="store_true", help="draw a new sample (captions of old photos are kept)")
    r.add_argument("--only", nargs="*", help="only these variants (names as in VARIANTS)")
    r.set_defaults(func=cmd_run)
    v = sub.add_parser("review", help="serve the rating page")
    v.add_argument("--port", type=int, default=8790)
    v.set_defaults(func=cmd_review)
    sub.add_parser("report", help="ratings per model").set_defaults(func=cmd_report)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
