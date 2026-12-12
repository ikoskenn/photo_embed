"""photo-embed: semantic + text search for a photo library.

Typical use:
  photo-embed roots add /nas/shared/photo        # register a library folder
  photo-embed index                              # scan all roots and index new photos
  photo-embed serve                              # web UI on http://127.0.0.1:8765
  photo-embed service install                    # run the server in the background, started at login
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

from .store import Hit, NeedsMigration, Store


def default_data_dir() -> Path:
    """$PHOTO_EMBED_HOME, else ./data when it holds an index (a source checkout), else the
    user's data folder (an installed copy)."""
    if os.environ.get("PHOTO_EMBED_HOME"):
        return Path(os.environ["PHOTO_EMBED_HOME"])
    if Path("data", "index.sqlite").exists():
        return Path("data")
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "photo-embed"
    if sys.platform.startswith("win"):
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "photo-embed"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "photo-embed"


def data_dir(args) -> Path:
    return Path(args.data or default_data_dir()).expanduser().resolve()


def open_store(args) -> Store:
    try:
        return Store(data_dir(args) / "index.sqlite")
    except NeedsMigration as e:
        sys.exit(str(e))


def make_embedder(args):
    from .embedder import Embedder

    t0 = time.time()
    emb = Embedder(args.model, args.pretrained, args.device)
    print(f"model {emb.key} on {emb.device} (loaded in {time.time() - t0:.1f}s)", file=sys.stderr)
    return emb


def fmt_time(ts: float | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "never"


# ---- roots --------------------------------------------------------------------

def cmd_roots(args) -> None:
    from .library import check_new_path, check_online, default_root_name
    from .store import PURGE_DAYS

    store = open_store(args)
    action = args.action or "list"

    def need(name: str):
        r = store.root(name)
        if r is None:
            sys.exit(f"no root named {name} (see `photo-embed roots`)")
        return r

    if action == "list":
        roots = store.roots(include_removed=True)
        counts = store.root_counts()
        if not roots:
            print("no library roots yet: photo-embed roots add /path/to/photos")
        for r in roots:
            files = f"{r.last_scan_files} files" if r.last_scan_files is not None else "not scanned"
            detail = f" ({r.status_detail})" if r.status_detail else ""
            state = r.status
            if r.removed_at:
                days = max(0, PURGE_DAYS - (time.time() - r.removed_at) / 86400)
                state, detail = "REMOVED", f" (restorable for {days:.0f} more days: roots restore {r.name})"
            elif r.paused:
                state = "paused"
            print(f"{r.name:16s} {state:8s} {files:>12s}  last scan {fmt_time(r.last_scan_at)}  "
                  f"{r.path}{detail}")
            elsewhere = counts.get(r.id, {}).get("elsewhere", 0)
            if r.backup or elsewhere:
                print(f"{'':16s} " + "; ".join(
                    (["backup: its copies give way to the same photos in other folders"] if r.backup else [])
                    + ([f"{elsewhere} photos also in other folders"] if elsewhere else [])))
            if r.skip_list:
                print(f"{'':16s} skipping: {', '.join(r.skip_list)}")
    elif action == "add":
        path = os.path.abspath(os.path.expanduser(args.path))
        chk = check_new_path(store, path, str(data_dir(args)))
        if not chk["ok"]:
            offline_only = chk["error"].startswith("folder not found") or chk["error"].startswith("cannot read")
            if not (args.force and offline_only):
                sys.exit(f"{path}: {chk['error']}" + (" (use --force to add it anyway)" if offline_only else ""))
        ok, detail = check_online(path)
        if not ok and not args.force:
            sys.exit(f"{path}: {detail} (use --force to add it anyway)")
        try:
            root = store.add_root(args.name or default_root_name(store, path), path,
                                  skip_dirs="\n".join(args.skip or []))
        except ValueError as e:
            sys.exit(str(e))
        print(f"added root {root.name} -> {root.path}; run `photo-embed index` to index it")
    elif action == "move":
        r = need(args.name)
        path = os.path.abspath(os.path.expanduser(args.path))
        chk = check_new_path(store, path, str(data_dir(args)), editing=r)
        if not chk["ok"] and not chk["error"].startswith("folder not found"):
            sys.exit(f"{path}: {chk['error']}")
        store.update_root(r.id, path=path)
        print(f"root {args.name} now points to {path}; the next scan re-checks files (no re-embedding)")
    elif action == "rename":
        try:
            store.update_root(need(args.name).id, name=args.new_name)
        except ValueError as e:
            sys.exit(str(e))
        print(f"renamed {args.name} -> {args.new_name}")
    elif action in ("pause", "resume"):
        store.update_root(need(args.name).id, paused=action == "pause")
        print(f"{args.name}: {'paused (not scanned or indexed; photos stay searchable)' if action == 'pause' else 'resumed'}")
    elif action == "backup":
        r = need(args.name)
        store.update_root(r.id, backup=args.state == "on")
        print(f"{args.name}: " + ("a backup: photos also in other folders are shown from there"
                                  if args.state == "on" else "not a backup"))
    elif action == "skip":
        r = need(args.name)
        store.update_root(r.id, skip_dirs="\n".join(args.folders))
        print(f"{args.name}: skipping {', '.join(args.folders) or 'nothing'}; the next scan applies it "
              f"(photos in skipped folders are hidden as missing)")
    elif action == "remove":
        r = need(args.name)
        n = len(store.root_files(r.id, "", None))
        if args.now:
            if not args.yes:
                sys.exit(f"this permanently deletes the index data of {n} images of root {args.name} "
                         f"(photos on disk are not touched). Repeat with --yes to confirm.")
            store.remove_root(r.name)
            print(f"removed root {args.name} and {n} indexed images")
        else:
            store.soft_remove_root(r.id)
            print(f"removed root {args.name}: its {n} photos are hidden. The index data is kept for "
                  f"{PURGE_DAYS} days: `photo-embed roots restore {args.name}` brings it back.")
    elif action == "restore":
        r = need(args.name)
        if r.removed_at is None:
            sys.exit(f"{args.name} is not removed")
        chk = check_new_path(store, r.path, str(data_dir(args)), editing=r)
        if not chk["ok"] and not chk["error"].startswith("folder not found"):
            sys.exit(f"can't restore: {chk['error']}")
        store.restore_root(r.id)
        print(f"restored {args.name}")


# ---- scanning & indexing --------------------------------------------------------

def scan_roots(store: Store, names: list[str] | None, model: str, ocr_engine: str | None,
               exclude: str | None) -> list:
    from .library import scan_root

    roots = [store.root(n) for n in names] if names else [r for r in store.roots() if r.active]
    if None in roots:
        sys.exit("unknown root name (see `photo-embed roots`)")
    if any(r.removed_at for r in roots):
        sys.exit("that root is removed (see `photo-embed roots`)")
    results = []
    for root in roots:
        r = scan_root(store, root, model, ocr_engine, exclude=exclude)
        results.append(r)
        if r.online:
            extra = "".join([f", {r.missing} missing" if r.missing else "",
                             f", {r.returned} back" if r.returned else ""])
            print(f"{r.root}: {r.files} files, {r.queued} queued{extra} ({r.seconds:.1f}s)", file=sys.stderr)
        else:
            print(f"{r.root}: OFFLINE - {r.detail}", file=sys.stderr)
    return results


def ocr_engine_for(args) -> str | None:
    from . import ocr

    if getattr(args, "no_ocr", False):
        return None
    if not ocr.available():
        print("OCR not available (on Linux/Windows it needs the rapidocr and onnxruntime packages); "
              "indexing embeddings only", file=sys.stderr)
        return None
    return ocr.engine()


def model_key(args) -> str:
    return f"{args.model}/{args.pretrained}"


def cmd_scan(args) -> None:
    store = open_store(args)
    scan_roots(store, args.roots, model_key(args), ocr_engine_for(args), str(data_dir(args)))
    print(f"queue: {store.job_counts()}", file=sys.stderr)


def cmd_index(args) -> None:
    from tqdm import tqdm

    from .indexer import Indexer, IndexerLock
    from .library import check_online, default_root_name

    store = open_store(args)
    names = list(args.roots or [])
    if args.folder:  # convenience: index a folder, registering it as a root if needed
        path = os.path.abspath(os.path.expanduser(args.folder))
        found = next((r for r in store.roots() if r.path == path), None)
        if found is None:
            ok, detail = check_online(path)
            if not ok:
                sys.exit(f"{path}: {detail}")
            found = store.add_root(default_root_name(store, path), path)
            print(f"registered new root {found.name} -> {path}", file=sys.stderr)
        names.append(found.name)
    if not store.roots():
        sys.exit("no library roots yet: photo-embed roots add /path/to/photos")

    ocr_engine = ocr_engine_for(args)
    scan_roots(store, names or None, model_key(args), ocr_engine, str(data_dir(args)))
    pending = store.job_counts().get("pending", 0)
    if not pending:
        print("nothing to index", file=sys.stderr)
        run_meta_passes(store, args)
        return

    lock = IndexerLock(data_dir(args))
    if not lock.acquire():
        print(f"another indexer (the server?) is running; it will process the {pending} queued files",
              file=sys.stderr)
        return
    try:
        store.requeue_running()
        emb = make_embedder(args)
        indexer = Indexer(emb, use_ocr=ocr_engine is not None, workers=args.workers, batch=args.batch)
        bar = tqdm(total=pending, unit="img")
        last = [0]

        def progress(s):
            bar.update(s.done + s.failed - last[0])
            last[0] = s.done + s.failed

        stats = indexer.run(store, on_batch=progress)
        bar.close()
    finally:
        lock.release()
    rate = f" ({stats.done / stats.seconds:.1f} files/s)" if stats.done and stats.seconds else ""
    print(f"done {stats.done}, failed {stats.failed}: embedded {stats.embedded}, OCR {stats.ocrd}, "
          f"reused {stats.reused} in {stats.seconds:.1f}s{rate}", file=sys.stderr)
    for err in stats.errors[:5]:
        print(f"  {err}", file=sys.stderr)
    run_meta_passes(store, args)


def run_meta_passes(store: Store, args) -> None:
    """Camera/GPS metadata for photos indexed before it was read, then place names."""
    from tqdm import tqdm

    from .metadata import assign_places, backfill_meta

    todo = store.stats()["meta_pending"]
    if todo:
        bar = tqdm(total=todo, unit="img", desc="metadata")
        last = [0]

        def progress(n):
            bar.update(n - last[0])
            last[0] = n

        backfill_meta(store, on_progress=progress)
        bar.close()
    try:
        n = assign_places(store, data_dir(args))
        if n:
            print(f"place names for {n} photos", file=sys.stderr)
    except Exception as e:
        print(f"place names skipped: {e}", file=sys.stderr)


def cmd_meta(args) -> None:
    store = open_store(args)
    run_meta_passes(store, args)
    s = store.stats()
    print(f"{s['with_gps']} of {s['images']} photos have a GPS position")
    for camera, n in store.cameras()[:args.cameras]:
        print(f"  {n:6d}  {camera}")


def cmd_prune(args) -> None:
    store = open_store(args)
    root = store.root(args.root) if args.root else None
    if args.root and root is None:
        sys.exit(f"no root named {args.root}")
    rows = store.missing_images(root.id if root else None, older_than=args.days * 86400)
    if not rows:
        print("nothing to prune")
        return
    for _, name, rel in rows[:10]:
        print(f"  {name}/{rel}")
    if len(rows) > 10:
        print(f"  ... and {len(rows) - 10} more")
    if not args.yes:
        print(f"{len(rows)} images are missing from disk (for >= {args.days} days). "
              f"Repeat with --yes to remove them from the index.")
        return
    store.delete_images([r[0] for r in rows])
    store.commit()
    print(f"removed {len(rows)} images from the index")


# ---- search -------------------------------------------------------------------

def show(hits: list[Hit], args, title: str, query_image: str | None = None) -> None:
    if not hits:
        print("no results (is the index empty, or built with a different model?)")
        return
    for rank, h in enumerate(hits, 1):
        when = f"  [{h.taken_at}]" if h.taken_at else ""
        text = f"  «{h.text[:80]}»" if h.text else ""
        far = f"  {h.km:g} km" if h.km is not None and not h.why else ""
        if h.why:  # hints replace the text snippet
            icons = {"text": "🔤", "tag": "🏷", "folder": "📁", "place": "📍", "visual": "👁"}
            text = "  " + "  ".join(f"{icons.get(w['kind'], '')} {w['text']}" for w in h.why)
        print(f"{rank:3d}  {h.score:.4f}  {h.path}{when}{far}{text}")
    if args.open or args.html:
        from .report import write_html

        out = Path(args.html) if args.html else data_dir(args) / "results.html"
        write_html(hits, title, out, query_image)
        print(f"\nresults page: {out.resolve()}", file=sys.stderr)
        if args.open and sys.platform == "darwin":
            subprocess.run(["open", str(out)], check=False)


def run_text_query(store, emb, args, query: str, lang: str | None = None, text_only: bool = False) -> None:
    from .search import run_search

    res = run_search(store, emb, query, args.k, lang=lang, text_only=text_only,
                     use_dates=not getattr(args, "no_dates", False), template=getattr(args, "template", None))
    if res.date_label:
        undated = f"; {res.undated_excluded} undated photos not included" if res.undated_excluded else ""
        print(f"(dates: {res.date_label}{undated})", file=sys.stderr)
    if res.semantic_text and res.semantic_text != query:
        print(f"(searching for: {res.semantic_text!r})", file=sys.stderr)
    if res.note:
        print(f"({res.note})", file=sys.stderr)
    if res.hidden:
        names = ", ".join(Path(h.path).name for h in res.hidden[:10])
        more = f" and {res.hidden_total - 10} more" if res.hidden_total > 10 else ""
        print(f"(hidden by NOT: {names}{more})", file=sys.stderr)
    show(res.hits, args, f"“{query}”" + (f" · {res.date_label}" if res.date_label else ""))


def cmd_search(args) -> None:
    query = " ".join(args.query)
    store = open_store(args)
    if args.explain:
        import json

        from .interpret import interpret
        from .query import to_json

        q = interpret(query, store, lang=args.translate or "auto", text_only=args.text_only,
                      use_dates=not args.no_dates)
        print(json.dumps(to_json(q), ensure_ascii=False, indent=2))
        return
    emb = make_embedder(args)
    run_text_query(store, emb, args, query, lang=args.translate or "auto", text_only=args.text_only)


def similar_to(store, emb, args, image: str) -> None:
    from .images import open_rgb

    path = os.path.abspath(os.path.expanduser(image))
    image_id = store.image_id_for_path(path)
    qvec = store.embedding_for_image(image_id, emb.key) if image_id else None
    if qvec is None:  # not in the index: embed it on the fly
        if not os.path.isfile(path):
            sys.exit(f"no such file: {path}")
        rgb, _ = open_rgb(Path(path))
        qvec = emb.embed_tensors([emb.preprocess(rgb)])[0]
    hits = store.search(qvec, emb.key, args.k, exclude_id=image_id)
    show(hits, args, f"Similar to {os.path.basename(path)}", query_image=path)


def cmd_similar(args) -> None:
    store = open_store(args)
    similar_to(store, make_embedder(args), args, args.image)


REPL_HELP = """\
  <text>             search (language detected: English, Finnish, Swedish); numbers like "FIN 2748" and "quoted text"
                     must match OCR text, tags or folder names; dates like
                     "last October", "summer 2025", "kesällä 2025" filter by date
  fi: <text>         translate Finnish -> English, then search
  sv: <text>         translate Swedish -> English, then search
  raw: <text>        search the text as-is, as English (e.g. to test untranslated Finnish)
  text: <words>      only photos whose OCR text or tags contain all the words
  ocr: <image path>  show the text OCR found in an image
  sim: <image path>  find similar images
  k <n>              change number of results (now {k})
  open on|off        write + open HTML contact sheet for every query (now {open})
  quit"""


def cmd_repl(args) -> None:
    """Interactive search: loads the model once, then answers queries quickly."""
    store = open_store(args)
    emb = make_embedder(args)
    args.html = None
    print("type a query, or 'help'")
    while True:
        try:
            line = input("search> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        cmd, _, rest = line.partition(":")
        cmd, rest = cmd.strip().lower(), rest.strip()
        try:
            if line in ("quit", "exit", "q"):
                break
            if line == "help":
                print(REPL_HELP.format(k=args.k, open="on" if args.open else "off"))
            elif line.startswith("k "):
                args.k = int(line.split()[1])
            elif line.startswith("open "):
                args.open = line.split()[1] == "on"
            elif rest and cmd == "sim":
                similar_to(store, emb, args, rest)
            elif rest and cmd == "ocr":
                print_ocr(store, rest)
            elif rest and cmd == "text":
                run_text_query(store, emb, args, rest, text_only=True)
            elif rest and cmd in ("fi", "sv"):
                run_text_query(store, emb, args, rest, lang=cmd)
            elif rest and cmd == "raw":
                run_text_query(store, emb, args, rest, lang="en")
            else:
                run_text_query(store, emb, args, line, lang="auto")
        except SystemExit as e:
            print(f"error: {e}")
        except Exception as e:
            print(f"error: {type(e).__name__}: {e}")


def print_ocr(store, image: str) -> None:
    path = os.path.abspath(os.path.expanduser(image))
    image_id = store.image_id_for_path(path)
    found = store.ocr_lines(image_id) if image_id else None
    if found is None:
        print(f"no OCR stored for {path} (not indexed, or indexed with --no-ocr)")
        return
    engine, lines = found
    print(f"{path}  [{engine}]")
    if not lines:
        print("  (no text found)")
    for text, conf, _ in lines:
        print(f"  {conf:.2f}  {text}")


def cmd_text(args) -> None:
    print_ocr(open_store(args), args.image)


def cmd_faces(args) -> None:
    from .faces import MODEL, FaceModel, available, delete_crops, install_hint, scan_faces

    store = open_store(args)
    if args.action in ("export", "shared", "unshare") or (
            args.action == "import" and args.source and Path(args.source).expanduser().is_file()
            and (zipfile.is_zipfile(Path(args.source).expanduser()) or is_encrypted(Path(args.source).expanduser()))):
        share_command(store, args)
        return
    if args.action == "import":
        from .face_import import describe, import_faces

        if not args.source:
            raise SystemExit("give the other index: photo-embed faces import PATH/index.sqlite [--dry-run], "
                             "or a bundle a family member shared: photo-embed faces import FILE.pe-share.zip")
        src = Path(args.source).expanduser()
        if src.is_dir():
            src = src / "index.sqlite"
        if src.resolve() == store.db_path.resolve():
            raise SystemExit("that is this index")
        try:
            stats = import_faces(store, src, dry_run=args.dry_run)
        except (FileNotFoundError, ValueError) as e:
            raise SystemExit(f"cannot import from {src}: {e}")
        print(describe(stats, args.dry_run))
        return
    if args.action == "on":
        if not available():
            raise SystemExit(install_hint())
        store.set_faces_enabled(True)
        print("faces: on. The server looks for faces in the background (all photos once; new ones after "
              "indexing).\nModel: InsightFace buffalo_l, downloaded on first use (~280 MB). Its pretrained models "
              "are for non-commercial use only. Face data stays on this computer.")
    elif args.action == "off":
        store.set_faces_enabled(False)
        print("faces: off (what was found is kept; `photo-embed faces forget --yes` deletes it)")
    elif args.action == "forget":
        if not args.yes:
            raise SystemExit("this deletes all face data; add --yes to confirm")
        store.set_faces_enabled(False)
        ids = store.delete_faces()
        delete_crops(data_dir(args), ids)
        print(f"faces: off; {len(ids)} faces deleted")
    elif args.action == "scan":  # in the foreground, e.g. without the server
        if not available():
            raise SystemExit(install_hint())
        from tqdm import tqdm

        from .indexer import IndexerLock

        lock = IndexerLock(data_dir(args))
        if not lock.acquire():
            raise SystemExit("the server (or another indexer) is running: it looks for faces itself")
        try:
            total = store.face_stats(MODEL)["pending"]
            bar = tqdm(total=total, unit="photo")
            last = [0]

            def progress(n, found):
                bar.update(n - last[0])
                last[0] = n
                bar.set_postfix(faces=found)

            scan_faces(store, data_dir(args), FaceModel(), on_progress=progress)
            bar.close()
        finally:
            lock.release()
    st = store.face_stats(MODEL)
    print(f"faces {'on' if store.faces_enabled() else 'off'}: {st['faces']} faces in {st['with_faces']} of "
          f"{st['scanned']} photos looked at; {st['pending']} photos to go"
          + ("" if available() else f"\n({install_hint()})"))


def is_encrypted(path: Path) -> bool:
    from .sharing import is_encrypted as encrypted
    return encrypted(path)


PASSPHRASE_ENV = "PHOTO_EMBED_SHARE_PASSPHRASE"   # instead of typing it (scripts, tests)


def share_command(store, args) -> None:
    """faces export / import (a bundle) / shared / unshare: what people look like, shared with family."""
    import getpass

    from . import sharing

    if args.action == "export":
        names = [n.strip() for part in (args.people or []) for n in part.split(",") if n.strip()]
        if not args.source or not names:
            raise SystemExit('give a file and the people: photo-embed faces export FILE --people "Venla, Kaisu"')
        out = Path(args.source).expanduser()
        name = out.name.removesuffix(".age")
        if not name.endswith(sharing.SUFFIX):
            name += sharing.SUFFIX
        out = out.with_name(name if args.no_encrypt else name + ".age")
        made_up = False
        if args.no_encrypt:
            phrase = None
        elif os.environ.get(PASSPHRASE_ENV):
            phrase = os.environ[PASSPHRASE_ENV]
        elif args.passphrase:
            phrase = getpass.getpass("Passphrase for the file: ")
            if len(phrase) < 10:
                raise SystemExit("use at least 10 characters (or leave out --passphrase to get one made up)")
            if getpass.getpass("Again: ") != phrase:
                raise SystemExit("the two didn't match")
        else:
            phrase, made_up = sharing.new_passphrase(), True
        try:
            done = sharing.export_looks(store, out, names, from_name=args.from_name, passphrase=phrase,
                                        photos=args.photos)
        except ValueError as e:
            raise SystemExit(str(e))
        print(f"{out}: what {len(done['people'])} people look like, from {done['sender']}")
        for person, n in done["people"].items():
            print(f"  {person}: {n} faces")
        if args.photos:
            print(f"With --photos: which faces are (or are not) them on {done['photos']} photos, and those photos'\n"
                  "times, cameras and fingerprints, so the recipient's copies can be found. No pictures, places or\n"
                  "file names. It can recognise these people in any photo: send it only to family.")
        else:
            print("It holds face vectors and years only: no photos, places or file names. Still, it can recognise\n"
                  "these people in any photo: send it only to family.")
        if made_up:
            print(f"\nPassphrase: {phrase}\n\nTell it to them another way than the file (a call, another app). "
                  "They import the file\nwith `photo-embed faces import FILE`, which asks for it.")
        elif phrase is None:
            print("Not encrypted (--no-encrypt): don't send it through email or a cloud drive as it is.")
    elif args.action == "import":
        path = Path(args.source).expanduser()
        phrase = os.environ.get(PASSPHRASE_ENV)
        if not phrase and sharing.is_encrypted(path):
            if not sys.stdin.isatty():
                raise SystemExit(f"cannot import {args.source}: it is encrypted; set {PASSPHRASE_ENV} or run it in a terminal")
            phrase = getpass.getpass("Passphrase (from the sender): ")
        try:
            stats = sharing.import_bundle(store, path, same=args.same or [], separate=args.separate or [],
                                          dry_run=args.dry_run, passphrase=phrase, trust=args.trust)
        except ValueError as e:
            raise SystemExit(f"cannot import {args.source}: {e}")
        print(sharing.describe_import(stats, args.dry_run))
    elif args.action == "shared":
        found = sharing.sources(store)
        if not found:
            print("nothing shared by others has been imported")
        for src in found:
            print(f"{src['name']} (id {src['annotator'][:10]}…, made {(src['exported_at'] or '')[:10]}):")
            if src["decisions"]:
                print(f"  {src['decisions']} decisions about faces on {src['photos']} of your photos"
                      + (f"; {src['applied']} faces named from them (--trust)" if src["applied"] else ""))
            for p in src["people"]:
                where = {"pending": "waiting: same as the one here or not?",
                         "new": f"added here as {p['here']}" if p["here"] else "added here"}.get(
                    p["status"], f"= {p['here']}" if p["here"] else "")
                print(f"  {p['label']}: {p['faces']} faces  {where}")
    elif args.action == "unshare":
        if not args.source:
            raise SystemExit("give whose import to take away: photo-embed faces unshare NAME (see `faces shared`)")
        try:
            name = sharing.forget_source(store, args.source)
        except ValueError as e:
            raise SystemExit(str(e))
        print(f"took away everything imported from {name}")


def cmd_settings(args) -> None:
    store = open_store(args)
    if args.name and not args.value:
        raise SystemExit("give on or off")
    if args.name == "sail-codes":
        store.set_sail_codes(args.value == "on")
    elif args.name == "update-check":
        store.set_update_check(args.value == "on")
    print(f"sail-codes: {'on' if store.sail_codes_enabled() else 'off'}   "
          "(sailing photos: country codes seen through the sail, FIN ~ MITFIN)")
    print(f"update-check: {'on' if store.update_check_enabled() else 'off'}   "
          "(ask GitHub about once a day whether a newer release is out; the server shows it)")


def cmd_stats(args) -> None:
    store = open_store(args)
    s = store.stats()
    missing = f", {s['missing']} missing from disk" if s["missing"] else ""
    print(f"images:   {s['images']} ({s['unique_content']} unique, {s['hashed']} hashed{missing})")
    for model, n in s["embeddings_by_model"].items():
        print(f"  {model}: {n} embeddings")
    print(f"ocr:      {s['ocr']} images processed, {s['ocr_with_text']} with text")
    print(f"notes:    {s['tags']} tags, {s['captions']} captions")
    print(f"exif:     {s['with_gps']} with GPS position, {s['undated']} without a date"
          + (f", {s['meta_pending']} not read yet (photo-embed meta)" if s["meta_pending"] else ""))
    print(f"jobs:     {s['jobs'] or 'none queued'}")
    for name, rel, err in store.failed_jobs(5):
        print(f"  failed {name}/{rel}: {err}")
    print("roots:")
    for r in store.roots():
        print(f"  {r.name:16s} {r.status:8s} {r.path}")


def cmd_retry(args) -> None:
    n = open_store(args).retry_failed()
    print(f"{n} failed jobs queued again")


# ---- migration ------------------------------------------------------------------

def cmd_migrate(args) -> None:
    from .store import migrate_v1

    db = data_dir(args) / "index.sqlite"
    if not db.exists():
        sys.exit(f"no index at {db}")
    mappings, names = [], set()
    for m in args.map:
        old, _, new = m.partition("=")
        old = os.path.abspath(os.path.expanduser(old))
        new = os.path.abspath(os.path.expanduser(new or old))
        name = os.path.basename(new.rstrip("/")) or "root"
        base, i = name, 2
        while name in names:
            name, i = f"{base}-{i}", i + 1
        names.add(name)
        mappings.append((old, new, name))
    report = migrate_v1(db, mappings)
    print(f"backup written to {report['backup']}")
    for (old, new, name) in mappings:
        print(f"root {name}: {report['roots'][name]} images  ({old} -> {new})")
    if report["dropped"]:
        print(f"dropped {report['dropped']} images that were under none of the given folders")
    print("next: `photo-embed index` re-checks files (hash only, no re-embedding)")


# ---- server & service ---------------------------------------------------------------

def cmd_serve(args) -> None:
    import ipaddress

    if args.service:  # started by `service install` (Linux, Windows): password file and log file
        from . import service
        from .service import read_env

        for k, v in read_env(data_dir(args)).items():
            os.environ.setdefault(k, v)
        logs = data_dir(args) / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log = open(logs / "server.log", "a", buffering=1, encoding="utf-8")  # noqa: SIM115 - for the process' lifetime
        sys.stdout = sys.stderr = log
        (data_dir(args) / service.PID_FILE).write_text(str(os.getpid()))  # for `service uninstall`
    password = args.password or os.environ.get("PHOTO_EMBED_PASSWORD")
    args.host = args.host or "127.0.0.1"
    args.rescan_interval = args.rescan_interval or 60
    try:
        loopback = ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = args.host == "localhost"
    if not loopback and not password:
        sys.exit("serving beyond this computer requires a password: --password or $PHOTO_EMBED_PASSWORD")

    import uvicorn

    from .server import ServerConfig, create_app

    store = open_store(args)  # fail early on a v1 database
    store.close()
    app = create_app(ServerConfig(
        data_dir=data_dir(args), model=args.model, pretrained=args.pretrained, device=args.device,
        password=password, indexer=not args.no_indexer, use_ocr=not args.no_ocr,
        rescan_interval=args.rescan_interval * 60))
    print(f"photo-embed server on http://{args.host}:{args.port}  (data: {data_dir(args)})", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)


def cmd_service(args) -> None:
    from . import service

    if args.action == "install":
        # an update reinstalls with only --port: keep what was set before (phone access, rescans)
        before = service.installed(data_dir(args))
        host = args.host or before.get("host") or "127.0.0.1"
        rescan = args.rescan_interval or before.get("rescan") or 60
        password = args.password or os.environ.get("PHOTO_EMBED_PASSWORD")
        local = host in ("127.0.0.1", "localhost", "::1")
        if not password and not local and before.get("password"):
            password = before["password"]
        if not local and not password:
            sys.exit("serving beyond this computer requires --password")
        if not args.host and host != "127.0.0.1":
            print(f"keeping the installed settings: --host {host}{' and the password' if password else ''}")
        open_store(args).close()
        print(service.install(data_dir(args), host, args.port, password if not local else None, rescan))
    elif args.action == "uninstall":
        print(service.uninstall())
    else:
        print(service.status())


# ---- argument parsing -------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    from .config import DEFAULT_MODEL, DEFAULT_PRETRAINED

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", help="index directory (default: $PHOTO_EMBED_HOME, ./data if it has an index, else the user's data folder)")
    common.add_argument("--model", default=DEFAULT_MODEL, help=f"open_clip model (default: {DEFAULT_MODEL})")
    common.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    common.add_argument("--device", help="mps / cuda / cpu (default: auto)")

    results = argparse.ArgumentParser(add_help=False)
    results.add_argument("-k", type=int, default=20, help="number of results")
    results.add_argument("--open", action="store_true", help="write an HTML contact sheet and open it")
    results.add_argument("--html", help="write the HTML contact sheet to this path")

    p = argparse.ArgumentParser(prog="photo-embed", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    from . import version

    p.add_argument("--version", action="version", version=f"photo-embed {version()}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("roots", parents=[common],
                        help="list / add / move / rename / pause / resume / skip / backup / remove / restore "
                             "library roots")
    rsub = pr.add_subparsers(dest="action")
    rsub.add_parser("list", parents=[common])
    ra = rsub.add_parser("add", parents=[common], help="register a photo folder")
    ra.add_argument("path")
    ra.add_argument("--name")
    ra.add_argument("--force", action="store_true", help="add even if the folder is offline/empty now")
    ra.add_argument("--skip", action="append", metavar="FOLDER",
                    help="folder name (anywhere) or relative path to leave out; repeatable")
    rm = rsub.add_parser("move", parents=[common], help="point a root at a new location (no re-indexing)")
    rm.add_argument("name")
    rm.add_argument("path")
    rn = rsub.add_parser("rename", parents=[common])
    rn.add_argument("name")
    rn.add_argument("new_name")
    for act, hlp in (("pause", "stop scanning/indexing a root (photos stay searchable)"), ("resume", None),
                     ("restore", "bring back a removed root")):
        rsub.add_parser(act, parents=[common], help=hlp).add_argument("name")
    rb = rsub.add_parser("backup", parents=[common],
                         help="mark a root as a backup: its photos show from other roots when they are there too")
    rb.add_argument("name")
    rb.add_argument("state", choices=["on", "off"])
    rk = rsub.add_parser("skip", parents=[common], help="set the folders to leave out (none: clear)")
    rk.add_argument("name")
    rk.add_argument("folders", nargs="*")
    rr = rsub.add_parser("remove", parents=[common],
                         help="hide a root; its index data is deleted after 30 days (or now with --now)")
    rr.add_argument("name")
    rr.add_argument("--now", action="store_true", help="delete the index data immediately")
    rr.add_argument("--yes", action="store_true")
    pr.set_defaults(func=cmd_roots)

    ps_ = sub.add_parser("scan", parents=[common], help="check roots for new/changed files and queue them")
    ps_.add_argument("roots", nargs="*", help="root names (default: all)")
    ps_.add_argument("--no-ocr", action="store_true")
    ps_.set_defaults(func=cmd_scan)

    pi = sub.add_parser("index", parents=[common], help="scan roots and index queued files now")
    pi.add_argument("folder", nargs="?", help="a folder to index (registered as a root if new)")
    pi.add_argument("--root", dest="roots", action="append", help="only this root (repeatable)")
    pi.add_argument("--batch", type=int, default=16)
    pi.add_argument("--workers", type=int, default=6, help="decoding/OCR threads")
    pi.add_argument("--no-ocr", action="store_true", help="skip text recognition")
    pi.set_defaults(func=cmd_index)

    pm = sub.add_parser("meta", parents=[common],
                        help="read camera/GPS metadata of already indexed photos and name places")
    pm.add_argument("--cameras", type=int, default=15, help="list the N most used cameras")
    pm.set_defaults(func=cmd_meta)
    pp = sub.add_parser("prune", parents=[common], help="remove images missing from disk from the index")
    pp.add_argument("--root")
    pp.add_argument("--days", type=float, default=0, help="only those missing for at least this long")
    pp.add_argument("--yes", action="store_true")
    pp.set_defaults(func=cmd_prune)

    ps = sub.add_parser("search", parents=[common, results], help="search by free text")
    ps.add_argument("query", nargs="+")
    ps.add_argument("--translate", choices=["auto", "en", "fi", "sv"], default="auto",
                    help="query language, translated to English (default: detected)")
    ps.add_argument("--template", help='prompt template, e.g. "a photo of {}"')
    ps.add_argument("--explain", action="store_true", help="print how the query was understood (JSON) and stop")
    ps.add_argument("--text-only", action="store_true",
                    help="only photos whose OCR text, tags or folder names contain all query words")
    ps.add_argument("--no-dates", action="store_true", help="don't interpret dates in the query")
    ps.set_defaults(func=cmd_search)

    pm = sub.add_parser("similar", parents=[common, results], help="find images similar to an image")
    pm.add_argument("image")
    pm.set_defaults(func=cmd_similar)

    prl = sub.add_parser("repl", parents=[common, results], help="interactive search (model stays loaded)")
    prl.set_defaults(func=cmd_repl)

    px = sub.add_parser("text", parents=[common], help="show the OCR text found in an image")
    px.add_argument("image")
    px.set_defaults(func=cmd_text)

    pt = sub.add_parser("stats", parents=[common], help="show index statistics")
    pt.set_defaults(func=cmd_stats)

    pfc = sub.add_parser("faces", parents=[common],
                         help="finding faces: on, off, status, scan, forget, import (names from another index, "
                              "or a bundle shared by family), export (what people look like, for family), "
                              "shared (what was imported), unshare NAME")
    pfc.add_argument("action", choices=["on", "off", "status", "scan", "forget", "import", "export", "shared",
                                        "unshare"])
    pfc.add_argument("source", nargs="?", help="import: the other index (its index.sqlite or data folder) or a "
                                               ".pe-share.zip bundle; export: the file to write; unshare: whose")
    pfc.add_argument("--yes", action="store_true", help="confirm `forget`")
    pfc.add_argument("--dry-run", action="store_true", help="import: only tell what would change")
    pfc.add_argument("--people", action="append", help='export: whose faces, e.g. "Venla, Kaisu"')
    pfc.add_argument("--from", dest="from_name", help="export: your name as the family knows it (remembered)")
    pfc.add_argument("--passphrase", action="store_true",
                     help="export: type your own passphrase instead of getting one made up")
    pfc.add_argument("--no-encrypt", action="store_true",
                     help="export: don't encrypt (e.g. between your own computers)")
    pfc.add_argument("--photos", action="store_true",
                     help="export: also which faces on which photos are (not) them, so the recipient's copies of "
                          "the same photos get them (adds the photos' times, cameras and fingerprints)")
    pfc.add_argument("--trust", action="store_true",
                     help="import a bundle: name the faces they named on your photos (only faces without a name "
                          "here), instead of suggesting them")
    pfc.add_argument("--same", action="append", metavar="NAME",
                     help="import a bundle: this name means the same person as the one here")
    pfc.add_argument("--separate", action="append", metavar="NAME",
                     help="import a bundle: this name is a different person from the one here")
    pfc.set_defaults(func=cmd_faces)

    pst = sub.add_parser("settings", parents=[common], help="library settings: show, or `sail-codes on|off`, `update-check on|off`")
    pst.add_argument("name", nargs="?", choices=["sail-codes", "update-check"])
    pst.add_argument("value", nargs="?", choices=["on", "off"])
    pst.set_defaults(func=cmd_settings)

    pry = sub.add_parser("retry", parents=[common], help="re-queue failed indexing jobs")
    pry.set_defaults(func=cmd_retry)

    pmg = sub.add_parser("migrate", parents=[common], help="convert an old (v1) index to library roots")
    pmg.add_argument("--map", action="append", required=True, metavar="OLD[=NEW]",
                     help="old folder prefix, optionally = its new location (repeatable)")
    pmg.set_defaults(func=cmd_migrate)

    server_opts = argparse.ArgumentParser(add_help=False)
    server_opts.add_argument("--host", help="listen address (default: this computer only, 127.0.0.1; 0.0.0.0 = LAN, "
                                            "needs --password; `service install` keeps the installed one)")
    server_opts.add_argument("--port", type=int, default=8765)
    server_opts.add_argument("--password", help="require this password (HTTP basic auth)")
    server_opts.add_argument("--rescan-interval", type=float,
                             help="minutes between rescans (default: 60; `service install` keeps the installed one)")

    pv = sub.add_parser("serve", parents=[common, server_opts], help="run the web UI + background indexer")
    pv.add_argument("--no-indexer", action="store_true", help="search only, no background indexing")
    pv.add_argument("--no-ocr", action="store_true")
    pv.add_argument("--service", action="store_true",
                    help="as a background service: password from DATA/service.env, log to DATA/logs/server.log")
    pv.set_defaults(func=cmd_serve)

    psv = sub.add_parser("service", parents=[common, server_opts],
                         help="background service (launchd on macOS, systemd on Linux, Task Scheduler on Windows)")
    psv.add_argument("action", choices=["install", "uninstall", "status"])
    psv.set_defaults(func=cmd_service)

    args = p.parse_args(argv)
    if args.cmd in ("search", "similar", "repl", "index", "serve"):
        from .config import TRANSLATION_MODELS, hf_repo_for, use_offline_if_cached

        needed = [hf_repo_for(args.model)]
        if args.cmd in ("repl", "serve"):
            needed += TRANSLATION_MODELS.values()
        elif getattr(args, "translate", None) in TRANSLATION_MODELS:
            needed.append(TRANSLATION_MODELS[args.translate])
        elif getattr(args, "translate", None) == "auto":
            needed += TRANSLATION_MODELS.values()
        use_offline_if_cached(needed)
    args.func(args)


if __name__ == "__main__":
    main()
