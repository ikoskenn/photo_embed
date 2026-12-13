"""Web server: search API + web UI, with a background indexer thread.

Threads:
- uvicorn/FastAPI request threads: one SQLite connection each (thread-local).
- one background thread: loads the model, rescans roots periodically (and on
  demand), processes the job queue. It holds the indexer lock while indexing,
  so a CLI `index` run and the server never index at the same time.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from . import images, themes, timing
from .geo import PLACE_VERSION
from .store import PURGE_DAYS, Store
from .updates import Checker
from . import version as _version

VERSION = _version()   # read once: an update replaces the files under a running server

WEB_DIR = Path(__file__).parent / "web"
BROWSE_MAX = 20000   # photos at most when browsing a folder or an event (no search words)
# for adding the page to a phone's home screen; nothing private in them, so served without the password
APP_FILES = {"manifest.webmanifest": "application/manifest+json", "icon-192.png": "image/png",
             "icon-512.png": "image/png", "apple-touch-icon.png": "image/png"}


@dataclass
class ServerConfig:
    data_dir: Path
    model: str
    pretrained: str
    device: str | None = None
    password: str | None = None
    indexer: bool = True
    use_ocr: bool = True
    rescan_interval: float = 3600.0
    offline_recheck: float = 120.0   # offline folders are checked again this often


@dataclass
class ServerState:
    phase: str = "starting"
    detail: str = ""
    model_ready: bool = False
    model_error: str | None = None
    device: str | None = None                    # where the model runs: cuda, mps or cpu
    device_note: str | None = None               # why a GPU there isn't used
    download: object = None   # download.Progress while the model is being downloaded (first start)
    last_scan_at: float | None = None
    last_index: dict = field(default_factory=dict)
    last_error: str | None = None
    places_error: str | None = None
    root_events: list = field(default_factory=list)  # recent online/offline changes, newest first
    faces_error: str | None = None


class TagIn(BaseModel):
    value: str
    kind: str = "keyword"
    region: list[float] | None = None


class CaptionIn(BaseModel):
    text: str


class RootIn(BaseModel):
    path: str
    name: str | None = None
    skip_dirs: str | None = None
    backup: bool = False


class FacesIn(BaseModel):
    enabled: bool


class ShareExportIn(BaseModel):
    person_ids: list[int]
    photos: bool = False
    from_name: str | None = None
    encrypt: bool = True


class ShareImportIn(BaseModel):
    token: str
    passphrase: str | None = None
    same: list[str] = []
    separate: list[str] = []
    trust: bool = False
    dry_run: bool = True


class SettingsIn(BaseModel):
    sail_codes: bool | None = None
    update_check: bool | None = None


class LabelFacesIn(BaseModel):
    face_ids: list[int]
    status: str                    # named | stranger | notface | clear
    name: str | None = None        # for named
    leftover: list[int] = []       # faces of the same group left unselected: they leave the group


class PersonPatch(BaseModel):
    name: str | None = None
    note: str | None = None          # "" clears it
    groups: list[str] | None = None


class NameSplit(BaseModel):
    id: int
    name: str
    note: str | None = None
    group: str | None = None


class NameSplitsIn(BaseModel):
    items: list[NameSplit]


class EventPatch(BaseModel):
    title: str | None = None     # "" or null: back to the automatic title
    hidden: bool = False


class SplitIn(BaseModel):
    image_id: int


class RejectIn(BaseModel):
    face_ids: list[int]
    person_id: int


class RootPatch(BaseModel):
    name: str | None = None
    path: str | None = None
    paused: bool | None = None
    skip_dirs: str | None = None
    backup: bool | None = None


class SearchIn(BaseModel):
    query: dict      # a Query in its JSON form (see query.py)
    k: int = 60
    refine: dict | None = None  # picked from the facets: {"people", "period", "places", "folders"}


class RemoveIn(BaseModel):
    now: bool = False


LOOPBACK_CLIENTS = {"127.0.0.1", "::1", "localhost"}
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
CSRF_HEADER = "x-photo-embed"


def create_app(cfg: ServerConfig) -> FastAPI:
    app = FastAPI(title="photo-embed", docs_url=None, redoc_url=None)
    db_path = cfg.data_dir / "index.sqlite"
    state = ServerState()
    holder: dict = {"embedder": None}
    wake = threading.Event()
    stop = threading.Event()
    local = threading.local()
    updates = Checker(VERSION)

    def store() -> Store:
        s = getattr(local, "store", None)
        if s is None:
            s = local.store = Store(db_path)
        return s

    def embedder():
        emb = holder["embedder"]
        if emb is None:
            msg = state.model_error or "the model is still loading, try again in a moment"
            raise HTTPException(503, msg)
        return emb

    # ---- auth ---------------------------------------------------------------

    if cfg.password:
        expected = cfg.password.encode()

        @app.middleware("http")
        async def basic_auth(request: Request, call_next):
            header = request.headers.get("authorization", "")
            ok = False
            if header.lower().startswith("basic "):
                try:
                    _, _, pw = base64.b64decode(header[6:]).partition(b":")
                    ok = secrets.compare_digest(pw, expected)
                except Exception:
                    ok = False
            if not ok and request.url.path.lstrip("/") not in APP_FILES:
                return Response("authentication required", status_code=401,
                                headers={"WWW-Authenticate": 'Basic realm="photo-embed"'})
            return await call_next(request)

    # Where the time goes: a Server-Timing header on every response (browser developer tools,
    # Network → Timing), slow API requests in the log. After faces are named or changed, the probable
    # matches are worked out again in the background right away.
    @app.middleware("http")
    async def timed(request: Request, call_next):
        spans = timing.start()
        t = time.perf_counter()
        response = await call_next(request)
        took = time.perf_counter() - t
        response.headers["Server-Timing"] = timing.header(spans, took)
        path = request.url.path
        if took >= timing.SLOW and path.startswith("/api/"):
            extra = timing.summary(spans)
            print(f"slow: {request.method} {path} {took:.2f}s" + (f" ({extra})" if extra else ""), flush=True)
        if (request.method != "GET" and response.status_code < 400
                and (path.startswith("/api/people") or path.startswith("/api/faces")
                     or path.startswith("/api/sharing"))):
            from .people import warm
            warm(db_path)
        return response

    # Changing requests must carry a custom header. Browsers only send one cross-site after a CORS
    # preflight, which this server never approves, so other web pages can't make changes here.
    @app.middleware("http")
    async def csrf_guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.url.path.startswith("/api/"):
            if request.headers.get(CSRF_HEADER) != "1":
                return JSONResponse({"detail": "missing request header"}, status_code=403)
        return await call_next(request)

    def is_local(request: Request) -> bool:
        """The browser runs on this computer (and the page was opened via localhost, not a rebound name)."""
        client = request.client.host if request.client else ""
        host = request.headers.get("host") or ""
        hostname = host.split("]")[0] + "]" if host.startswith("[") else host.split(":")[0]
        return client in LOOPBACK_CLIENTS and hostname in LOOPBACK_HOSTS

    def require_local(request: Request) -> None:
        if not is_local(request):
            raise HTTPException(403, "library settings can only be changed on the computer running photo-embed "
                                     "(open http://localhost:PORT there)")

    # ---- background: model + indexer ---------------------------------------

    def background() -> None:
        from .config import hf_repo_for
        from .download import Progress, weights_cached

        # Shown at once: the imports below (PyTorch) can take minutes on a first start, and a failure
        # in them is reported on the page instead of leaving it at "starting".
        state.phase, state.detail = "loading model", f"{cfg.model}/{cfg.pretrained}"
        try:
            if not weights_cached(hf_repo_for(cfg.model)):
                if "HF_HUB_DISABLE_XET" not in os.environ:
                    # Xet keeps a download in memory until a file is complete; the classic download
                    # writes as it goes (about as fast), so the progress can be shown.
                    os.environ["HF_HUB_DISABLE_XET"] = "1"
                    import huggingface_hub.constants as hf_constants

                    hf_constants.HF_HUB_DISABLE_XET = True
                state.download = Progress(hf_repo_for(cfg.model)).start()
            from .embedder import Embedder

            holder["embedder"] = Embedder(cfg.model, cfg.pretrained, cfg.device)
            state.device = getattr(holder["embedder"], "device", None)
            state.device_note = getattr(holder["embedder"], "device_note", None)
            state.model_ready = True
            state.phase, state.detail = "idle", ""
            threading.Thread(target=warm_up, name="warm-up", daemon=True).start()
        except Exception as e:  # pragma: no cover - surfaced in the UI
            traceback.print_exc()   # into the log, for the details
            msg = str(e).strip()
            msg = msg if len(msg) <= 300 else msg[:300] + "… (the rest is in the log)"
            state.model_error = f"model failed to load: {msg}"
            state.phase = "error"
            return
        finally:
            if state.download is not None:
                state.download.stop()
                state.download = None
        if not cfg.indexer:
            state.phase, state.detail = "idle", "indexing disabled"
            return

        try:   # a failure here would end the thread silently: "idle", and folders never scanned
            from . import ocr
            from .indexer import Indexer, IndexerLock
            from .library import scan_root

            bg = Store(db_path)
            bg.requeue_running()
            ocr_engine = ocr.engine() if cfg.use_ocr else None
            indexer = Indexer(holder["embedder"], use_ocr=ocr_engine is not None)
            from .metadata import MetadataPasses

            meta_passes = MetadataPasses(cfg.data_dir)
            from .faces import FacePass

            face_pass = FacePass(cfg.data_dir)
            lock = IndexerLock(cfg.data_dir)
        except Exception as e:  # pragma: no cover - surfaced in the UI
            traceback.print_exc()
            state.last_error = f"the indexer failed to start: {type(e).__name__}: {e}"
            state.phase, state.detail = "error", "the indexer failed to start (see Last error)"
            return
        next_scan = next_offline_check = 0.0

        def scan(root) -> None:
            state.phase, state.detail = "scanning", root.name
            res = scan_root(bg, root, holder["embedder"].key, ocr_engine, exclude=str(cfg.data_dir))
            now = "online" if res.online else "offline"
            if root.status in ("online", "offline") and root.status != now:  # remember changes: they pass
                event = dict(at=time.time(), root=root.name, status=now, detail=None if res.online else res.detail)
                state.root_events = [event] + state.root_events[:9]
                print(f"folder {root.name} is {now}" + ("" if res.online else f": {res.detail}"), flush=True)

        while not stop.is_set():
            try:
                purged = bg.purge_removed_roots()
                if purged:
                    print(f"purged index data of removed folders: {', '.join(purged)}", flush=True)
                if wake.is_set() or time.time() >= next_scan:
                    wake.clear()
                    for root in bg.roots():
                        if root.active:
                            scan(root)
                    state.last_scan_at = time.time()
                    next_scan = time.time() + cfg.rescan_interval
                    next_offline_check = time.time() + cfg.offline_recheck
                elif time.time() >= next_offline_check:  # don't wait an hour for a share that woke up
                    for root in bg.roots():
                        if root.active and root.status == "offline":
                            scan(root)
                    next_offline_check = time.time() + cfg.offline_recheck
                if bg.job_counts().get("pending", 0) and lock.acquire():
                    try:
                        state.phase = "indexing"

                        def progress(s):
                            pending = bg.job_counts().get("pending", 0)
                            state.detail = f"{s.done} done, {pending} queued"
                            state.last_index = dict(done=s.done, failed=s.failed, embedded=s.embedded,
                                                    ocr=s.ocrd, reused=s.reused, seconds=round(s.seconds, 1))

                        indexer.run(bg, should_stop=lambda: stop.is_set() or wake.is_set(), on_batch=progress)
                    finally:
                        lock.release()
                if ((bg.stats()["meta_pending"] or bg.images_needing_place(1, PLACE_VERSION)
                     or bg.positions_to_share()) and lock.acquire()):
                    try:
                        state.phase, state.detail = "reading metadata", ""

                        def meta_progress(n):
                            state.detail = f"{n} photos"

                        meta_passes.run(bg, should_stop=lambda: stop.is_set() or wake.is_set(),
                                        on_progress=meta_progress)
                        state.places_error = meta_passes.error
                    finally:
                        lock.release()
                if face_pass.pending(bg) and lock.acquire():
                    try:
                        state.phase, state.detail = "finding faces", ""
                        until = time.time() + 600  # give way now and then: rescans, offline checks

                        def face_progress(n, found):
                            state.detail = f"{n} photos, {found} faces"

                        def face_rating():
                            state.phase, state.detail = "rating faces", "for the timelines and covers"

                        face_pass.run(bg, should_stop=lambda: stop.is_set() or wake.is_set() or time.time() > until,
                                      on_progress=face_progress, on_rating=face_rating)
                        state.faces_error = face_pass.error
                    finally:
                        lock.release()
                state.phase, state.detail = "idle", ""
            except Exception as e:
                state.last_error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
                state.phase = "error"
            wake.wait(timeout=60)  # also picks up jobs queued by a CLI `scan`

    @app.on_event("startup")
    def _start() -> None:
        threading.Thread(target=background, name="indexer", daemon=True).start()

    @app.on_event("shutdown")
    def _stop() -> None:
        stop.set()
        wake.set()

    # ---- helpers -------------------------------------------------------------

    def hit_json(h) -> dict:
        rel_folder, name = os.path.split(h.path)
        return dict(id=h.image_id, name=name, folder=os.path.basename(rel_folder), path=h.path,
                    taken_at=h.taken_at, score=round(h.score, 4), text=h.text, km=h.km, located=h.located, why=h.why)

    # ---- API -------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index_page():
        # always revalidate: after an update the browser must not keep showing the old page
        return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-cache"})

    for name, media_type in APP_FILES.items():   # the home screen app
        app.add_api_route(f"/{name}", include_in_schema=False, endpoint=lambda name=name, media_type=media_type: FileResponse(
            WEB_DIR / name, media_type=media_type, headers={"Cache-Control": "max-age=86400"}))

    @app.get("/people", response_class=HTMLResponse)
    def people_page():
        return HTMLResponse((WEB_DIR / "people.html").read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-cache"})

    @app.get("/events", response_class=HTMLResponse)
    def events_page():
        return HTMLResponse((WEB_DIR / "events.html").read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-cache"})

    @app.get("/api/events")
    def events_list():
        """Every event and trip, oldest first (small and hidden ones flagged, for the page to filter)."""
        from . import events

        s = store()
        ev = events.compute(s)
        pt = photo_themes(s)

        def unit_json(u):
            d = u.to_json()
            th, docs = themes.event_themes(pt, u.image_ids)
            d.update(themes=th, documents=docs, description=themes.describe(u, th, pt) if pt else None)
            return d

        return dict(events=[unit_json(e) for e in ev.events], trips=[unit_json(t) for t in ev.trips],
                    home=ev.home, small=events.SMALL, themes_ready=pt is not None)

    def photo_themes(s):
        """Themes of every photo, or None while the model loads (or for a model without probabilities)."""
        emb = holder["embedder"]
        return themes.compute(s, emb) if emb is not None else None

    def event_unit(unit_id: str):
        from . import events

        ev = events.compute(store())
        u = ev.by_id.get(unit_id)
        if u is None:
            raise HTTPException(404, "no such event (the events may have changed: reload)")
        return ev, u

    @app.patch("/api/events/{unit_id}")
    def patch_event(unit_id: str, body: EventPatch):
        _, u = event_unit(unit_id)
        title = (body.title or "").strip() or None
        store().set_event_name("trip" if unit_id.startswith("t") else "event", u.hashes, title, body.hidden)
        _, u = event_unit(unit_id)
        return u.to_json()

    @app.post("/api/events/{unit_id}/join-next")
    def join_next(unit_id: str):
        """Join this event with the one after it in time."""
        from . import events

        ev, u = event_unit(unit_id)
        nxt = events.next_event(ev, unit_id) if unit_id.startswith("e") else None
        if nxt is None:
            raise HTTPException(400, "no event after this one to join")
        store().set_event_break(nxt.hashes[0], "join")
        return events.compute(store()).by_id[unit_id].to_json()

    @app.post("/api/events/{unit_id}/join/{other_id}")
    def join_events(unit_id: str, other_id: str):
        """Join two events into one, with every event between them (e.g. small ones not shown)."""
        from . import events

        ev, _ = event_unit(unit_id)
        event_unit(other_id)
        if not (unit_id.startswith("e") and other_id.startswith("e")) or unit_id == other_id:
            raise HTTPException(400, "pick two different events (trips can't be joined)")
        order = [e.id for e in ev.events]
        a, b = sorted((order.index(unit_id), order.index(other_id)))
        s = store()
        for e in ev.events[a + 1:b + 1]:
            s.set_event_break(e.hashes[0], "join")
        joined = events.compute(s)
        return joined.by_id[joined.event_of[ev.events[a].image_ids[0]]].to_json()

    @app.post("/api/events/split")
    def split_event(body: SplitIn):
        """Start a new event at this photo."""
        from . import events

        s = store()
        ev = events.compute(s)
        eid = ev.event_of.get(body.image_id)
        if eid is None:
            raise HTTPException(400, "this photo isn't in an event (it has no camera time)")
        e = ev.by_id[eid]
        k = e.image_ids.index(body.image_id)
        if k == 0:
            raise HTTPException(400, "this photo already starts its event")
        s.set_event_break(e.hashes[k], "split")
        ev = events.compute(s)
        return dict(before=ev.by_id[ev.event_of[e.image_ids[0]]].to_json(),
                    after=ev.by_id[ev.event_of[body.image_id]].to_json())

    @app.get("/api/status")
    def status(request: Request):
        s = store()
        st, _ = cached_stats(s)
        return dict(
            version=VERSION,
            model=f"{cfg.model}/{cfg.pretrained}", model_ready=state.model_ready, model_error=state.model_error,
            device=state.device, device_note=state.device_note,
            download=dl.as_json() if (dl := state.download) else None,
            phase=state.phase, detail=dl.text() if dl else state.detail,
            last_scan_at=state.last_scan_at,
            last_index=state.last_index, last_error=state.last_error,
            images=st["images"], pictures=st["pictures"], missing=st["missing"], ocr_with_text=st["ocr_with_text"],
            with_gps=st["with_gps"], meta_pending=st["meta_pending"], places_error=state.places_error,
            tags=st["tags"], jobs=st["jobs"],
            failed=[dict(root=r, path=p, error=e) for r, p, e in s.failed_jobs(10)],
            roots=[dict(name=r.name, path=r.path, status=r.status, detail=r.status_detail, paused=r.paused,
                        files=r.last_scan_files, last_scan_at=r.last_scan_at) for r in s.roots()],
            root_events=state.root_events,
            faces=faces_status(s),
            settings=dict(sail_codes=s.sail_codes_enabled(), update_check=s.update_check_enabled()),
            update=updates.status(s.update_check_enabled()),
            can_manage=is_local(request),
        )

    def warm_up() -> None:
        """Do now what the first search, profile and People page would otherwise wait for: the first text
        query on the model, the translation models, the photo list, themes, events, probable matches."""
        t = time.perf_counter()
        try:
            from . import events, translate
            from .people import probable
            from .search import run_search

            s, emb = Store(db_path), holder["embedder"]
            try:
                emb.embed_texts(["a photo"])
                langs = translate.warm()
                run_search(s, emb, "a photo", 1, lang="en")
                photo_themes(s)
                events.compute(s)
                if s.faces_enabled():
                    probable(s)
            finally:
                s.close()
            print(f"warmed up in {time.perf_counter() - t:.1f}s"
                  + (f" (translation: {', '.join(langs)})" if langs else ""), flush=True)
        except Exception as e:   # only slower first requests; they do it themselves
            print(f"warm-up stopped: {type(e).__name__}: {e}", flush=True)

    _stats: dict = {}

    def cached_stats(s) -> tuple[dict, dict | None]:
        """(stats, face stats), counted again at most every 5 s, or every 60 s while idle and nothing
        changed: every open page asks every few seconds, and counting takes 0.1–1 s."""
        key = (s.generation(), s.faces_version(), s.faces_enabled())
        age = time.time() - _stats.get("at", 0)
        old = _stats.get("key")
        if (old is None or old[2] != key[2]                       # first time; face finding turned on/off
                or (age >= 5 and (age >= 60 or old != key or state.phase != "idle"))):
            from .faces import MODEL

            _stats.update(key=key, at=time.time(), stats=s.stats(),
                          faces=s.face_stats(MODEL) if key[2] else None)
        return _stats["stats"], _stats["faces"]

    def faces_status(s) -> dict:
        from .faces import available, install_command

        if not s.faces_enabled():
            return dict(enabled=False, installed=available(), install=install_command())
        to_rate = (s.conn.execute("""SELECT count(*) FROM faces f LEFT JOIN face_quality q ON q.face_id = f.id
                                       WHERE q.face_id IS NULL AND coalesce(f.status, '') != 'notface'""").fetchone()[0]
                   if state.phase == "rating faces" else 0)
        return dict(enabled=True, installed=available(), error=state.faces_error, to_rate=to_rate,
                    **cached_stats(s)[1])

    # ---- library folders (only from this computer) ---------------------------------

    def root_json(r, counts: dict) -> dict:
        c = counts.get(r.id, {})
        purge_at = r.removed_at + PURGE_DAYS * 86400 if r.removed_at else None
        return dict(id=r.id, name=r.name, path=r.path, status=r.status, detail=r.status_detail,
                    paused=r.paused, skip_dirs=r.skip_dirs or "", backup=bool(r.backup), removed_at=r.removed_at,
                    purge_at=purge_at, elsewhere=c.get("elsewhere", 0),
                    files=r.last_scan_files, last_scan_at=r.last_scan_at, photos=c.get("photos", 0),
                    missing=c.get("missing", 0), queued=c.get("queued", 0), failed=c.get("failed", 0))

    def get_root(s: Store, root_id: int):
        r = s.root(root_id)
        if r is None:
            raise HTTPException(404, "no such folder")
        return r

    @app.get("/api/library")
    def library(request: Request):
        require_local(request)
        s = store()
        counts = s.root_counts()
        return dict(roots=[root_json(r, counts) for r in s.roots(include_removed=True)], purge_days=PURGE_DAYS,
                    phase=state.phase, detail=state.detail, native_picker=sys.platform == "darwin",
                    model_error=state.model_error, device_note=state.device_note)

    @app.get("/api/fs/list")
    def fs_list(request: Request, path: str = "~"):
        from .library import list_dirs, shortcuts

        require_local(request)
        try:
            listing = list_dirs(path)
        except OSError as e:
            raise HTTPException(400, f"cannot open {path}: {e.strerror or e}")
        return dict(listing, shortcuts=shortcuts())

    @app.get("/api/fs/check")
    def fs_check(request: Request, path: str, root_id: int | None = None, skip_dirs: str = ""):
        from .library import check_new_path, default_root_name, preview_folder

        require_local(request)
        s = store()
        editing = get_root(s, root_id) if root_id is not None else None
        out = check_new_path(s, path, str(cfg.data_dir), editing=editing)
        if out["ok"]:
            out["preview"] = preview_folder(out["path"], skip=skip_dirs.splitlines())
            out["suggested_name"] = default_root_name(s, out["path"])
        return out

    @app.post("/api/fs/choose")
    def fs_choose(request: Request):
        """Open the macOS folder dialog on this computer's screen."""
        require_local(request)
        if sys.platform != "darwin":
            raise HTTPException(400, "only available on macOS")
        script = ['-e', 'activate',
                  '-e', 'set f to choose folder with prompt "Choose a photo folder for photo-embed" '
                        'default location (path to pictures folder)',
                  '-e', 'POSIX path of f']
        try:
            r = subprocess.run(["osascript", *script], capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return dict(cancelled=True)
        if r.returncode != 0:
            if "-128" in r.stderr or "cancel" in r.stderr.lower():
                return dict(cancelled=True)
            raise HTTPException(500, f"folder dialog failed: {r.stderr.strip()}")
        path = r.stdout.strip()
        return dict(cancelled=False, path=path.rstrip("/") or "/")

    @app.post("/api/library/roots")
    def add_root(request: Request, body: RootIn):
        from .library import check_new_path, default_root_name

        require_local(request)
        s = store()
        chk = check_new_path(s, body.path, str(cfg.data_dir))
        if not chk["ok"]:
            raise HTTPException(400, chk["error"])
        name = (body.name or "").strip() or default_root_name(s, chk["path"])
        try:
            r = s.add_root(name, chk["path"], skip_dirs=body.skip_dirs)
            if body.backup:
                r = s.update_root(r.id, backup=True)
        except ValueError as e:
            raise HTTPException(400, str(e))
        wake.set()
        return root_json(r, {})

    @app.patch("/api/library/roots/{root_id}")
    def patch_root(request: Request, root_id: int, body: RootPatch):
        from .library import check_new_path

        require_local(request)
        s = store()
        r = get_root(s, root_id)
        path = None
        if body.path is not None and os.path.abspath(os.path.expanduser(body.path)) != r.path:
            chk = check_new_path(s, body.path, str(cfg.data_dir), editing=r)
            if not chk["ok"]:
                raise HTTPException(400, chk["error"])
            path = chk["path"]
        name = body.name.strip() if body.name is not None else None
        if name == "":
            raise HTTPException(400, "the name can't be empty")
        try:
            r = s.update_root(root_id, name=name, path=path, paused=body.paused, skip_dirs=body.skip_dirs,
                              backup=body.backup)
        except ValueError as e:
            raise HTTPException(400, str(e))
        wake.set()  # rescan: new path, resumed, or changed skips
        return root_json(r, s.root_counts())

    @app.post("/api/library/roots/{root_id}/remove")
    def remove_root(request: Request, root_id: int, body: RemoveIn):
        require_local(request)
        s = store()
        r = get_root(s, root_id)
        if body.now:
            n = s.remove_root(r.name)
            return dict(removed=r.name, images=n, purged=True)
        n = s.soft_remove_root(r.id)
        wake.set()  # stop indexing it
        return dict(removed=r.name, images=n, purged=False)

    @app.post("/api/library/roots/{root_id}/restore")
    def restore_root(request: Request, root_id: int):
        from .library import check_new_path

        require_local(request)
        s = store()
        r = get_root(s, root_id)
        if r.removed_at is None:
            return root_json(r, s.root_counts())
        # restoring must not create an overlap with a folder added since
        chk = check_new_path(s, r.path, str(cfg.data_dir), editing=r)
        if not chk["ok"] and chk["error"] and not chk["error"].startswith("folder not found"):
            raise HTTPException(400, f"can't restore: {chk['error']}")
        s.restore_root(r.id)
        wake.set()
        return root_json(s.root(r.id), s.root_counts())

    @app.post("/api/faces")
    def set_faces(body: FacesIn, request: Request):
        """Turn finding faces on or off (this computer only)."""
        from .faces import available, install_hint

        require_local(request)
        if body.enabled and not available():
            raise HTTPException(400, install_hint())
        s = store()
        s.set_faces_enabled(body.enabled)
        wake.set()
        return faces_status(s)

    # ---- people (naming faces) ---------------------------------------------------------

    from .people import MIN_PX, PROBABLY_SIM, Groups, Suggester

    face_groups = Groups()

    def faces_json(s, ids) -> list[dict]:
        info = s.face_info(ids)
        return [info[int(i)] for i in ids if int(i) in info]

    # ---- sharing with family (sharing.py): only on this computer ------------------------------

    share_dir = cfg.data_dir / "sharing-tmp"   # files made for download / uploaded for import, briefly
    SHARE_KEEP = 3600
    SHARE_MAX_UPLOAD = 256 * 1024 * 1024

    def share_file(token: str, suffix: str) -> Path:
        if not (len(token) == 32 and all(c in "0123456789abcdef" for c in token)):
            raise HTTPException(404, "no such file")
        return share_dir / f"{token}.{suffix}"

    def share_tidy() -> None:
        share_dir.mkdir(exist_ok=True)
        for f in share_dir.iterdir():
            try:
                if time.time() - f.stat().st_mtime > SHARE_KEEP:
                    f.unlink()
            except OSError:
                pass

    @app.get("/api/sharing")
    def sharing_state(request: Request):
        """What was imported from family members, and the name this library's exports are signed with."""
        require_local(request)
        from . import sharing
        s = store()
        return dict(sources=sharing.sources(s), from_name=sharing.share_name(s))

    @app.post("/api/sharing/export")
    def sharing_export(request: Request, body: ShareExportIn):
        """Make a bundle of what these people look like (and with `photos`, the decisions about their faces
        on photos) for download; encrypted with a made-up passphrase unless `encrypt` is off."""
        require_local(request)
        from . import sharing
        s = store()
        people = [s.person(int(i)) for i in body.person_ids]
        if not people or None in people:
            raise HTTPException(400, "choose the people to share")
        share_tidy()
        token = secrets.token_hex(16)
        phrase = sharing.new_passphrase() if body.encrypt else None
        try:
            done = sharing.export_looks(s, share_file(token, "out"), [p["name"] for p in people],
                                        from_name=body.from_name, passphrase=phrase, photos=body.photos)
        except ValueError as e:
            raise HTTPException(400, str(e))
        slug = "".join(c if c.isalnum() else "-" for c in done["sender"].lower()).strip("-") or "faces"
        name = f"{slug}-{time.strftime('%Y-%m-%d')}{sharing.SUFFIX}" + (".age" if phrase else "")
        return dict(token=token, filename=name, passphrase=phrase, people=done["people"], photos=done["photos"],
                    sender=done["sender"])

    @app.get("/api/sharing/export/{token}/{filename}")
    def sharing_download(request: Request, token: str, filename: str):
        require_local(request)
        path = share_file(token, "out")
        if not path.exists() or not filename.endswith((".pe-share.zip", ".pe-share.zip.age")) or "/" in filename:
            raise HTTPException(404, "no such file (they are kept for an hour)")
        return FileResponse(path, media_type="application/octet-stream", filename=filename,
                            headers={"Cache-Control": "no-store"})

    @app.post("/api/sharing/upload")
    async def sharing_upload(request: Request):
        """A bundle to import, as the request body; kept briefly for the import steps that follow."""
        require_local(request)
        from .sharing import AGE_MAGIC
        share_tidy()
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > SHARE_MAX_UPLOAD:
                raise HTTPException(413, "that file is far too big for a shared-faces file")
        token = secrets.token_hex(16)
        share_file(token, "in").write_bytes(bytes(data))
        return dict(token=token, encrypted=bytes(data[:len(AGE_MAGIC)]) == AGE_MAGIC)

    @app.post("/api/sharing/import")
    def sharing_import(request: Request, body: ShareImportIn):
        """Import an uploaded bundle: first with dry_run (what would happen, which names wait for a
        decision), then for real."""
        require_local(request)
        from . import sharing
        path = share_file(body.token, "in")
        if not path.exists():
            raise HTTPException(404, "the file is no longer here: choose it again")
        s = store()
        try:
            stats = sharing.import_bundle(s, path, same=body.same, separate=body.separate, dry_run=body.dry_run,
                                          passphrase=body.passphrase, trust=body.trust)
        except sharing.NeedsPassphrase as e:
            raise HTTPException(400, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not body.dry_run:
            path.unlink(missing_ok=True)
        stats["text"] = sharing.describe_import(stats, body.dry_run)
        return stats

    @app.delete("/api/sharing/sources/{source_id}")
    def sharing_forget(request: Request, source_id: int):
        """Take away everything imported from this family member."""
        require_local(request)
        from . import sharing
        s = store()
        row = s.conn.execute("SELECT annotator FROM share_sources WHERE id = ?", (source_id,)).fetchone()
        if not row:
            raise HTTPException(404, "nothing imported from them")
        return dict(forgotten=sharing.forget_source(s, row[0]))

    @app.get("/api/people")
    def people_list(request: Request):
        s = store()
        from .profile import covers
        from .sharing import origins

        people = s.people()
        cover = covers(s)                         # a good, recent face (see facequality)
        _, shared_from = origins(s)
        for p in people:
            p["cover"] = cover.get(p["id"], p["cover"])
            p["from"] = shared_from.get(p["id"])
        return dict(people=people, counts=s.face_counts(), enabled=s.faces_enabled(), can_manage=is_local(request),
                    groups=[dict(name=g, count=n) for g, n in s.person_groups()],
                    splits=sum(1 for x in s.name_splits() if not x["conflict"]))

    @app.get("/api/people/splits")
    def name_splits():
        """Names with a note in brackets, and how they would be split into a name and a group or note."""
        return dict(items=store().name_splits())

    @app.post("/api/people/splits")
    def apply_name_splits(body: NameSplitsIn):
        s = store()
        try:
            n = s.split_names([it.model_dump() for it in body.items])
        except ValueError as e:
            s.conn.rollback()
            raise HTTPException(409, str(e))
        s.commit()
        return dict(split=n)

    @app.get("/api/people/groups")
    def people_groups(offset: int = 0, limit: int = 6, small: bool = False, regroup: bool = False,
                      shown: int = 60, hide_suggested: bool = False):
        """Groups of unnamed faces, biggest first. `hide_suggested`: leave out the faces offered on the
        Suggestions tab (they look like someone named), so the people not named yet come first."""
        from .people import probable, without
        s = store()
        groups, n_small = face_groups.get(s, min_px=0 if small else MIN_PX, force=regroup)
        hidden = 0
        if hide_suggested:
            groups, hidden = without(groups, probable(s).by_face)
        page = groups[max(0, offset): max(0, offset) + max(1, min(limit, 100))]
        sugg = Suggester.load(s) if page else None
        names = {p["id"]: p["name"] for p in s.people()} if page else {}
        from .sharing import origins
        _, shared_from = origins(s) if page else ({}, {})
        out = []
        for g in page:
            show = g[: max(1, min(shown, 200))]
            best = None
            if sugg is not None:
                hit = sugg.best(s.face_embeddings(show[:20]), face_ids=show[:20])
                if hit:
                    best = dict(id=hit[0], name=names.get(hit[0]), sim=round(hit[1], 3), **{"from": shared_from.get(hit[0])})
            out.append(dict(size=len(g), faces=faces_json(s, show), suggest=best))
        return dict(groups=out, total=len(groups), small=n_small, hidden=hidden,
                    singles=sum(len(g) == 1 for g in groups), counts=s.face_counts())

    @app.get("/api/photos/{image_id}/faces")
    def photo_faces(image_id: int):
        """The faces in a photo: who they are, or who they look like."""
        from .people import probable

        from .sharing import origin, origins

        s = store()
        ids = s.faces_in_image(image_id)
        prob = probable(s) if ids else None
        guess = prob.by_face if ids else {}
        sources, shared_from = origins(s) if ids else ({}, {})
        names = dict(s.person_names())
        notes = dict(s.conn.execute("SELECT id, note FROM people WHERE note IS NOT NULL"))
        out = []
        for f in faces_json(s, ids):
            f["name"] = names.get(f["person_id"]) if f["status"] == "named" else None
            f["note"] = notes.get(f["person_id"]) if f["status"] == "named" else None
            g = guess.get(f["id"]) if f["status"] is None else None
            f["suggest"] = dict(id=g[0], name=names.get(g[0]), sim=g[1], probable=g[1] >= PROBABLY_SIM,
                                **{"from": origin(prob, sources, shared_from, f["id"], g[0])}) if g else None
            out.append(f)
        return dict(faces=out, enabled=s.faces_enabled())

    @app.get("/api/people/suggestions")
    def suggestions():
        """People with unnamed faces that look like them (to confirm), most first."""
        from .people import probable

        from .sharing import origin, origins

        s = store()
        prob = probable(s)
        sources, shared_from = origins(s)
        counts: dict[int, list] = {}
        froms: dict[int, set[str]] = {}
        for fid, (pid, sim, _) in prob.by_face.items():
            c = counts.setdefault(pid, [0, fid, sim])
            c[0] += 1
            if sim > c[2]:
                c[1], c[2] = fid, sim
            who = origin(prob, sources, shared_from, fid, pid)
            if who:
                froms.setdefault(pid, set()).update(who.split(", "))
        names = dict(s.person_names())
        people = [dict(id=pid, name=names[pid], count=n, cover=cover,
                       **{"from": ", ".join(sorted(froms[pid])) if pid in froms else None})
                  for pid, (n, cover, _) in counts.items() if pid in names]
        return dict(people=sorted(people, key=lambda p: -p["count"]), total=sum(p["count"] for p in people))

    @app.get("/api/people/{person_id}/suggestions")
    def person_suggestions(person_id: int, offset: int = 0, limit: int = 60):
        """Unnamed faces that look like this person, newest photos first."""
        from .people import probable

        s = store()
        person = s.person(person_id)
        if person is None:
            raise HTTPException(404, "no such person")
        from .sharing import origin, origins

        prob = probable(s)
        sources, shared_from = origins(s)
        sims = dict(prob.for_person(person_id))
        faces = faces_json(s, list(sims))
        for f in faces:
            f["sim"] = sims[f["id"]]
            f["from"] = origin(prob, sources, shared_from, f["id"], person_id)
        faces.sort(key=lambda f: (f["taken"] or "", f["id"]), reverse=True)
        return dict(person=person, total=len(faces),
                    faces=faces[max(0, offset): max(0, offset) + max(1, min(limit, 1000))])

    @app.post("/api/people/reject")
    def reject_faces(body: RejectIn):
        s = store()
        if s.person(body.person_id) is None:
            raise HTTPException(404, "no such person")
        s.reject_faces(body.face_ids, body.person_id)
        s.commit()
        return {"ok": True}

    @app.get("/api/people/{person_id}/profile")
    def person_profile(person_id: int, probable: bool = False):
        """Timeline, people often with, activities, places, events and photos per year; `probable`:
        also the photos where they are probably (unnamed faces recognised as them)."""
        from . import events, profile
        from .people import probable as probable_matches

        s = store()
        out = profile.profile(s, person_id, pt=photo_themes(s), ev=events.compute(s),
                              probable=probable_matches(s) if probable else None)
        if out is None:
            raise HTTPException(404, "no such person")
        info = {f["id"]: f for f in faces_json(s, [t["face_id"] for t in out["timeline"]])}
        out["timeline"] = [dict(info.get(t["face_id"], {}), **t) for t in out["timeline"]]   # + box, for showing
        return out

    @app.get("/api/people/{person_id}/faces")
    def person_faces(person_id: int, offset: int = 0, limit: int = 200):
        s = store()
        person = s.person(person_id)
        if person is None:
            raise HTTPException(404, "no such person")
        ids = s.person_face_ids(person_id)
        return dict(person=person, total=len(ids),
                    faces=faces_json(s, ids[max(0, offset): max(0, offset) + max(1, min(limit, 1000))]))

    @app.post("/api/people/label")
    def label_faces(body: LabelFacesIn):
        s = store()
        try:
            person_id = None
            if body.status == "named":
                person_id = s.person_id(body.name or "")
            n = s.label_faces(body.face_ids, None if body.status == "clear" else body.status, person_id)
        except ValueError as e:
            raise HTTPException(400, str(e))
        s.commit()
        if body.leftover:
            face_groups.split_off(body.leftover)
        return dict(labelled=n, person_id=person_id)

    @app.patch("/api/people/{person_id}")
    def rename_person(person_id: int, body: PersonPatch):
        s = store()
        if s.person(person_id) is None:
            raise HTTPException(404, "no such person")
        try:
            pid = s.rename_person(person_id, body.name) if body.name is not None else person_id
        except ValueError as e:
            raise HTTPException(400, str(e))
        if body.note is not None or body.groups is not None:
            s.update_person(pid, note=body.note, groups=body.groups)
        s.commit()
        return dict(id=pid, merged=pid != person_id, person=s.person(pid))

    @app.delete("/api/people/{person_id}")
    def delete_person(person_id: int):
        s = store()
        if s.person(person_id) is None:
            raise HTTPException(404, "no such person")
        s.delete_person(person_id)
        s.commit()
        return {"ok": True}

    @app.get("/faces/crop/{face_id}")
    def face_crop(face_id: int, request: Request):
        from .faces import crop_path

        path = crop_path(cfg.data_dir, face_id)
        if not path.exists():
            raise HTTPException(404, "no such face")
        return cached_file(path, request)

    @app.post("/api/settings")
    def set_settings(body: SettingsIn, request: Request):
        """Library settings (this computer only)."""
        require_local(request)
        s = store()
        if body.sail_codes is not None:
            s.set_sail_codes(body.sail_codes)
        if body.update_check is not None:
            s.set_update_check(body.update_check)
        return dict(sail_codes=s.sail_codes_enabled(), update_check=s.update_check_enabled())

    @app.post("/api/rescan")
    def rescan():
        wake.set()
        return {"ok": True}

    @app.post("/api/retry")
    def retry(request: Request):
        """Queue the files that failed again (this computer only), e.g. after an update that handles them."""
        require_local(request)
        n = store().retry_failed()
        wake.set()
        return {"queued": n}

    def search_json(text: str | None, res) -> dict:
        from .query import to_json

        return dict(query=text, interpretation=to_json(res.query), semantic_text=res.semantic_text,
                    note=res.note, mode=res.mode, date_label=res.date_label, undated_excluded=res.undated_excluded,
                    camera_label=res.camera_label, near=res.near, people=res.people,
                    negations=[vars(n) for n in res.negations],
                    hidden=[hit_json(h) for h in res.hidden], hidden_total=res.hidden_total,
                    facets=res.facets, refine=res.refine.to_json() if res.refine else None, event=res.event,
                    hits=[hit_json(h) for h in res.hits])

    def parse_refine(raw):
        from .facets import Refine

        if not raw:
            return None
        try:
            return Refine.from_json(json.loads(raw) if isinstance(raw, str) else raw)
        except (ValueError, TypeError, AttributeError) as e:
            raise HTTPException(400, f"bad refine: {e}") from None

    @app.get("/api/search")
    def search(q: str = "", k: int = 60, lang: str = "auto", text_only: bool = False, dates: bool = True,
               probable: bool = False, refine: str | None = None, unlocated: bool = False):
        """`refine`: JSON {"people": [ids], "period": "2024-07", "places": [...], "folders": [...]}."""
        from .search import run_search

        q = q.strip()
        if lang not in ("auto", "en", "fi", "sv"):
            raise HTTPException(400, f"unknown language {lang!r}")
        picked = parse_refine(refine)
        if not q and not picked:
            raise HTTPException(400, "empty query")
        # browsing (no words, only what was picked: a folder, an event) may go through a whole big folder;
        # a search's results that far down no longer match anyway
        res = run_search(store(), embedder(), q, max(1, min(k, 1000 if q else BROWSE_MAX)), lang=lang, text_only=text_only,
                         use_dates=dates, probable=probable, refine=picked, unlocated=unlocated)
        return search_json(q, res)

    @app.post("/api/search")
    def search_structured(body: SearchIn):
        """Search from an already interpreted query (the `interpretation` of a GET /api/search, edited)."""
        from .query import from_json
        from .search import execute

        try:
            q = from_json(body.query)
        except (ValueError, TypeError) as e:
            raise HTTPException(400, f"bad query: {e}") from None
        picked = parse_refine(body.refine)
        return search_json(None, execute(store(), embedder(), q, max(1, min(body.k, 1000)), refine=picked))

    @app.get("/api/photos/{image_id}")
    def photo(image_id: int):
        from . import events

        s = store()
        p = s.photo(image_id)
        if p is None:
            raise HTTPException(404, "no such photo")
        p.pop("thumb", None)
        pt = photo_themes(s)
        p["themes"] = [dict(key=k, label=themes.LABEL[k], p=round(v, 3)) for k, v in pt.of(image_id)] if pt else []
        ev = events.compute(s)
        eid = ev.event_of.get(image_id)
        if eid:
            e = ev.by_id[eid]
            p["event"] = dict(id=eid, label=e.label(), first=e.image_ids[0] == image_id,
                              trip=dict(id=e.trip, label=ev.by_id[e.trip].label()) if e.trip else None)
        p["copies"] = s.copies(image_id)  # the same picture in other folders
        return p

    @app.get("/api/photos/{image_id}/similar")
    def similar(image_id: int, k: int = 60):
        emb = embedder()
        s = store()
        vec = s.embedding_for_image(image_id, emb.key)
        if vec is None:
            raise HTTPException(404, "photo has no embedding yet")
        return dict(hits=[hit_json(h) for h in s.search(vec, emb.key, max(1, min(k, 1000)), exclude_id=image_id)])

    @app.post("/api/photos/{image_id}/tags")
    def add_tag(image_id: int, tag: TagIn):
        s = store()
        p = s.photo(image_id)
        if p is None or not p["content_hash"]:
            raise HTTPException(404, "photo not found or not indexed yet")
        try:
            t = s.add_tag(p["content_hash"], tag.value, kind=tag.kind, region=tag.region)
        except ValueError as e:
            raise HTTPException(400, str(e))
        s.commit()
        return t

    @app.delete("/api/tags/{tag_id}")
    def delete_tag(tag_id: str):
        s = store()
        if not s.delete_tag(tag_id):
            raise HTTPException(404, "no such tag")
        s.commit()
        return {"ok": True}

    @app.put("/api/photos/{image_id}/caption")
    def set_caption(image_id: int, body: CaptionIn):
        s = store()
        p = s.photo(image_id)
        if p is None or not p["content_hash"]:
            raise HTTPException(404, "photo not found or not indexed yet")
        s.set_caption(p["content_hash"], body.text)
        s.commit()
        return {"ok": True}

    # ---- images ------------------------------------------------------------------

    def cached_file(path: Path, request: Request, **kw) -> Response:
        """An image the browser may keep but must check again each time ("no-cache"; answered with
        304 Not Modified when unchanged). Its URL names a photo by number, and the same number can
        be another photo later: another index served at this address, a photo removed and its
        number reused, an edited file."""
        st = path.stat()
        etag = '"' + hashlib.md5(f"{path}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:20] + '"'
        headers = {"Cache-Control": "private, no-cache", "ETag": etag}
        if etag in [t.strip() for t in request.headers.get("if-none-match", "").split(",")]:
            return Response(status_code=304, headers=headers)
        return FileResponse(path, headers=headers, **({"media_type": "image/jpeg"} | kw))

    @app.get("/thumbs/{image_id}")
    def thumb(image_id: int, request: Request):
        p = store().photo(image_id)
        if p is None or not p["thumb"] or not Path(p["thumb"]).exists():
            raise HTTPException(404, "no thumbnail")
        return cached_file(Path(p["thumb"]), request)

    @app.get("/preview/{image_id}")
    def preview(image_id: int, request: Request):
        s = store()
        p = s.photo(image_id)
        if p is None:
            raise HTTPException(404, "no such photo")
        if p["content_hash"]:
            dest = cfg.data_dir / images.thumb_rel_path(p["content_hash"]).replace("thumbs/", "previews/", 1)
            if dest.exists():
                return cached_file(dest, request)
            src = s.original_path(image_id)
            if src and os.path.exists(src):
                try:
                    rgb, _ = images.open_rgb(Path(src))
                    images.save_resized(rgb, dest, images.PREVIEW_SIZE, quality=85)
                    return cached_file(dest, request)
                except Exception:
                    pass
        if p["thumb"] and Path(p["thumb"]).exists():  # original offline: fall back to the thumbnail
            return cached_file(Path(p["thumb"]), request)
        raise HTTPException(404, "original not available")

    @app.get("/original/{image_id}")
    def original(image_id: int, request: Request):
        src = store().original_path(image_id)
        if not src or not os.path.exists(src):
            raise HTTPException(404, "original not available (library offline?)")
        return cached_file(Path(src), request, media_type=None, filename=os.path.basename(src))

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        traceback.print_exc()
        return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)

    return app
