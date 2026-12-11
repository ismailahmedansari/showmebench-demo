"""ShowMe-Bench demo server: pick a curated example or upload photos, type a request, run every model, see each answer
drawn on the photos, the verdicts and the best model; plus the Results view (the frozen test-set numbers).

  SHOWME_BENCH=<checkout> python -I demo/server.py [--port 8801] [--key-file PATH] [--demo-cap 5]
                                          [--colab-url URL --colab-token T] [--no-local-worker] [--fake]
                                          [--public [--allow-host PATTERN] [--allow-origin ORIGIN]]
  SHOWME_BENCH=<checkout> python -I demo/server.py live on|off|status [--cache DIR]
  SHOWME_BENCH=<checkout> python -I demo/server.py export-static OUTDIR [--api URL] [--saved]

python: the ShowMe-Bench checkout's environment (it has the benchmark's dependencies). The checkout is found by
bench.py and only read; everything the demo writes goes under demo/.cache.

Models (contestants), each through the benchmark's own prompt (tools/infer/prompts.py) and strict parser (parse.py):
  * Qwen3-VL-4B on this Mac: a local worker process (demo/worker.py --engine mps, in ~/.showme-demo/venv),
    started by this server when that environment exists;
  * all five registered open models on the Colab A100 worker (worker.py --engine cuda, HFAdapter) once its tunnel URL
    and token are given (flags or, on localhost, the page); when connected it also serves Qwen3-VL-4B;
  * Claude Sonnet 5.5 and Claude Opus 5.5 through the live API (claude_api.py), with the key file;
  * --fake adds two deterministic FakeAdapter stand-ins, labelled FAKE (tests and offline checks only).
Grader for uploads: claude_api (Opus 5.5, blind labels). Verdicts: scoring.py (metrics.score_variant). Right answers
for the examples: catalog.py (S2 dev labels). Results view (GET /api/results): results.py, read from the committed
ledger report/NUMBERS.json (numbers only: no photo, no model call).

Safety: binds 127.0.0.1 only; the Host header must be this server's; POSTs need the X-ShowMe-Demo header and, when
they carry an Origin, this server's own origin or an allowed one (no other site can trigger a paid run); dev photos
only from the catalog; uploads pass guard.py (test photos refused); every paid run needs the page's confirmation of
its worst-case cost and stays within the demo cap and the project budget. Errors are logged here, never shown.

--public (for a tunnel such as `cloudflared tunnel --url http://127.0.0.1:8801`): still binds 127.0.0.1; also
answers Host names matching --allow-host (default *.trycloudflare.com) and CORS for the exact --allow-origin origins
(the static page on GitHub Pages). The live part starts OFF and follows the flag file `live_on` in the cache
directory (`server.py live on|off`), checked on every request: while off, every live endpoint answers 503 and only
the page, /api/results and /api/status work. Public mode also refuses POST /api/colab, limits uploads (8 photos,
10 MB each, 500 MB stored in total, deleted after 24 h, kept apart from local uploads), runs at most two runs at once
(429 otherwise) and lists in Saved only the runs saved before it started plus the visitor's own.
"""
import argparse
import atexit
import base64
import fnmatch
import json
import logging
import os
import random
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench import BENCH  # noqa: E402  (the ShowMe-Bench checkout, read only; puts its tools on the path)
import api_runner as AR  # noqa: E402
import catalog as CAT  # noqa: E402
import claude_api as CL  # noqa: E402
import guard as G  # noqa: E402
import models as MREG  # noqa: E402
import results as RES  # noqa: E402
import run_matrix as RM  # noqa: E402
import scoring as SCO  # noqa: E402

log = logging.getLogger("showme-demo")
DEFAULT_PORT, WORKER_PORT = 8801, 8802
RESERVED_PORTS = {8080, 8765, 8766, 8777, 8780}     # Label Studio, delivery panel, watermark skill, garment viewer
DEMO_PY = Path.home() / ".showme-demo/venv/bin/python"
STATIC = HERE / "static"
STATIC_FILES = {"index.html": "text/html; charset=utf-8", "app.js": "text/javascript; charset=utf-8",
                "results.js": "text/javascript; charset=utf-8", "style.css": "text/css; charset=utf-8"}
SCOPES = ("whole", "whole named line")
OPEN_KEYS = MREG.TIE_ORDER
CLAUDE_KEYS = ("claude_sonnet55", "claude_opus55")
FAKES = {"fake_json": dict(model="qwen3vl8b", fmt="json", seed=590, display="FAKE stand-in A (not a model)"),
         "fake_native": dict(model="migician", fmt="native", seed=591, display="FAKE stand-in B (not a model)")}
MAX_REQUEST_CHARS, MAX_NOUN_CHARS, MAX_GALLERY = 400, 60, 8

# what visitors read when something fails (the details go to the server log only)
COULD_NOT_RUN = "Could not run this model."
COULD_NOT_LOAD = "Could not load this right now."
RUN_FAILED = "Something went wrong with this run; please run it again."
GRADER_FAILED = "Claude Opus 5.5 could not grade this run."
SPEND_CAPPED = "The demo's spending cap for Claude is reached; the other models still run."
OFFLINE = "The live demo is offline right now."
BUSY = "Busy, try again in a minute."
TOO_MANY = f"Only the first {MAX_GALLERY} photos were used."

# public mode (a tunnel to this Mac during the presentation)
LIVE_FLAG = "live_on"                      # in the cache directory; present = the live demo is on
DEFAULT_ALLOW_HOSTS = ("*.trycloudflare.com",)
PUBLIC_MAX_RUNS = 2
PUBLIC_PHOTO_BYTES = 10 * 2 ** 20          # per uploaded photo
PUBLIC_UPLOAD_CAP = 500 * 2 ** 20          # all stored public uploads together
PUBLIC_UPLOAD_TTL_S = 24 * 3600
PUBLIC_UPLOAD_BODY = 16 * 2 ** 20          # one upload request (the page sends one photo per request)
PUBLIC_BODY = 2 ** 20                      # any other POST
LOCAL_BODY = 60 * 2 ** 20
DRAIN_MAX = 128 * 2 ** 20                  # a larger refused body is not read at all: the connection just closes
LIVE_GET = ("/api/examples", "/api/product", "/api/runs", "/api/run", "/api/scoreboard")
LIVE_POST = ("/api/upload", "/api/estimate", "/api/run")
SERVER_CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
              "connect-src 'self'; frame-ancestors 'none'")
SERVER_CONFIG_JS = b'window.SHOWME_API = "";\nwindow.SHOWME_STATIC = false;\n'


class BadRequest(Exception):
    pass


class Busy(Exception):
    pass


def live_flag(cache=None):
    return Path(cache or CAT.CACHE) / LIVE_FLAG


def results_payload():
    """The Results view (results.py): the frozen benchmark numbers, read from report/NUMBERS.json on every request so
    the page always shows exactly what the committed ledger (and so the report) says. Numbers only, no photos."""
    cfg = AR.load_config()
    return RES.build({**MREG.DISPLAY, **{k: cfg["models"][k]["display"] for k in CLAUDE_KEYS}})


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def run_row(r):
    """One line of the Saved list (the live server and the static site's saved runs use the same shape)."""
    return dict(id=r["id"], created=r["created"], status=r["status"], request=r["input"]["request"],
                noun=r["input"]["noun"], product_id=r["input"].get("product_id"),
                cover=r["input"]["photos"][0]["sha256"], n_photos=len(r["input"]["photos"]),
                models=[c["display"] for c in r["contestants"].values()],
                best=[r["contestants"][k]["display"] for k in r.get("best") or [] if k in r["contestants"]],
                best_is_correct=bool(r.get("best_is_correct")),
                reference=(r.get("reference") or {}).get("kind"), cost_usd=r.get("cost_usd", 0))


def visitor_view(run):
    """A saved run as the page may show it: runs saved by older versions can hold tracebacks and exception texts;
    those become the plain messages (the details stay in the server log)."""
    run.pop("trace", None)
    if run.get("error"):
        run["error"] = RUN_FAILED
    for c in (run.get("contestants") or {}).values():
        if c.get("error"):
            c["error"] = COULD_NOT_RUN
    crit = run.get("critic") or {}
    if crit.get("error") and crit["error"] not in (SPEND_CAPPED, GRADER_FAILED):
        crit["error"] = GRADER_FAILED
    return run


# ---------------------------------------------------------------------------------------------- workers

class WorkerClient:
    def __init__(self, url, token, timeout=1200):
        self.url, self.token, self.timeout = url.rstrip("/"), token, timeout

    def _call(self, path, body=None, timeout=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method="POST" if body is not None else "GET",
                                     headers={"Authorization": f"Bearer {self.token}",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read()).get("error")
            except Exception:  # noqa: BLE001
                msg = None
            raise RuntimeError(f"worker HTTP {e.code}: {msg or e.reason}") from None

    def health(self):
        return self._call("/health", timeout=15)

    def generate(self, model, prompt, photos, poll_s=1.5):
        """Submit, then poll the job: every HTTP call stays short (tunnels end long responses)."""
        jid = self._call("/generate", dict(model=model, prompt=prompt, photos=photos), timeout=300)["job"]
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.timeout:
            job = self._call(f"/job/{jid}", timeout=60)
            if job["status"] == "done":
                return dict(raw=job["raw"], meta=job.get("meta") or {})
            if job["status"] == "error":
                raise RuntimeError(f"worker: {job.get('error')}")
            time.sleep(poll_s)
        raise RuntimeError(f"worker job still {job['status']} after {self.timeout} s")


class LocalWorker:
    """The Mac worker process (Qwen3-VL-4B on the Apple GPU), started and stopped with this server."""

    def __init__(self, port=WORKER_PORT, python=DEMO_PY):
        self.port, self.python = port, Path(python)
        self.token = secrets.token_urlsafe(24)
        self.proc, self.state, self.error = None, "off", None
        self.client = WorkerClient(f"http://127.0.0.1:{port}", self.token)

    def start(self):
        if not self.python.exists():
            self.state, self.error = "missing", f"model environment not found ({self.python})"
            log.warning("local worker: %s", self.error)
            return
        env = dict(os.environ, SHOWME_BENCH=str(BENCH), SHOWME_WORKER_TOKEN=self.token, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   HF_HUB_DISABLE_TELEMETRY="1", PYTORCH_ENABLE_MPS_FALLBACK="1")
        log = open(CAT.CACHE / "local_worker.log", "a")
        self.proc = subprocess.Popen([str(self.python), "-I", str(HERE / "worker.py"), "--engine", "mps", "--port",
                                      str(self.port), "--images", str(CAT.IMAGES), "--parent-pid", str(os.getpid())],
                                     env=env, stdout=log, stderr=log)
        atexit.register(self.stop)
        self.state = "starting"
        threading.Thread(target=self._wait, daemon=True).start()

    def _wait(self):
        for _ in range(120):
            if self.proc.poll() is not None:
                self.state, self.error = "failed", f"worker exited ({self.proc.returncode}); see .cache/local_worker.log"
                log.warning("local worker: %s", self.error)
                return
            try:
                self.client.health()
                self.state = "ready"
                return
            except Exception:  # noqa: BLE001
                time.sleep(1)
        self.state, self.error = "failed", "worker did not answer within 2 minutes"
        log.warning("local worker: %s", self.error)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


# ---------------------------------------------------------------------------------------------- the demo

class Demo:
    def __init__(self, args):
        self.args = args
        self.public = bool(getattr(args, "public", False))
        self.max_runs = PUBLIC_MAX_RUNS if self.public else 1
        self.max_photo_bytes = PUBLIC_PHOTO_BYTES if self.public else G.MAX_BYTES
        CAT.CACHE.mkdir(parents=True, exist_ok=True)
        gold_dir = None if args.no_gold else CAT.build_gold(CAT.CACHE / "s2dev")     # honours --cache
        self.cat = CAT.Catalog(gold_dir=gold_dir)
        self.cfg = AR.load_config()
        # demo spend is written to the demo's own ledger; the benchmark's ledger is only read (project budget)
        self.spend = CL.Spend(self.cfg, args.demo_cap, Path(args.ledger) if args.ledger else CAT.CACHE / "spend.jsonl",
                              project_ledger=AR.LEDGER)
        self.key_file = args.key_file
        self.client_fn = CL.make_client_fn(self.key_file)
        self.index = G.PhotoIndex(dict(test=self.cat.test_files, unexposed_dev=self.cat.unexposed_dev_files),
                                  CAT.CACHE / "refuse_phash.json")
        threading.Thread(target=self.index.build, daemon=True).start()
        # public uploads live in their own folder: they are pruned after 24 h and never mix with local ones
        self.uploads_dir = CAT.CACHE / ("uploads_public" if self.public else "uploads")
        self.runs_dir = CAT.CACHE / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.upload_lock = threading.Lock()
        if self.public:
            self.prune_uploads()
        self.uploads = self._load_uploads()
        # public Saved list: the runs saved before this server started (examples only) plus the visitor's own
        self.listed_before = {f.stem for f in self.runs_dir.glob("*.json")} if self.public else None
        self.lock = threading.RLock()   # guards every change to a running run and every save of it
        self.active = {}                # run id -> its worst-case Claude cost (pledged against the spend cap)
        self.pool = ThreadPoolExecutor(max_workers=8)
        self.local = LocalWorker(python=args.worker_python)
        if not args.no_local_worker:
            self.local.start()
        else:
            self.local.state = "disabled"
        self.colab = None
        self.colab_models, self.colab_error = [], None
        if args.colab_url:
            self.connect_colab(args.colab_url, args.colab_token or "")
        if self.public:
            threading.Thread(target=self._prune_loop, daemon=True).start()

    # ---------------------------------------------------------------- photos
    def _load_uploads(self):
        out = {}
        for f in self.uploads_dir.glob("*.json") if self.uploads_dir.exists() else []:
            try:
                m = json.loads(f.read_text())
            except ValueError:
                continue
            if Path(m["file"]).exists():
                out[m["sha256"]] = m
        return out

    def prune_uploads(self, now_s=None):
        """Public mode: delete stored uploads (photo + record) older than 24 h."""
        cutoff = (now_s or time.time()) - PUBLIC_UPLOAD_TTL_S
        with self.upload_lock:
            for f in self.uploads_dir.glob("*") if self.uploads_dir.exists() else []:
                try:
                    if f.suffix in (".jpg", ".json") and f.stat().st_mtime < cutoff:
                        f.unlink()
                except OSError:
                    continue
            for sha in [k for k, m in getattr(self, "uploads", {}).items() if not Path(m["file"]).exists()]:
                self.uploads.pop(sha, None)

    def _prune_loop(self):
        while True:
            time.sleep(600)
            try:
                self.prune_uploads()
            except Exception:  # noqa: BLE001
                log.exception("pruning uploads failed")

    def _uploads_bytes(self):
        return sum(f.stat().st_size for f in self.uploads_dir.glob("*.jpg"))

    def _keep_within_cap(self, rec):
        """Public mode: a new upload that would take the stored uploads past the cap is deleted and refused; a repeat
        of a stored one is kept and its 24 h start again."""
        f = Path(rec["file"])
        with self.upload_lock:
            if rec["sha256"] in self.uploads:
                for x in (f, self.uploads_dir / f"{rec['sha256']}.json"):
                    if x.exists():
                        os.utime(x)
                return
            if self._uploads_bytes() > PUBLIC_UPLOAD_CAP:
                f.unlink(missing_ok=True)
                raise G.Refused("Upload space is full right now; try one of the examples.")

    def photo(self, sha):
        """{sha256, wh, file, rel|None, source} for a dev photo or an accepted upload, else None."""
        ph = self.cat.photos.get(sha)
        if ph:
            return dict(sha256=sha, wh=list(ph["wh"]), file=ph["file"], rel=ph["rel"], source="dev")
        up = self.uploads.get(sha)
        if up:
            return dict(sha256=sha, wh=list(up["wh"]), file=up["file"], rel=None, source="upload")
        return None

    def upload(self, items):
        if not isinstance(items, list):
            raise BadRequest("photos must be a list")
        ok, refused = [], []
        if self.public:
            self.prune_uploads()
        for it in items[:MAX_GALLERY]:
            it = it if isinstance(it, dict) else {}
            name = str(it.get("name", "photo"))[:80]
            try:
                data = base64.b64decode(it.get("data_b64") or "", validate=True)
                rec = G.check_and_store(data, self.cat.test_hashes, self.index, self.cat.photos, self.uploads_dir,
                                        unexposed_dev=self.cat.unexposed_dev_hashes, max_bytes=self.max_photo_bytes)
                if self.public and rec["source"] == "upload":
                    self._keep_within_cap(rec)
            except G.Refused as e:
                refused.append(dict(name=name, reason=str(e)))
                continue
            except Exception:  # noqa: BLE001 - one bad file never fails the batch
                log.exception("upload %r could not be read", name)
                refused.append(dict(name=name, reason="Could not read this file; use a JPEG, PNG or WebP photo."))
                continue
            if rec["source"] == "upload":
                (self.uploads_dir / f"{rec['sha256']}.json").write_text(json.dumps(rec))
                self.uploads[rec["sha256"]] = rec
            ok.append(dict(sha256=rec["sha256"], wh=rec["wh"], source=rec["source"], name=name))
        return dict(photos=ok, refused=refused, note=TOO_MANY if len(items) > MAX_GALLERY else None)

    # ---------------------------------------------------------------- models
    def connect_colab(self, url, token):
        """Swap in a new Colab worker only once it answers; a failed attempt keeps the current one (runs in flight
        hold their own client either way)."""
        try:
            if not url.startswith("https://") and not url.startswith("http://127.0.0.1"):
                raise ValueError("the tunnel URL must start with https://")
            c = WorkerClient(url, token)
            h = c.health()
            self.colab, self.colab_models = c, [m for m in h.get("models", []) if m in OPEN_KEYS]
            self.colab_info = dict(url=url, device=h.get("device"), engine=h.get("engine"), gpu=h.get("gpu"),
                                   attention=h.get("attention", "exact"))
            self.colab_error = None
        except Exception as e:  # noqa: BLE001
            self.colab_error = f"{type(e).__name__}: {e}"
        return self.colab_state()

    def colab_why(self):
        """The GPU worker is the benchmark runtime only on an A100 with the frozen (exact) attention."""
        info = getattr(self, "colab_info", None) or {}
        gpu, exact = info.get("gpu") or "", info.get("attention", "exact") == "exact"
        if exact and (not gpu or "A100" in gpu):
            return "GPU worker (benchmark runtime)"
        name = gpu.replace("NVIDIA ", "") or "GPU"
        return f"GPU worker ({name}{', memory-saving attention' if not exact else ''}; not the benchmark runtime)"

    def colab_state(self):
        return dict(connected=self.colab is not None, models=self.colab_models, error=self.colab_error,
                    url=(self.colab_info["url"] if self.colab else None))

    def claude_ready(self):
        return CL.credentials_available(self.key_file)

    def contestants(self):
        out = []
        for k in OPEN_KEYS:
            fmt = MREG.MODELS[k]["fmt"]
            if self.colab and k in self.colab_models:
                out.append(dict(key=k, display=MREG.DISPLAY[k], host="colab", fmt=fmt, available=True,
                                why=self.colab_why()))
            elif k in ("qwen3vl4b",) and self.local.state in ("ready", "starting"):
                out.append(dict(key=k, display=MREG.DISPLAY[k], host="mac", fmt=fmt, available=self.local.state == "ready",
                                why="This Mac (not the benchmark's GPU runtime)" if self.local.state == "ready"
                                else "Starting"))
            else:
                out.append(dict(key=k, display=MREG.DISPLAY[k], host=None, fmt=fmt, available=False, why="Offline"))
        claude = self.claude_ready()
        for k in CLAUDE_KEYS:
            out.append(dict(key=k, display=self.cfg["models"][k]["display"], host="api", fmt="json", available=claude,
                            why="Anthropic API (paid)" if claude else "Needs API access"))
        if self.args.fake:
            for k, f in FAKES.items():
                out.append(dict(key=k, display=f["display"], host="fake", fmt=f["fmt"], available=True,
                                why="Stand-in, not a model"))
        return out

    def status(self):
        """What the page needs; no paths, error texts, tunnel URLs or budgets (the details are in the server log)."""
        claude = self.claude_ready()
        spend = {k: v for k, v in self.spend.status().items() if k != "budget_usd"}
        out = dict(live=True, public=self.public,
                   models=[{k: m[k] for k in ("key", "display", "host", "available", "why")} for m in self.contestants()],
                   critic=dict(available=claude, why=None if claude else "Needs API access"), spend=spend,
                   upload_check=dict(ready=self.index.ready.is_set() and not self.index.error,
                                     failed=bool(self.index.error)),
                   gold_stamp=self.cat.gold_stamp, running=len(self.active),
                   limits=dict(photos=MAX_GALLERY, photo_mb=self.max_photo_bytes // 2 ** 20))
        if self.public:
            out["colab"] = dict(form=False, connected=self.colab is not None)
        else:
            out["colab"] = dict(self.colab_state(), form=True)
        return out

    # ---------------------------------------------------------------- runs
    def _gallery(self, req):
        shas = req.get("photos") or []
        if not 1 <= len(shas) <= MAX_GALLERY or len(set(shas)) != len(shas):
            raise BadRequest(f"choose 1 to {MAX_GALLERY} different photos")
        gallery = [self.photo(s) for s in shas]
        if any(g is None for g in gallery):
            raise BadRequest("unknown photo (upload it again)")
        pid = req.get("product_id")
        if pid:
            prod = self.cat.products.get(pid)
            if prod is None or not set(shas) <= {p["sha256"] for p in prod["photos"]}:
                raise BadRequest("these photos do not belong to that product")
        for g in gallery:   # belt and braces: a test photo can never be part of a run
            if g["sha256"] in self.cat.test_hashes:
                raise BadRequest("test photo refused")
        return gallery

    def _plan(self, req):
        request = " ".join(str(req.get("request", "")).split())
        noun = " ".join(str(req.get("noun", "")).split()) or "the product"
        scope = req.get("scope")
        if not request or len(request) > MAX_REQUEST_CHARS:
            raise BadRequest(f"type a request (up to {MAX_REQUEST_CHARS} characters)")
        if len(noun) > MAX_NOUN_CHARS:
            raise BadRequest("product name too long")
        if scope not in SCOPES:
            raise BadRequest(f"scope must be one of {SCOPES}")
        gallery = self._gallery(req)
        avail = {c["key"]: c for c in self.contestants() if c["available"]}
        keys = [k for k in req.get("models") or [] if k in avail]
        if not keys:
            raise BadRequest("choose at least one available model")
        shas = [g["sha256"] for g in gallery]
        hidden = req.get("hidden") or []
        if not (isinstance(hidden, list) and len(hidden) <= MAX_GALLERY and all(isinstance(h, str) for h in hidden)):
            raise BadRequest("hidden must be a list of photo ids")
        gold = None
        if req.get("product_id"):
            g = self.cat.gold_for(req["product_id"], request, scope)
            if g and set(shas) <= set(g["photos"]):
                gold = g
        critic = bool(req.get("critic")) and self.claude_ready()
        sizes = [tuple(g["wh"]) for g in gallery]
        worst = 0.0
        for k in keys:
            if k in CLAUDE_KEYS:
                worst += CL.contestant_worst(self.cfg, k, RM.REGISTRY["one_step"]["prompt"]["json"](noun, request, scope),
                                             sizes)
        if critic:
            if gold is None:
                worst += CL.reference_worst(self.cfg, sizes)
            worst += CL.critique_worst(self.cfg, sizes, len(keys))
        clients = {k: (self.colab if avail[k]["host"] == "colab" else self.local.client if avail[k]["host"] == "mac"
                       else None) for k in keys}       # fixed for this run: a Colab reconnect never breaks it
        return dict(request=request, noun=noun, scope=scope, gallery=gallery, keys=keys, contestants=avail, gold=gold,
                    critic=critic, worst=round(worst, 4), hidden=[str(h) for h in hidden], clients=clients)

    def estimate(self, req):
        p = self._plan(req)
        return dict(worst_usd=p["worst"], worst_usd_rounded=CL.round_up_cents(p["worst"]), gold=p["gold"] is not None,
                    critic=p["critic"], models=p["keys"], spend=self.spend.status())

    def start(self, req):
        p = self._plan(req)
        if p["worst"] > 0:
            try:
                confirm = float(req.get("confirm_usd") or 0)
            except (TypeError, ValueError):
                confirm = 0.0
            if not (confirm + 1e-9 >= p["worst"]):          # NaN and anything short of the worst case fail here
                raise BadRequest(f"this run can cost up to ${p['worst']:.2f}; confirm it on the page first")
        with self.lock:
            if len(self.active) >= self.max_runs:
                raise Busy(BUSY)
            if p["worst"] > 0:     # runs still going pledge their whole worst case too (conservative: never past the cap)
                self.spend.check(p["worst"] + sum(self.active.values()))
            rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
            self.active[rid] = p["worst"]
        try:
            run = self._new_run(rid, req, p)
            self.save(run)
            threading.Thread(target=self._execute, args=(run, p), daemon=True).start()
        except BaseException:
            with self.lock:
                self.active.pop(rid, None)
            raise
        return dict(id=rid)

    def _new_run(self, rid, req, p):
        return dict(id=rid, created=now(), status="running", version=1,
                   input=dict(source="dev" if req.get("product_id") else "upload",
                              product_id=req.get("product_id"), noun=p["noun"], request=p["request"],
                              scope=p["scope"], photos=[dict(sha256=g["sha256"], wh=g["wh"], source=g["source"])
                                                        for g in p["gallery"]],
                              hidden=p["hidden"]),
                   gold=(dict(stamp=self.cat.gold_stamp, request_id=p["gold"]["request_id"]) if p["gold"] else None),
                   worst_usd=p["worst"], cost_usd=0.0, critic=dict(enabled=p["critic"], status="waiting"),
                   reference=None, best=[], overall=None,
                   contestants={k: dict(display=p["contestants"][k]["display"], host=p["contestants"][k]["host"],
                                        status="queued") for k in p["keys"]})

    def save(self, run):
        f = self.runs_dir / f"{run['id']}.json"
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(run, indent=1))
        tmp.replace(f)

    def _photos_payload(self, gallery, host):
        """Mac worker: dev photos by path (it reads the same local folder). Colab: every photo as bytes (verified
        against its sha256 by the worker), so the dataset never has to be unpacked there."""
        out = []
        for g in gallery:
            if g["source"] == "dev" and host == "mac":
                out.append(dict(sha256=g["sha256"], rel=g["rel"]))
            else:
                out.append(dict(sha256=g["sha256"], data_b64=base64.b64encode(Path(g["file"]).read_bytes()).decode()))
        return out

    def _one(self, run, p, key):
        c = run["contestants"][key]
        self._apply(run, lambda: c.update(status="running"))
        gallery, sizes = p["gallery"], [tuple(g["wh"]) for g in p["gallery"]]
        host = p["contestants"][key]["host"]
        fmt = p["contestants"][key]["fmt"]
        prompt = RM.REGISTRY["one_step"]["prompt"][fmt](p["noun"], p["request"], p["scope"])
        t0 = time.perf_counter()
        try:
            if host == "api":
                raw, meta = CL.run_contestant(self.client_fn, self.spend, self.cfg, key, prompt,
                                              [g["file"] for g in gallery])
                self._add_cost(run, meta["cost_usd"])
            elif host == "fake":
                f = FAKES[key]
                ad = RM.FakeAdapter(f["model"], fmt=f["fmt"], seed=f["seed"])
                item = dict(variant_id=run["id"] + "|" + p["request"], sizes=sizes,
                            image_hashes=[g["sha256"] for g in gallery])
                res = ad.generate(item, prompt, "one_step")
                raw, meta = res["raw"], dict(fake=True)
            else:
                client = p["clients"][key]
                if client is None:
                    raise RuntimeError(f"the {host} worker is not connected")
                res = client.generate(key, prompt, self._photos_payload(gallery, host))
                raw, meta = res["raw"], {k: v for k, v in res["meta"].items() if k != "resolution_audit"}
            parsed = RM.REGISTRY["one_step"]["parser"][fmt](raw, sizes)
            done = dict(status="done", raw=raw, parsed={k: parsed.get(k) for k in ("status", "image", "box_px",
                                                                                     "box_norm", "reason")},
                        meta=meta, latency_s=round(time.perf_counter() - t0, 1))
        except Exception:  # noqa: BLE001 - one model's failure never stops the others
            log.exception("run %s: model %s failed", run["id"], key)
            done = dict(status="error", error=COULD_NOT_RUN, latency_s=round(time.perf_counter() - t0, 1))
        self._apply(run, lambda: c.update(done))

    def _apply(self, run, change):
        """Apply one change to a running run and save it, under the lock: model threads, the critic and the HTTP
        readers never see (or serialise) a run while another thread changes it."""
        with self.lock:
            change()
            self.save(run)

    def _add_cost(self, run, usd):
        self._apply(run, lambda: run.update(cost_usd=round(run["cost_usd"] + usd, 5)))

    def _reference(self, run, p):
        gallery = p["gallery"]
        shas = [g["sha256"] for g in gallery]
        if p["gold"] is not None:
            g = p["gold"]
            ref = dict(kind="gold", stamp=self.cat.gold_stamp, request_id=g["request_id"],
                                    photos={s: dict(state=g["photos"][s]["state"], boxes=g["photos"][s]["boxes"],
                                                    wh=g["photos"][s]["wh"]) for s in shas},
                                    box_unit=g["box_unit"])
            self._apply(run, lambda: run.update(reference=ref))
            return
        if not p["critic"]:
            return
        self._apply(run, lambda: run["critic"].update(status="labelling the photos (blind)"))
        ref, meta = CL.run_reference(self.client_fn, self.spend, self.cfg, p["noun"], p["request"], p["scope"],
                                     [g["file"] for g in gallery])
        self._add_cost(run, meta["cost_usd"])
        photos = {}
        for s, rp, g in zip(shas, ref["photos"], gallery):
            photos[s] = dict(state=rp["state"], boxes=rp["boxes_px"], wh=g["wh"], why=rp["why"],
                             failed_item=rp["failed_item"], reasons=rp["reasons"], problem=rp["problem"])
        ref = dict(kind="critic", anchor=ref["anchor"], evidence_demand=ref["evidence_demand"],
                                checklist=ref["checklist"], summary=ref["summary"], photos=photos, meta=meta,
                                box_unit="part")
        self._apply(run, lambda: run.update(reference=ref))

    def _execute(self, run, p):
        try:
            futs = [self.pool.submit(self._one, run, p, k) for k in p["keys"]]
            ref_error = None
            try:
                self._reference(run, p)
            except CL.SpendRefused:
                log.exception("run %s: labelling refused by the spend cap", run["id"])
                ref_error = SPEND_CAPPED
            except Exception:  # noqa: BLE001
                log.exception("run %s: labelling the photos failed", run["id"])
                ref_error = GRADER_FAILED
            wait(futs)                       # every model finishes (one model's crash never skips the others)
            for k, f in zip(p["keys"], futs):
                if f.exception() is not None and run["contestants"][k].get("status") != "error":
                    log.error("run %s: model %s crashed", run["id"], k, exc_info=f.exception())
                    self._apply(run, lambda c=run["contestants"][k]: c.update(status="error", error=COULD_NOT_RUN))
            shas = [g["sha256"] for g in p["gallery"]]
            ref = run.get("reference")
            gold = None
            if ref and not ref_error:
                try:
                    gold = SCO.reference_gold(shas, ref["photos"], ref.get("box_unit") or "part")
                    ref["set_label"] = SCO.set_label(gold, shas)
                except (KeyError, ValueError):
                    log.exception("run %s: the right answer is not scorable", run["id"])
                    ref_error = GRADER_FAILED
            verdicts = {}
            for k, c in run["contestants"].items():
                if gold is None:
                    continue
                v = SCO.verdict(gold, shas, c.get("parsed") and dict(c["parsed"], raw=c.get("raw")),
                                infra_error=c.get("error"))
                c["verdict"] = verdicts[k] = v
            run["best"] = SCO.best(verdicts)
            run["best_is_correct"] = any(verdicts[k]["correct"] for k in run["best"])
            if ref_error:
                run["critic"].update(status="failed", error=ref_error)
            elif p["critic"] and gold is not None:
                self._critique(run, p, shas)
            else:
                run["critic"]["status"] = "off" if not p["critic"] else "done"
        except Exception:  # noqa: BLE001 - logged here; the run file only says it failed
            log.exception("run %s failed", run["id"])
            run["error"] = RUN_FAILED
        finally:
            with self.lock:
                try:
                    run["status"] = "done"
                    run["finished"] = now()
                    self.save(run)
                finally:
                    self.active.pop(run["id"], None)

    def _critique(self, run, p, shas):
        self._apply(run, lambda: run["critic"].update(status="writing comments"))
        keys = [k for k, c in run["contestants"].items() if c.get("verdict")]
        order = keys[:]
        random.shuffle(order)
        labels = {k: chr(ord("A") + i) for i, k in enumerate(order)}
        answers = []
        for k in order:
            c = run["contestants"][k]
            pr = c.get("parsed") or {}
            if c.get("error"):
                text = "no answer (the model could not be run)"
            elif pr.get("status") == "FOUND":
                text = f"FOUND: Image {pr['image']}, box {pr['box_norm']} (0-1000 scale)"
            elif pr.get("status") == "INVALID":
                text = f"INVALID answer ({pr.get('reason')})"
            else:
                text = pr.get("status")
            answers.append(dict(label=labels[k], colour=CL.COLOURS[len(answers) % len(CL.COLOURS)], text=text,
                                verdict=c["verdict"]["label"], image=pr.get("image") if pr.get("status") == "FOUND" else None,
                                box_px=pr.get("box_px")))
        ref = run["reference"]
        ref_view = dict(photos=[dict(image=i + 1, state=ref["photos"][s]["state"], why=ref["photos"][s].get("why", ""),
                                     boxes_px=ref["photos"][s]["boxes"]) for i, s in enumerate(shas)])
        source = ("the project's dev labels" if ref["kind"] == "gold"
                  else "your own blind labels from the previous step")
        try:
            comments, overall, meta = CL.run_critique(self.client_fn, self.spend, self.cfg, p["noun"], p["request"],
                                                      p["scope"], [g["file"] for g in p["gallery"]], ref_view, answers,
                                                      source)
            self._add_cost(run, meta["cost_usd"])
            for k in keys:
                run["contestants"][k]["comment"] = comments.get(labels[k])
            run["overall"] = overall
            run["critic"].update(status="done", labels=labels, meta=meta)
        except CL.SpendRefused:
            log.exception("run %s: comments refused by the spend cap", run["id"])
            run["critic"].update(status="failed", error=SPEND_CAPPED)
        except Exception:  # noqa: BLE001
            log.exception("run %s: writing comments failed", run["id"])
            run["critic"].update(status="failed", error=GRADER_FAILED)

    def runs(self, mine=()):
        """Saved runs, newest first. Public mode lists only the example runs saved before it started plus the runs
        whose ids the visitor's own browser sends (mine): no visitor sees another visitor's photos or text."""
        out = []
        for f in sorted(self.runs_dir.glob("*.json"), reverse=True):
            if self.public and f.stem not in self.listed_before and f.stem not in set(mine):
                continue
            try:
                r = json.loads(f.read_text())
            except ValueError:
                continue
            if self.public and f.stem not in set(mine) and r["input"].get("source") != "dev":
                continue
            out.append(run_row(r))
        return out

    def run(self, rid):
        if not rid or "/" in rid or ".." in rid:
            return None
        f = self.runs_dir / f"{rid}.json"
        return visitor_view(json.loads(f.read_text())) if f.exists() else None

    def scoreboard(self):
        runs = [self.run(r["id"]) for r in self.runs()]
        return SCO.scoreboard([r for r in runs if r and r["status"] == "done"])


# ---------------------------------------------------------------------------------------------- HTTP

HOST_NAME = re.compile(r"[a-z0-9.-]+")


class Gate:
    """Who may talk to the server and whether the live demo is on. Localhost mode (public=False): only this server's
    own localhost Host names, no CORS, always live. Public mode: also Host names matching the allow_hosts patterns,
    CORS for the exact allow_origins, and live only while the flag file exists (checked on every request)."""

    def __init__(self, port, public=False, allow_hosts=None, allow_origins=(), cache=None):
        self.port, self.public, self.cache = port, bool(public), cache
        self.local_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        pats = DEFAULT_ALLOW_HOSTS if allow_hosts is None else allow_hosts
        self.host_patterns = tuple(x.strip().lower() for x in pats if x.strip()) if self.public else ()
        self.origins = {o.strip().rstrip("/") for o in allow_origins if o.strip()} if self.public else set()

    def host_ok(self, host):
        if not host:
            return False
        if host in self.local_hosts:
            return True
        name = host.strip().lower()
        if ":" in name:
            name, port = name.rsplit(":", 1)
            if not port.isdigit():
                return False
        return bool(HOST_NAME.fullmatch(name)) and any(fnmatch.fnmatchcase(name, p) for p in self.host_patterns)

    def origin_ok(self, origin, host):
        """A POST's Origin (when sent): this server's own origin, or one of the allowed ones."""
        if not origin:
            return True
        if origin in self.origins:
            return True
        u = urlparse(origin)
        return bool(u.netloc) and u.netloc.lower() == (host or "").lower()

    def live(self):
        return not self.public or live_flag(self.cache).exists()


def make_handler(demo, port, gate=None):
    gate = gate or Gate(port)

    class H(BaseHTTPRequestHandler):
        server_version = "ShowMeDemo/1"
        cors = None

        def log_message(self, fmt, *a):
            pass

        def _send(self, code, body, ctype="application/json", extra=None):
            if not isinstance(body, (bytes, bytearray)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            if self.cors:
                self.send_header("Access-Control-Allow-Origin", self.cors)
                self.send_header("Vary", "Origin")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _begin(self):
            """Host check, and the CORS origin for this response (exact allowed origins only)."""
            origin = self.headers.get("Origin")
            self.cors = origin if origin and origin in gate.origins else None
            if not gate.host_ok(self.headers.get("Host")):
                self._send(403, dict(error="This demo does not answer on this address."))
                return False
            return True

        def _offline(self):
            return self._send(503, dict(error=OFFLINE))

        def do_OPTIONS(self):        # CORS preflight from the static page (GitHub Pages) in public mode
            if not self._begin():
                return
            if not self.cors:
                return self._send(403, dict(error="origin not allowed"))
            return self._send(204, b"", extra={"Access-Control-Allow-Methods": "GET, POST",
                                               "Access-Control-Allow-Headers": "Content-Type, X-ShowMe-Demo",
                                               "Access-Control-Max-Age": "600"})

        def do_GET(self):
            if not self._begin():
                return
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            path = u.path
            try:
                if path in ("/", "/index.html"):
                    return self._send(200, (STATIC / "index.html").read_bytes(), STATIC_FILES["index.html"],
                                      {"Content-Security-Policy": SERVER_CSP})
                if path == "/config.js":
                    return self._send(200, SERVER_CONFIG_JS, "text/javascript; charset=utf-8")
                if path.startswith("/static/"):
                    name = path[len("/static/"):]
                    if name in STATIC_FILES:
                        return self._send(200, (STATIC / name).read_bytes(), STATIC_FILES[name])
                    return self._send(404, dict(error="not found"))
                if path == "/api/results":
                    try:
                        return self._send(200, results_payload())
                    except RES.ResultsError:
                        log.exception("results unavailable")
                        return self._send(500, dict(error="The results could not be loaded."))
                if path == "/api/status":
                    return self._send(200, demo.status() if gate.live() else dict(live=False, public=gate.public))
                if (path in LIVE_GET or path.startswith("/photo/")) and not gate.live():
                    return self._offline()
                if path.startswith("/photo/"):
                    ph = demo.photo(path[len("/photo/"):])
                    if ph is None:
                        return self._send(404, dict(error="not found"))
                    return self._send(200, Path(ph["file"]).read_bytes(), "image/jpeg")
                if path == "/api/examples":      # the curated examples only; the long dev list is never served
                    return self._send(200, dict(examples=demo.cat.listing(), gold_stamp=demo.cat.gold_stamp))
                if path == "/api/product":
                    p = demo.cat.products.get(q.get("id", ""))
                    if p is None:
                        return self._send(404, dict(error="unknown product"))
                    return self._send(200, dict(p, gold=[dict(request=g["request"], scope=g["scope"])
                                                         for g in p["gold"]]))
                if path == "/api/runs":
                    mine = [x for x in q.get("mine", "").split(",") if x][:100]
                    return self._send(200, dict(runs=demo.runs(mine)))
                if path == "/api/run":
                    r = demo.run(q.get("id"))
                    return self._send(200 if r else 404, r or dict(error="unknown run"))
                if path == "/api/scoreboard":
                    return self._send(200, dict(models=demo.scoreboard()))
                return self._send(404, dict(error="not found"))
            except Exception:  # noqa: BLE001
                log.exception("GET %s failed", path)
                return self._send(500, dict(error=COULD_NOT_LOAD))

        def do_POST(self):
            if not self._begin():
                return
            if self.headers.get("X-ShowMe-Demo") != "1" or \
                    not (self.headers.get("Content-Type") or "").startswith("application/json") or \
                    not gate.origin_ok(self.headers.get("Origin"), self.headers.get("Host")):
                return self._send(403, dict(error="requests must come from the demo page"))
            path = urlparse(self.path).path
            if path == "/api/colab" and gate.public:
                return self._send(403, dict(error="Not available here."))
            if path in LIVE_POST and not gate.live():
                return self._offline()
            try:
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    return self._send(400, dict(error="bad request"))
                limit = (PUBLIC_UPLOAD_BODY if path == "/api/upload" else PUBLIC_BODY) if gate.public else LOCAL_BODY
                if n < 0 or n > limit:
                    self.close_connection = True
                    left = n if 0 < n <= DRAIN_MAX else 0   # read (and drop) it first, so the client sees the 413
                    while left > 0:
                        chunk = self.rfile.read(min(left, 2 ** 20))
                        if not chunk:
                            break
                        left -= len(chunk)
                    return self._send(413, dict(error="This request is too large."), extra={"Connection": "close"})
                try:
                    req = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    return self._send(400, dict(error="bad request"))
                if not isinstance(req, dict):
                    return self._send(400, dict(error="bad request"))
                if path == "/api/upload":
                    return self._send(200, demo.upload(req.get("photos") or []))
                if path == "/api/estimate":
                    return self._send(200, demo.estimate(req))
                if path == "/api/run":
                    return self._send(200, demo.start(req))
                if path == "/api/colab":
                    return self._send(200, demo.connect_colab(str(req.get("url", "")).strip(),
                                                              str(req.get("token", "")).strip()))
                return self._send(404, dict(error="not found"))
            except BadRequest as e:
                return self._send(400, dict(error=str(e)))
            except CL.SpendRefused:
                log.exception("POST %s refused by the spend cap", path)
                return self._send(400, dict(error=SPEND_CAPPED))
            except Busy:
                return self._send(429, dict(error=BUSY), extra={"Retry-After": "60"})
            except Exception:  # noqa: BLE001
                log.exception("POST %s failed", path)
                return self._send(500, dict(error=COULD_NOT_RUN))
    return H


# ---------------------------------------------------------------------------------------------- static export

EXPORT_NAMES = ("index.html", "config.js", "results.json", "static", ".nojekyll", "saved")
RUN_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}")
SAVED_FILES = re.compile(r"index\.json|run/[0-9]{8}-[0-9]{6}-[0-9a-f]{6}\.json|photos/[0-9a-f]{64}\.jpg")
TUNNEL_ORIGINS = "https://*.trycloudflare.com"


def api_origin(url):
    """The --api URL as a bare origin ("" for none): https, or http only on this Mac (for checks)."""
    url = (url or "").strip().rstrip("/")
    if not url:
        return ""
    u = urlparse(url)
    local = u.hostname in ("127.0.0.1", "localhost")
    if u.scheme not in ("https", "http") or (u.scheme == "http" and not local) or not u.hostname \
            or u.username or u.password or u.path not in ("", "/") or u.query or u.fragment:
        raise ValueError(f"--api must be an https:// origin such as https://name.trycloudflare.com, not {url!r}")
    return f"{u.scheme}://{u.netloc.lower()}"


def export_csp(api=""):
    srcs = "'self' " + TUNNEL_ORIGINS
    if api and not fnmatch.fnmatchcase(api, TUNNEL_ORIGINS):
        srcs += " " + api
    return (f"default-src 'self'; script-src 'self'; style-src 'self'; img-src {srcs} data:; connect-src {srcs}; "
            "object-src 'none'; base-uri 'none'")


def saved_bundle(cat, runs_dir):
    """The saved runs the static site opens with no live server: {rel path: bytes} under saved/.

    Only finished runs on a curated example (source "dev", product in cat.listing()) are taken, never an upload; every
    photo of each product shown must be a catalog dev photo and not a test photo, else the run is left out. Files:
    saved/index.json (the Saved list rows, the curated examples as GET /api/examples lists them, and each product's
    id, category, noun and photos), saved/run/<id>.json (each run as GET /api/run sends it) and saved/photos/<sha>.jpg
    (the example photos, the same bytes GET /photo/<sha> serves)."""
    examples = cat.listing()
    allowed = {e["product_id"] for e in examples}
    rows, files, products = [], {}, {}
    for f in sorted(Path(runs_dir).glob("*.json"), reverse=True):
        try:
            r = json.loads(f.read_text())
        except ValueError:
            continue
        inp = r.get("input") or {}
        pid = inp.get("product_id")
        if r.get("status") != "done" or inp.get("source") != "dev" or pid not in allowed \
                or not RUN_ID.fullmatch(str(r.get("id"))) or f.stem != r["id"]:
            continue
        p = cat.products[pid]
        shas = [x["sha256"] for x in p["photos"]]
        used = [x["sha256"] for x in inp["photos"]] + list(inp.get("hidden") or [])
        if any(s not in cat.photos or s in cat.test_hashes for s in shas) or not set(used) <= set(shas):
            continue
        products[pid] = dict(id=pid, category=p["category"], noun=p["noun"],
                             photos=[dict(sha256=x["sha256"], wh=list(x["wh"])) for x in p["photos"]])
        rows.append(run_row(r))
        files[f"run/{r['id']}.json"] = json.dumps(visitor_view(r)).encode()
    for p in products.values():
        for x in p["photos"]:
            files[f"photos/{x['sha256']}.jpg"] = Path(cat.photos[x["sha256"]]["file"]).read_bytes()
    files["index.json"] = json.dumps(dict(runs=rows, examples=examples, products=products)).encode()
    return {f"saved/{k}": v for k, v in files.items()}


def export_static(out, api="", saved=None):
    """Write the page as a static site (GitHub Pages): index.html (with a meta CSP), static/*, results.json (the exact
    /api/results payload, so the Results view needs no server), config.js (the live server's URL, or "" for none) and
    an empty .nojekyll (GitHub Pages serves the files as they are).
    saved: None writes no photo and leaves any saved/ folder as it is; (catalog, runs dir) replaces saved/ with
    saved_bundle() (the example runs and their example photos, so Saved opens while the live demo is offline).
    No key, path or cache file is written. Returns the files written, relative to out."""
    api = api_origin(api)
    out = Path(out).expanduser().resolve()
    if out.exists():
        extra = sorted(p.name for p in out.iterdir() if p.name not in EXPORT_NAMES)
        if extra:
            raise ValueError(f"{out} holds other files ({', '.join(extra[:5])}); export into a new or empty folder")
        old = out / "static"
        if old.exists() and any(p.name not in STATIC_FILES for p in old.iterdir()):
            raise ValueError(f"{old} holds other files; export into a new or empty folder")
        old = out / "saved"
        if saved is not None and old.exists() and any(
                f.is_file() and not SAVED_FILES.fullmatch(f.relative_to(old).as_posix()) for f in old.rglob("*")):
            raise ValueError(f"{old} holds other files; export into a new or empty folder")
    payload = json.dumps(results_payload()).encode()          # exactly what GET /api/results sends
    html = (STATIC / "index.html").read_text()
    tag = '<meta charset="utf-8">'
    if html.count(tag) != 1:
        raise ValueError("index.html has no single charset tag to put the CSP after")
    html = html.replace(tag, f'{tag}\n<meta http-equiv="Content-Security-Policy" content="{export_csp(api)}">')
    files = {"index.html": html.encode(), "results.json": payload, ".nojekyll": b"",     # .nojekyll: GitHub Pages
             "config.js": (f"window.SHOWME_API = {json.dumps(api)};\nwindow.SHOWME_STATIC = true;\n").encode()}
    for name in STATIC_FILES:
        if name != "index.html":
            files[f"static/{name}"] = (STATIC / name).read_bytes()
    if saved is not None:
        files.update(saved_bundle(*saved))
        if (out / "saved").exists():
            shutil.rmtree(out / "saved")      # checked above: it holds only files an earlier --saved export wrote
    for rel, data in files.items():
        f = out / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
    return sorted(files)


# ---------------------------------------------------------------------------------------------- command line

def live_main(argv):
    ap = argparse.ArgumentParser(prog="server.py live", description="Switch the live demo on or off (public mode).")
    ap.add_argument("state", choices=("on", "off", "status"))
    ap.add_argument("--cache", default=None, help="the server's cache directory (default demo/.cache)")
    a = ap.parse_args(argv)
    f = live_flag(Path(a.cache).expanduser().resolve() if a.cache else CAT.CACHE)
    if a.state == "on":
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(now() + "\n")
    elif a.state == "off":
        f.unlink(missing_ok=True)
    print(f"live demo: {'on' if f.exists() else 'off'} ({f})")
    return 0


def export_main(argv):
    ap = argparse.ArgumentParser(prog="server.py export-static",
                                 description="Write the page as a static site (for GitHub Pages).")
    ap.add_argument("outdir")
    ap.add_argument("--api", default="", help="the live server's public URL, e.g. https://name.trycloudflare.com "
                                              "(default: none, the page says the live demo is offline)")
    ap.add_argument("--saved", action="store_true", help="also write saved/: the finished example runs in the "
                    "demo's Saved runs and their example photos, so they open while the live demo is offline")
    a = ap.parse_args(argv)
    try:
        saved = (CAT.Catalog(gold_dir=CAT.build_gold(CAT.CACHE / "s2dev")), CAT.CACHE / "runs") if a.saved else None
        files = export_static(a.outdir, a.api, saved)
    except (ValueError, RES.ResultsError) as e:
        ap.error(str(e))
    shown = [f for f in files if not f.startswith("saved/")]
    n_saved = len(files) - len(shown)
    print(f"wrote {len(files)} files to {Path(a.outdir).expanduser().resolve()}: {', '.join(shown)}"
          + (f" and {n_saved} under saved/" if n_saved else ""))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["live"]:
        return live_main(argv[1:])
    if argv[:1] == ["export-static"]:
        return export_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--key-file", default=os.environ.get("SHOWME_DEMO_KEY_FILE"),
                    help="file holding the Anthropic API key (read by the server, never printed)")
    ap.add_argument("--demo-cap", type=float, default=5.0, help="USD cap on all demo API spend (default 5)")
    ap.add_argument("--ledger", default=None, help="the demo's spend ledger (default: <cache>/spend.jsonl; the "
                                                   "benchmark's runs/api/spend.jsonl is only read)")
    ap.add_argument("--colab-url", default=None)
    ap.add_argument("--colab-token", default=os.environ.get("SHOWME_COLAB_TOKEN"))
    ap.add_argument("--no-local-worker", action="store_true")
    ap.add_argument("--worker-python", default=str(DEMO_PY))
    ap.add_argument("--no-gold", action="store_true")
    ap.add_argument("--fake", action="store_true", help="add two FAKE stand-in contestants (tests, offline checks)")
    ap.add_argument("--cache", default=None, help="cache directory (default demo/.cache); a scratch one keeps "
                                                  "check runs out of the saved runs")
    ap.add_argument("--public", action="store_true",
                    help="serve through a tunnel: tunnel Host names, CORS for --allow-origin, live part off until "
                         "`server.py live on`")
    ap.add_argument("--allow-host", action="append", default=None, metavar="PATTERN",
                    help="public mode: Host name pattern to answer (repeatable; default *.trycloudflare.com)")
    ap.add_argument("--allow-origin", action="append", default=[], metavar="ORIGIN",
                    help="public mode: exact origin allowed by CORS, e.g. https://name.github.io (repeatable)")
    a = ap.parse_args(argv)
    if (a.allow_host or a.allow_origin) and not a.public:
        ap.error("--allow-host and --allow-origin need --public")
    for o in a.allow_origin:
        u = urlparse(o)
        if u.scheme not in ("https", "http") or not u.netloc or u.path not in ("", "/") or u.query:
            ap.error(f"--allow-origin must be an origin such as https://name.github.io, not {o!r}")
    if a.cache:
        CAT.CACHE = Path(a.cache).expanduser().resolve()
    local_key = CAT.CACHE / "key_file_path"     # optional one-line pointer to the key file (gitignored)
    if not a.key_file and local_key.exists():
        a.key_file = local_key.read_text().strip() or None
    if a.port in RESERVED_PORTS:
        ap.error(f"port {a.port} is reserved for another tool")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))     # stop the local worker on a plain kill too
    if a.public:
        live_flag().unlink(missing_ok=True)                    # every public start begins with the live part off
    demo = Demo(a)
    gate = Gate(a.port, public=a.public, allow_hosts=a.allow_host, allow_origins=a.allow_origin)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(demo, a.port, gate))
    got = tuple(e["request_id"] for e in demo.cat.examples)
    print(f"ShowMe-Bench demo on http://127.0.0.1:{a.port}  ({len(got)} curated examples)", flush=True)
    if a.public:
        print(f"public mode: answers Host {', '.join(gate.host_patterns) or '(localhost only)'}; CORS for "
              f"{', '.join(sorted(gate.origins)) or '(no other origin)'}; live demo OFF until "
              f"`server.py live on{' --cache ' + str(CAT.CACHE) if a.cache else ''}`", flush=True)
    if got != CAT.CURATED:
        print(f"warning: the curation rule now gives {got}, not the recorded {CAT.CURATED} (gold export changed?)",
              flush=True)
    try:
        srv.serve_forever()
    finally:
        demo.local.stop()


if __name__ == "__main__":
    sys.exit(main())
