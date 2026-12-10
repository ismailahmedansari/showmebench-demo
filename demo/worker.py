"""ShowMe-Bench demo model worker: runs the registered open models for the demo server over a small HTTP API.

Two engines, one protocol:
  --engine mps   this Mac (Apple GPU). Preprocessing is the benchmark's own (smoke_colab.Runner.prepare: same processor
                 settings, same 1 MP cap, same chat template); the checkpoint loads through smoke_colab.Runner.load with
                 its CUDA device map pointed at "mps" for this process only; greedy decoding with the frozen settings
                 (max 128 new tokens, no sampling). A different runtime from the A100: answers can differ.
  --engine cuda  Colab A100: the benchmark's own GPU adapter (run_matrix.HFAdapter) unchanged, models loaded one at a
                 time and kept while memory allows (least recently used evicted first).
                 --attention memory-saving: for GPUs smaller than the A100 (an L4 has 23 GB). The benchmark's frozen
                 attention (MATH SDPA) builds the full attention matrix, about 5 GB per step for a six-photo gallery at
                 1 MP, which does not fit next to an 8B model there. This option runs the same exact attention through
                 PyTorch's FLASH / EFFICIENT kernels (computed in blocks, same result up to float rounding). Not the
                 benchmark runtime: /health and every answer's meta say so.
No frozen file is modified: everything here is a caller of tools/infer.

Protocol (every request needs "Authorization: Bearer <token>"):
  GET  /health                      {engine, device, models, loaded, busy, queued}
  POST /generate {model, prompt, photos: [{sha256, rel?|data_b64?}]}  -> {job}   (photos checked before queueing)
        rel: path under --images (DeepFashion dev photos already on the worker); data_b64: a photo's bytes.
        Every photo's bytes are checked against its sha256 before use.
  GET  /job/<id>                    {status: queued|running|done|error, raw?, meta?, error?}
        Jobs run one at a time in arrival order. Submit-then-poll keeps every HTTP call short: a Cloudflare quick
        tunnel ends responses that take longer than about 100 s, and a cold model load alone can take that long.
  POST /unload   {model?}

  python -I demo/worker.py --engine mps  --port 8802 --images $SHOWME_BENCH/data/raw/deepfashion/img_highres --token T
  python -I tools/demo/worker.py --engine cuda --port 8802 --images /content/img_highres --token T    (Colab bundle)
The benchmark's code is found by bench.py (SHOWME_BENCH, a sibling checkout, or the Colab bundle).
"""
import argparse
import base64
import contextlib
import gc
import hashlib
import hmac
import json
import os
import queue
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402,F401  (puts the benchmark's tools/infer and tools/bench on the path)
import models as MREG  # noqa: E402

CAP = 1_000_000                   # the frozen 1 MP per-photo cap for every model
MAC_MODELS = ("qwen3vl4b",)       # what fits in 16 GB unified memory in bf16 (the 7-8B models need ~16-17 GB)
WEIGHTS_GIB = {"qwen3vl4b": 9, "qwen3vl8b": 17, "migician": 16, "internvl35_8b": 17, "qwen2vl7b": 16}
HEADROOM_GIB = 22                 # activation peak at 1 MP, 8 photos (log/CAP_STRESS.md: peaks 22-35 GiB incl. weights)
ATTENTION = ("exact", "memory-saving")   # exact: the benchmark's frozen MATH SDPA; memory-saving: FLASH / EFFICIENT


@contextlib.contextmanager
def memory_saving_attention():
    """Run HFAdapter.generate with FLASH / EFFICIENT SDPA instead of its frozen MATH backend. HFAdapter imports
    torch.nn.attention.sdpa_kernel at call time, so swapping that attribute for one call changes only the kernel
    choice; jobs run one at a time, so no other call sees it."""
    import torch.nn.attention as A
    orig = A.sdpa_kernel

    def kernel(_backends, *a, **kw):
        return orig([A.SDPBackend.FLASH_ATTENTION, A.SDPBackend.EFFICIENT_ATTENTION], *a, **kw)
    A.sdpa_kernel = kernel
    try:
        yield
    finally:
        A.sdpa_kernel = orig


class PhotoError(Exception):
    pass


def materialise(photos, images, tmp):
    """[(absolute path, sha256)] for the request's photos, bytes verified against each sha256."""
    out = []
    for ph in photos:
        sha = ph["sha256"]
        if ph.get("data_b64"):
            data = base64.b64decode(ph["data_b64"])
            p = Path(tmp) / f"{sha}.jpg"
            if hashlib.sha256(data).hexdigest() != sha:
                raise PhotoError("uploaded bytes do not match their sha256")
            if not p.exists():
                p.write_bytes(data)
        elif ph.get("rel"):
            p = (Path(images) / ph["rel"]).resolve()
            if Path(images).resolve() not in p.parents:
                raise PhotoError("photo path outside the image root")
            if not p.exists():
                raise PhotoError(f"photo not on this worker: {ph['rel']}")
            if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
                raise PhotoError(f"photo bytes differ from the expected sha256: {ph['rel']}")
        else:
            raise PhotoError("each photo needs rel or data_b64")
        out.append((p, sha))
    return out


# ---------------------------------------------------------------------------------------------- engines

class MPSEngine:
    device = "mps"

    def __init__(self, out):
        import smoke_colab as SC
        self.SC = SC
        SC.MAX_PIXELS = CAP
        self.runner = SC.Runner(out)
        self.loaded = {}

    def models(self):
        return list(MAC_MODELS)

    def _load(self, key):
        if key in self.loaded:
            return self.loaded[key]
        if key not in MAC_MODELS:
            raise PhotoError(f"{key} does not fit on this Mac; it runs on the Colab worker")
        for k in list(self.loaded):      # one model at a time on 16 GB
            self.unload(k)
        import transformers
        repo = MREG.REPO[key]
        patched = []
        for name in ("Qwen3VLForConditionalGeneration", "Qwen2VLForConditionalGeneration",
                     "InternVLForConditionalGeneration"):
            cls = getattr(transformers, name)
            own = cls.__dict__.get("from_pretrained")
            bound = cls.from_pretrained

            def wrapped(*a, _f=bound, **kw):
                if kw.get("device_map") == {"": 0}:
                    kw["device_map"] = {"": "mps"}
                return _f(*a, **kw)
            cls.from_pretrained = wrapped
            patched.append((cls, own))
        try:
            model, proc, load_s = self.runner.load(repo)
        finally:
            for cls, own in patched:
                if own is None:
                    del cls.from_pretrained
                else:
                    cls.from_pretrained = own
        self.loaded[key] = dict(model=model, proc=proc, repo=repo, load_s=load_s)
        return self.loaded[key]

    def unload(self, key=None):
        for k in ([key] if key else list(self.loaded)):
            self.loaded.pop(k, None)
        gc.collect()
        import torch
        torch.mps.empty_cache()

    def generate(self, key, prompt, paths):
        import torch
        from transformers import GenerationConfig, set_seed
        m = self._load(key)
        SC = self.SC
        t0 = time.perf_counter()
        inputs, prep = self.runner.prepare(m["repo"], m["proc"], [str(p) for p, _ in paths], prompt)
        set_seed(SC.SEED)
        inputs = inputs.to("mps")
        gen = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=SC.MAX_NEW_TOKENS, use_cache=True,
                               repetition_penalty=1.0, eos_token_id=m["model"].generation_config.eos_token_id,
                               pad_token_id=m["proc"].tokenizer.pad_token_id, max_time=SC.DEADLINE_S)
        with torch.inference_mode():
            out = m["model"].generate(**inputs, generation_config=gen)
        torch.mps.synchronize()
        tail = out[:, inputs.input_ids.shape[1]:]
        raw = m["proc"].batch_decode(tail, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        return raw, dict(input_tokens=prep["input_tokens"], output_tokens=int(tail.shape[1]),
                         generation_s=round(time.perf_counter() - t0, 2), load_s=round(m["load_s"], 1),
                         resolution_audit=prep["resolution_audit"], runtime="mps-bf16 (Mac; not the A100 runtime)")


class CUDAEngine:
    device = "cuda"

    def __init__(self, out, images, attention="exact"):
        import run_matrix as RM
        import torch
        self.RM, self.out, self.images = RM, Path(out), Path(images)
        self.loaded, self.used = {}, {}
        self.attention = attention
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    def models(self):
        return list(MREG.KEYS)

    def _free_gib(self):
        import torch
        free, _ = torch.cuda.mem_get_info()
        return free / 2 ** 30

    def _make_room(self, need_gib, keep=None):
        """Evict the MOST recently used other model first: the demo asks for the same models in the same order on
        every request, and for such a cycle MRU keeps a stable set loaded while LRU would evict exactly the model
        needed next and reload every model on every request."""
        while self.loaded and self._free_gib() < need_gib:
            mru = max((k for k in self.loaded if k != keep), key=lambda k: self.used[k], default=None)
            if mru is None:
                break
            self.unload(mru)

    def _load(self, key):
        if key not in self.loaded:
            self._make_room(WEIGHTS_GIB.get(key, 17) + HEADROOM_GIB)
            ad = self.RM.HFAdapter(key, self.images, self.out / key, max_pixels=CAP)
            ad.preflight(test=False)
            self.loaded[key] = ad
        self.used[key] = time.monotonic()
        self._make_room(HEADROOM_GIB, keep=key)
        return self.loaded[key]

    def unload(self, key=None):
        import torch
        for k in ([key] if key else list(self.loaded)):
            ad = self.loaded.pop(k, None)
            self.used.pop(k, None)
            if ad is not None:
                ad.model = ad.runner = ad.proc = None
        gc.collect()
        torch.cuda.empty_cache()

    def generate(self, key, prompt, paths):
        ad = self._load(key)
        item = dict(variant_id=f"demo_{uuid.uuid4().hex[:12]}", files=[str(p) for p, _ in paths],
                    image_hashes=[s for _, s in paths], sizes=None)
        t0 = time.perf_counter()
        with (memory_saving_attention() if self.attention == "memory-saving" else contextlib.nullcontext()):
            res = ad.generate(item, prompt, "one_step")
        meta = {k: res["meta"].get(k) for k in ("input_tokens", "output_tokens", "generation_s", "gpu",
                                                  "resolution_audit", "max_pixels", "sdpa_backend")}
        runtime = "HFAdapter (benchmark GPU path)"
        if self.attention == "memory-saving":
            meta["sdpa_backend"] = "FLASH/EFFICIENT (memory-saving)"
            runtime += ", memory-saving attention: not the benchmark runtime"
        meta.update(end_to_end_s=round(time.perf_counter() - t0, 2), runtime=runtime)
        return res["raw"], meta


# ---------------------------------------------------------------------------------------------- HTTP

class Jobs:
    """FIFO job runner: one generation at a time; results kept for the last KEEP jobs."""
    KEEP = 500

    def __init__(self, engine, lock):
        self.engine, self.lock = engine, lock
        self.q, self.jobs, self.order = queue.Queue(), {}, []
        self.busy = None
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, model, prompt, paths):
        jid = uuid.uuid4().hex
        self.jobs[jid] = dict(status="queued", model=model)
        self.order.append(jid)
        while len(self.order) > self.KEEP:
            self.jobs.pop(self.order.pop(0), None)
        self.q.put((jid, model, prompt, paths))
        return jid

    def _loop(self):
        while True:
            jid, model, prompt, paths = self.q.get()
            job = self.jobs.get(jid)
            if job is None:
                continue
            job["status"], self.busy = "running", model
            try:
                with self.lock:
                    raw, meta = self.engine.generate(model, prompt, paths)
                job.update(status="done", raw=raw, meta=meta)
            except Exception as e:  # noqa: BLE001 - reported to the demo as this model's infrastructure failure
                job.update(status="error", error=f"{type(e).__name__}: {e}"[:1000], trace=traceback.format_exc()[-2000:])
            finally:
                self.busy = None

    def queued(self):
        return sum(1 for j in self.jobs.values() if j["status"] == "queued")


def make_handler(engine, token, images, tmp, lock, jobs):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):      # no request log: prompts and photo ids stay out of logs
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _auth(self):
            got = self.headers.get("Authorization", "")
            if not hmac.compare_digest(got.encode(), f"Bearer {token}".encode()):
                self._send(401, dict(error="unauthorised"))
                return False
            return True

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if not self._auth():
                return
            if self.path == "/health":
                return self._send(200, dict(engine=type(engine).__name__, device=engine.device,
                                            gpu=getattr(engine, "gpu", None),
                                            attention=getattr(engine, "attention", "exact"),
                                            models=engine.models(), loaded=list(engine.loaded),
                                            busy=jobs.busy, queued=jobs.queued()))
            if self.path.startswith("/job/"):
                job = jobs.jobs.get(self.path[len("/job/"):])
                if job is None:
                    return self._send(404, dict(error="unknown job"))
                return self._send(200, {k: v for k, v in job.items() if k != "trace"})
            self._send(404, dict(error="not found"))

        def do_POST(self):
            if not self._auth():
                return
            try:
                req = self._body()
                if self.path == "/unload":
                    with lock:
                        engine.unload(req.get("model"))
                    return self._send(200, dict(ok=True))
                if self.path != "/generate":
                    return self._send(404, dict(error="not found"))
                if req.get("model") not in engine.models():
                    return self._send(400, dict(error=f"model {req.get('model')!r} not served here"))
                paths = materialise(req["photos"], images, tmp)
                self._send(202, dict(job=jobs.submit(req["model"], req["prompt"], paths)))
            except PhotoError as e:
                self._send(400, dict(error=str(e)))
            except Exception as e:  # noqa: BLE001
                self._send(500, dict(error=f"{type(e).__name__}: {e}"))
    return H


def _watch_parent(pid):
    while True:
        time.sleep(3)
        try:
            os.kill(pid, 0)
        except OSError:
            os._exit(0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", choices=("mps", "cuda"), required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8802)
    ap.add_argument("--images", required=True)
    ap.add_argument("--token", default=os.environ.get("SHOWME_WORKER_TOKEN"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--parent-pid", type=int, default=None, help="exit when this process (the demo server) is gone")
    ap.add_argument("--attention", choices=ATTENTION, default="exact",
                    help="cuda engine: exact = the benchmark's MATH SDPA; memory-saving = FLASH/EFFICIENT for GPUs "
                         "smaller than the A100 (not the benchmark runtime)")
    a = ap.parse_args(argv)
    if a.parent_pid:
        threading.Thread(target=_watch_parent, args=(a.parent_pid,), daemon=True).start()
    if not a.token:
        ap.error("--token (or SHOWME_WORKER_TOKEN) is required")
    out = Path(a.out or tempfile.mkdtemp(prefix="showme_worker_"))
    tmp = tempfile.mkdtemp(prefix="showme_uploads_")
    if a.attention != "exact" and a.engine != "cuda":
        ap.error("--attention memory-saving applies to the cuda engine only")
    engine = MPSEngine(out) if a.engine == "mps" else CUDAEngine(out, a.images, a.attention)
    lock = threading.Lock()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(engine, a.token, a.images, tmp, lock, Jobs(engine, lock)))
    print(f"worker ready on {a.host}:{a.port} engine={a.engine} attention={a.attention} models={engine.models()}",
          flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
