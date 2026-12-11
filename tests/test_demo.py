"""ShowMe-Bench demo (demo/): dev-only catalog, upload guard, scoring by the benchmark's scorer, Claude spend
accounting (fake client: no network, no key, no spend), the model worker's photo checks and auth, the HTTP server
end to end with the FAKE stand-in models, and the Results view (every number = the committed ledger's formatted value,
exactly as report/REPORT.md cites it). Tests that need the local DeepFashion photos skip when they are absent; tests
of the page files skip when demo/static is absent. The benchmark checkout comes from demo/bench.py (SHOWME_BENCH or a
sibling ../showmebench) and is only read."""
import base64
import hashlib
import io
import json
import re
import socket
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "demo"
sys.path.insert(0, str(DEMO))
import bench as B  # noqa: E402  (first: finds the checkout, puts its tools on the path, keeps bytecode out of it)

root = B.BENCH        # the ShowMe-Bench checkout (read only)
import api_runner as AR  # noqa: E402
import catalog as CAT  # noqa: E402
import claude_api as CL  # noqa: E402
import guard as G  # noqa: E402
import prompts as PR  # noqa: E402
import results as RES  # noqa: E402
import run_matrix as RM  # noqa: E402
import scoring as SCO  # noqa: E402
import worker as W  # noqa: E402

HAVE_DATA = CAT.IMAGES.exists() and CAT.CENSUS.exists()
STATIC = DEMO / "static"
GOLD_DIR = CAT.CACHE / "s2dev"      # the dev labels, built into demo/.cache by the gold fixture
HAVE_STATIC = all((STATIC / f).exists() for f in ("index.html", "app.js", "results.js"))


def jpeg(w=40, h=60, colour=(200, 30, 30), exif=False, pattern=0):
    im = Image.new("RGB", (w, h), colour)
    for x in range(0, w, 7):     # some structure so perceptual hashes are not degenerate
        for y in range(h):
            im.putpixel((x, y), ((x * 13 + pattern) % 255, (y * 7) % 255, (x * y + pattern) % 255))
    buf = io.BytesIO()
    kw = {}
    if exif:
        ex = Image.Exif()
        ex[0x010F] = "PhoneMaker"          # Make
        ex[0x8825] = {2: (40.0, 26.0, 0.0)}  # GPSInfo
        kw["exif"] = ex
    im.save(buf, format="JPEG", quality=95, **kw)
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------- catalog (synthetic)

def _write_inputs(tmp, s3_extra=()):
    """Synthetic census / split / requests / exposure: fam_dev1 (dev, exposed), fam_dev2 (dev, not exposed),
    fam_test1 (test)."""
    img = tmp / "img"
    products, splits = {}, {}
    n = 0
    for fam, item, split in (("fam_dev1", "id_1", "dev"), ("fam_dev2", "id_2", "dev"), ("fam_test1", "id_3", "test")):
        metas = []
        for k in range(3):
            n += 1
            data = jpeg(pattern=17 * n)          # distinct bytes per photo (never Python's randomised hash())
            rel = f"WOMEN/Tees/{item}/01_{k + 1}_front.jpg"
            (img / rel).parent.mkdir(parents=True, exist_ok=True)
            (img / rel).write_bytes(data)
            metas.append(dict(photo_id=f"01_{k + 1}_front.jpg", sha256=hashlib.sha256(data).hexdigest(), view="1_front",
                              width=40, height=60))
        products[f"WOMEN/Tees/{item}/01"] = dict(category="WOMEN/Tees", directory_item_id=item, family=fam,
                                                 partition_item_id=item, photo_meta=metas, photos=[])
        splits[fam] = split
    (tmp / "census.json").write_text(json.dumps(dict(products=products)))
    (tmp / "split.json").write_text(json.dumps(dict(splits=splits, dev_exposed_at_split=["fam_dev1"])))
    (tmp / "requests.json").write_text(json.dumps([dict(family="fam_dev1", product="WOMEN/Tees/id_1/01",
                                                        product_description="the tee", request="Show me the hem.",
                                                        scope="whole named line", kind="part", target="hem",
                                                        request_id="r1", slot=0)]))
    (tmp / "exposure.csv").write_text("family_key,source,source_alias,exposure_purpose,first_exposed,notes\n"
                                      "inshop:id_1,x,x,x,2026-10-15,x\n")
    (tmp / "s3.json").write_text(json.dumps(dict(families=["fam_test1", *s3_extra])))
    return dict(census=tmp / "census.json", split=tmp / "split.json", requests=tmp / "requests.json",
                dev_exposure=tmp / "exposure.csv", s3_files=(tmp / "s3.json",), images=img)


def test_catalog_offers_only_exposed_dev_families(tmp_path):
    cat = CAT.Catalog(**_write_inputs(tmp_path))
    assert list(cat.products) == ["WOMEN/Tees/id_1/01"]
    assert cat.products["WOMEN/Tees/id_1/01"]["noun"] == "the tee"
    assert len(cat.test_hashes) == 3 and len(cat.unexposed_dev_hashes) == 3
    assert not (set(cat.photos) & cat.test_hashes)
    assert all(ph["family"] == "fam_dev1" for ph in cat.photos.values())


def test_catalog_refuses_a_dev_family_listed_in_step3(tmp_path):
    with pytest.raises(CAT.CatalogError):
        CAT.Catalog(**_write_inputs(tmp_path, s3_extra=("fam_dev1",)))


@pytest.mark.skipif(not HAVE_DATA, reason="local census / photos absent")
def test_real_catalog_is_dev_only_and_disjoint_from_step3():
    cat = CAT.Catalog()
    splits = json.loads(CAT.SPLIT.read_text())["splits"]
    s3 = CAT.s3_families()
    assert cat.products and all(splits[p["family"]] == "dev" and p["family"] not in s3 for p in cat.products.values())
    assert not (set(cat.photos) & cat.test_hashes)
    assert all(3 <= len(p["photos"]) <= 8 for p in cat.products.values())


# ---------------------------------------------------------------------------------------------- upload guard

def test_normalise_drops_metadata_and_fits_the_cap():
    big = jpeg(1600, 1200, exif=True)
    assert b"PhoneMaker" in big
    out, (w, h) = G.normalise(big)
    assert w * h <= G.MAX_PIXELS and abs(w / h - 4 / 3) < 0.01
    im = Image.open(io.BytesIO(out))
    assert not im.getexif() and b"PhoneMaker" not in out
    small, wh = G.normalise(jpeg(40, 60))
    assert wh == (40, 60)          # never upscaled
    with pytest.raises(G.Refused):
        G.normalise(b"not an image")


def _index(files, tmp, unexposed=()):
    idx = G.PhotoIndex(dict(test=list(files), unexposed_dev=list(unexposed)), tmp / "ph.json")
    idx.build()
    assert idx.error is None
    return idx


def smooth_photo(w=400, h=600, seed=0):
    """Photo-like test image (smooth gradient + soft shapes): perceptual hashes behave as on real photos, unlike the
    high-frequency stripes of jpeg(), whose pHash moves 20+ bits on any re-encode."""
    from PIL import ImageDraw, ImageFilter
    im = Image.new("RGB", (w, h))
    for y in range(h):
        for x in range(0, w, 4):
            im.paste((int(255 * y / h), (x * 3 + seed * 40) % 255, 120), (x, y, x + 4, y + 1))
    d = ImageDraw.Draw(im)
    d.ellipse((w * .2, h * .1, w * .7, h * .5), fill=(30 + seed * 50, 60, 200))
    d.rectangle((w * .4, h * .55, w * .9, h * .9), fill=(220, 200 - seed * 60, 40))
    buf = io.BytesIO()
    im.filter(ImageFilter.GaussianBlur(3)).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def test_guard_refuses_test_photos_exactly_and_as_near_copies(tmp_path):
    test_img = tmp_path / "t.jpg"
    test_img.write_bytes(smooth_photo(seed=0))
    idx = _index([test_img], tmp_path)
    th = {hashlib.sha256(test_img.read_bytes()).hexdigest()}
    with pytest.raises(G.Refused, match="from our test set"):
        G.check_and_store(test_img.read_bytes(), th, idx, {}, tmp_path / "up")
    resized = io.BytesIO()
    Image.open(test_img).resize((300, 450)).save(resized, format="JPEG", quality=80)
    with pytest.raises(G.Refused, match="from our test set") as e:          # a near copy: same plain sentence
        G.check_and_store(resized.getvalue(), th, idx, {}, tmp_path / "up")
    assert not re.search(r"[0-9]|hash|distance|rule", str(e.value), re.I)
    big = io.BytesIO()
    Image.open(test_img).resize((1200, 1800)).save(big, format="PNG")     # upscaled, other format
    with pytest.raises(G.Refused, match="from our test set"):
        G.check_and_store(big.getvalue(), th, idx, {}, tmp_path / "up")
    other = Image.open(io.BytesIO(smooth_photo(seed=2))).rotate(90, expand=True)
    buf = io.BytesIO()
    other.save(buf, format="JPEG")
    rec = G.check_and_store(buf.getvalue(), th, idx, {}, tmp_path / "up")
    assert rec["source"] == "upload" and Path(rec["file"]).exists()
    assert hashlib.sha256(Path(rec["file"]).read_bytes()).hexdigest() == rec["sha256"]


def test_guard_refuses_unexposed_dev_photos_and_maps_exposed_ones(tmp_path):
    idx = _index([], tmp_path)
    data = jpeg(pattern=9)
    sha = hashlib.sha256(data).hexdigest()
    with pytest.raises(G.Refused, match="This catalogue photo can't be used here"):
        G.check_and_store(data, set(), idx, {}, tmp_path / "up", unexposed_dev={sha})
    rec = G.check_and_store(data, set(), idx, {sha: dict(wh=(40, 60), file="/x.jpg")}, tmp_path / "up")
    assert rec == dict(sha256=sha, wh=[40, 60], source="dev", file="/x.jpg")


def test_normalise_drops_xmp_and_comments(tmp_path):
    xmp = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           b'<rdf:Description xmlns:exif="http://ns.adobe.com/exif/1.0/" exif:GPSLatitude="40,54.6N"/></rdf:RDF>'
           b'</x:xmpmeta>')
    buf = io.BytesIO()
    Image.open(io.BytesIO(jpeg(1600, 1200))).save(buf, format="JPEG", xmp=xmp, comment=b"home address here")
    data = buf.getvalue()
    assert b"GPSLatitude" in data and b"home address" in data
    out, _ = G.normalise(data)
    assert b"GPSLatitude" not in out and b"home address" not in out and b"xmpmeta" not in out
    im = Image.open(io.BytesIO(out))
    assert not im.info.get("xmp") and not im.info.get("comment") and not im.getexif()


def test_guard_refuses_mirrored_letterboxed_and_unexposed_dev_copies(tmp_path):
    test_img, dev_img = tmp_path / "t.jpg", tmp_path / "d.jpg"
    test_img.write_bytes(smooth_photo(seed=0))
    dev_img.write_bytes(smooth_photo(seed=3))
    idx = _index([test_img], tmp_path, unexposed=[dev_img])
    th = {hashlib.sha256(test_img.read_bytes()).hexdigest()}
    src = Image.open(test_img)
    mirrored = io.BytesIO()
    src.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(mirrored, format="JPEG")
    with pytest.raises(G.Refused, match="from our test set"):
        G.check_and_store(mirrored.getvalue(), th, idx, {}, tmp_path / "up")
    boxed = Image.new("RGB", (src.width + 300, src.height + 60), (0, 0, 0))
    boxed.paste(src, (150, 30))
    lb = io.BytesIO()
    boxed.save(lb, format="JPEG")
    with pytest.raises(G.Refused, match="from our test set"):
        G.check_and_store(lb.getvalue(), th, idx, {}, tmp_path / "up")
    small = io.BytesIO()
    Image.open(dev_img).resize((300, 450)).save(small, format="JPEG", quality=80)
    with pytest.raises(G.Refused, match="catalogue photo"):
        G.check_and_store(small.getvalue(), th, idx, {}, tmp_path / "up")


def test_guard_refuses_an_unreadable_file_without_raising_anything_else(tmp_path):
    idx = _index([], tmp_path)
    with pytest.raises(G.Refused, match="not a readable photo") as e:
        G.check_and_store(b"\x01\x02\x03", set(), idx, {}, tmp_path / "up")
    assert "Error" not in str(e.value)          # no exception class names for visitors


def test_guard_refuses_uploads_until_the_test_index_is_ready(tmp_path):
    idx = G.PhotoIndex(dict(test=[]), tmp_path / "ph.json")
    with pytest.raises(G.Refused, match="being prepared"):
        G.check_and_store(jpeg(pattern=1), set(), idx, {}, tmp_path / "up")


# ---------------------------------------------------------------------------------------------- scoring

def _gold(states):
    photos = {f"p{i}": dict(state=s, boxes=[[100, 100, 300, 400]] if s == "SUFFICIENT" else [], wh=(750, 1101))
              for i, s in enumerate(states, 1)}
    return SCO.reference_gold(list(photos), photos)


def _pred(status, image=None, box=None, raw=""):
    return dict(status=status, image=image, box_px=box, raw=raw, reason="bad" if status == "INVALID" else None)


def test_verdicts_follow_the_benchmark_ladder_for_answerable_references():
    g = _gold(["SUFFICIENT", "VISIBLE_INSUFFICIENT", "ABSENT"])
    ids = ["p1", "p2", "p3"]
    assert SCO.set_label(g, ids) == "ANSWERABLE"
    assert SCO.verdict(g, ids, _pred("FOUND", 1, [105, 110, 295, 390]))["code"] == "correct"
    v = SCO.verdict(g, ids, _pred("FOUND", 1, [500, 600, 700, 900]))
    assert v["code"] == "wrong_box" and v["iou"] == 0
    assert SCO.verdict(g, ids, _pred("FOUND", 2, [105, 110, 295, 390]))["code"] == "wrong_photo"
    assert SCO.verdict(g, ids, _pred("NOT_VISIBLE"))["code"] == "false_abstention"
    assert SCO.verdict(g, ids, _pred("INVALID"))["code"] == "invalid"
    assert SCO.verdict(g, ids, None, infra_error="boom")["code"] == "no_answer"


def test_verdicts_for_unanswerable_references_and_hidden_photos():
    g = _gold(["SUFFICIENT", "VISIBLE_INSUFFICIENT", "ABSENT"])
    ids = ["p2", "p3"]                       # the sufficient photo hidden -> INSUFFICIENT_DETAIL
    assert SCO.set_label(g, ids) == "INSUFFICIENT_DETAIL"
    assert SCO.verdict(g, ids, _pred("INSUFFICIENT_DETAIL"))["code"] == "correct_abstain"
    assert SCO.verdict(g, ids, _pred("NOT_VISIBLE"))["code"] == "abstain_wrong_kind"
    v = SCO.verdict(g, ids, _pred("FOUND", 1, [10, 10, 50, 50]))
    assert v["code"] == "unsupported_box" and v["label"].count("but") == 0
    assert SCO.set_label(g, ["p3"]) == "NOT_VISIBLE"


def test_best_and_scoreboard_count_wins_only_when_correct():
    v = {"a": dict(code="false_abstention", rank=1, iou=None, correct=False),
         "b": dict(code="wrong_box", rank=3, iou=0.3, correct=False),
         "c": dict(code="wrong_box", rank=3, iou=0.4, correct=False)}
    assert SCO.best(v) == ["c"]
    runs = [dict(reference=dict(kind="critic"), best=["c"], best_is_correct=False,
                 contestants={k: dict(display=k, verdict=x) for k, x in v.items()})]
    board = SCO.scoreboard(runs)
    assert board["c"]["best"] == 0 and board["c"]["runs"] == 1 and board["c"]["correct"] == 0


# ---------------------------------------------------------------------------------------------- Claude (fake client)

class FakeMessages:
    def __init__(self, replies, fail=None):
        self.replies, self.fail, self.calls = list(replies), fail, []

    def create(self, **params):
        self.calls.append(params)
        if self.fail:
            raise self.fail
        text = self.replies.pop(0)
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
                                     model=params["model"], usage=types.SimpleNamespace(input_tokens=5000,
                                                                                         output_tokens=200))


def _client(msgs):
    c = types.SimpleNamespace(messages=msgs)
    return lambda: c


def _gallery(tmp, n=3):
    files = []
    for k in range(n):
        p = tmp / f"g{k}.jpg"
        p.write_bytes(jpeg(750, 1101, pattern=k))
        files.append(p)
    return files


def test_contestant_uses_the_benchmark_request_and_settles_spend_at_list_price(tmp_path):
    cfg = AR.load_config()
    spend = CL.Spend(cfg, 5.0, tmp_path / "ledger.jsonl")
    msgs = FakeMessages(['{"status":"FOUND","image_id":2,"bbox_2d":[10,20,300,400]}'])
    files = _gallery(tmp_path)
    prompt = RM.REGISTRY["one_step"]["prompt"]["json"]("the tee", "Show me the hem.", "whole named line")
    assert prompt == PR.qwen_prompt("the tee", "Show me the hem.", "whole named line")
    raw, meta = CL.run_contestant(_client(msgs), spend, cfg, "claude_sonnet55", prompt, files)
    p = msgs.calls[0]
    assert p["model"] == "claude-sonnet-5-5" and "fallbacks" not in p
    assert p["output_config"]["format"]["schema"] == AR.SCHEMAS["one_step"]
    texts = [b["text"] for b in p["messages"][0]["content"] if b["type"] == "text"]
    assert texts[:2] == ["Image 1:\n", "\n"] and texts[-1] == prompt
    imgs = [b for b in p["messages"][0]["content"] if b["type"] == "image"]
    assert [base64.standard_b64decode(b["source"]["data"]) for b in imgs] == [f.read_bytes() for f in files]
    m = cfg["models"]["claude_sonnet55"]
    assert meta["cost_usd"] == round((5000 * m["price_in_per_mtok"] + 200 * m["price_out_per_mtok"]) / 1e6, 5)
    rows = spend.ledger.rows()
    assert [r["kind"] for r in rows] == ["reserve", "settle"] and all(r["source"] == "demo" for r in rows)
    assert spend.demo_spent() == (pytest.approx(meta["cost_usd"], abs=1e-5), 0)


def test_spend_cap_refuses_and_rejected_calls_are_not_billed(tmp_path):
    cfg = AR.load_config()
    spend = CL.Spend(cfg, 0.05, tmp_path / "ledger.jsonl")
    with pytest.raises(CL.SpendRefused):
        spend.check(0.06)
    err = Exception("bad request")
    err.status_code = 400
    with pytest.raises(Exception):
        CL.run_contestant(_client(FakeMessages([], fail=err)), spend, cfg, "claude_opus55", "p", _gallery(tmp_path, 1))
    assert spend.demo_spent() == (0.0, 0)
    err2 = Exception("timeout")
    with pytest.raises(Exception):
        CL.run_contestant(_client(FakeMessages([], fail=err2)), spend, cfg, "claude_opus55", "p", _gallery(tmp_path, 1))
    settled, open_ = spend.demo_spent()
    assert settled > 0 and open_ == 0            # usage unknown: the worst case is kept


def test_reference_is_validated_and_critique_maps_labels(tmp_path):
    cfg = AR.load_config()
    spend = CL.Spend(cfg, 5.0, tmp_path / "ledger.jsonl")
    files = _gallery(tmp_path)
    ref = dict(anchor="hem", evidence_demand="stitches", checklist=["separate stitches"], summary="s", photos=[
        dict(image=1, state="SUFFICIENT", failed_item=None, reasons=[], boxes=[[100, 800, 900, 900], [5, 5, 4, 4]],
             why="clear"),
        dict(image=2, state="VISIBLE_INSUFFICIENT", failed_item="separate stitches", reasons=["TOO_SMALL"],
             boxes=[[1, 1, 2, 2]], why="far"),
        dict(image=3, state="SUFFICIENT", failed_item=None, reasons=[], boxes=[], why="?")])
    msgs = FakeMessages([json.dumps(ref)])
    out, meta = CL.run_reference(_client(msgs), spend, cfg, "the tee", "Show me the hem.", "whole named line", files)
    assert msgs.calls[0]["system"] == CL.REFERENCE_RULES
    p1, p2, p3 = out["photos"]
    assert p1["boxes_norm"] == [[100, 800, 900, 900]] and p1["problem"] == "malformed boxes dropped"
    assert p1["boxes_px"] == [pytest.approx([75.0, 880.8, 675.0, 990.9])]
    assert p2["boxes_norm"] == [] and p3["problem"] == "SUFFICIENT without a valid box"
    crit = FakeMessages([json.dumps(dict(comments=[dict(label="A", comment="good"), dict(label="B", comment="bad")],
                                         overall="fine"))])
    answers = [dict(label="A", colour="#f00", text="FOUND", verdict="Correct", image=1, box_px=[10, 10, 50, 50]),
               dict(label="B", colour="#00f", text="NOT_VISIBLE", verdict="false abstention", image=None, box_px=None)]
    comments, overall, _ = CL.run_critique(_client(crit), spend, cfg, "the tee", "Show me the hem.", "whole named line",
                                           files, dict(photos=[dict(image=1, state="SUFFICIENT", why="",
                                                                    boxes_px=[[75, 880, 675, 990]])]), answers, "gold")
    assert comments == {"A": "good", "B": "bad"} and overall == "fine"
    sent = crit.calls[0]["messages"][0]["content"]
    assert sum(b["type"] == "image" for b in sent) == 1        # only the chosen photo, drawn


# ---------------------------------------------------------------------------------------------- worker

def test_worker_materialise_checks_bytes_and_paths(tmp_path):
    (tmp_path / "img").mkdir()
    good = jpeg(pattern=4)
    (tmp_path / "img/a.jpg").write_bytes(good)
    sha = hashlib.sha256(good).hexdigest()
    out = W.materialise([dict(sha256=sha, rel="a.jpg")], tmp_path / "img", tmp_path)
    assert out[0][1] == sha
    with pytest.raises(W.PhotoError):
        W.materialise([dict(sha256="0" * 64, rel="a.jpg")], tmp_path / "img", tmp_path)
    with pytest.raises(W.PhotoError):
        W.materialise([dict(sha256=sha, rel="../img/a.jpg/../../x")], tmp_path / "img", tmp_path)
    up = W.materialise([dict(sha256=sha, data_b64=base64.b64encode(good).decode())], tmp_path / "img", tmp_path)
    assert up[0][0].read_bytes() == good
    with pytest.raises(W.PhotoError):
        W.materialise([dict(sha256="1" * 64, data_b64=base64.b64encode(good).decode())], tmp_path / "img", tmp_path)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_worker_http_requires_the_token(tmp_path):
    class Eng:
        device, loaded = "cpu", {}

        def models(self):
            return ["qwen3vl4b"]

        def generate(self, key, prompt, paths):
            return '{"status":"NOT_VISIBLE","image_id":null,"bbox_2d":null}', dict(n=len(paths))
    (tmp_path / "img").mkdir()
    data = jpeg(pattern=5)
    (tmp_path / "img/a.jpg").write_bytes(data)
    port = _free_port()
    from http.server import ThreadingHTTPServer
    eng, lock = Eng(), threading.Lock()
    srv = ThreadingHTTPServer(("127.0.0.1", port), W.make_handler(eng, "tok", tmp_path / "img", tmp_path, lock,
                                                                 W.Jobs(eng, lock)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        import server as SV
        with pytest.raises(RuntimeError, match="401"):
            SV.WorkerClient(f"http://127.0.0.1:{port}", "wrong").health()
        c = SV.WorkerClient(f"http://127.0.0.1:{port}", "tok")
        assert c.health()["models"] == ["qwen3vl4b"]
        r = c.generate("qwen3vl4b", "p", [dict(sha256=hashlib.sha256(data).hexdigest(), rel="a.jpg")], poll_s=0.05)
        assert r["meta"] == {"n": 1}
        with pytest.raises(RuntimeError, match="400"):
            c.generate("qwen3vl8b", "p", [])
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------------------------- server end to end

@pytest.fixture(scope="session")
def gold():
    """The benchmark's S2 dev labels, built (a few seconds) into the demo's own cache when missing."""
    if not HAVE_DATA:
        pytest.skip("local census / photos absent")
    return CAT.build_gold(GOLD_DIR)


@pytest.fixture
def demo_server(tmp_path, monkeypatch, gold):
    import server as SV
    monkeypatch.setattr(CAT, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(G.PhotoIndex, "build", lambda self: (self._set([], [], []), None)[1])
    import argparse
    args = argparse.Namespace(
        port=_free_port(), key_file=str(tmp_path / "missing_key"), demo_cap=5.0, ledger=str(tmp_path / "ledger.jsonl"),
        colab_url=None, colab_token=None, no_local_worker=True, worker_python="/nonexistent", no_gold=True, fake=True)
    demo = SV.Demo(args)
    if (gold / "dev_gold.json").exists():
        demo.cat._load_gold(gold)
    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), SV.make_handler(demo, args.port))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield demo, f"http://127.0.0.1:{args.port}"
    srv.shutdown()


def call(base, path, body=None, headers=None):
    hd = {"Content-Type": "application/json", "X-ShowMe-Demo": "1", **(headers or {})}
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=hd,
                                 method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req) as r:
            ct = r.headers.get("Content-Type", "")
            data = r.read()
            return r.status, (json.loads(data) if "json" in ct else data), r.headers
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), e.headers


def wait_done(base, rid):
    for _ in range(100):
        _, run, _ = call(base, f"/api/run?id={rid}")
        if run["status"] == "done":
            return run
        time.sleep(0.1)
    raise AssertionError("run did not finish")


def test_server_pages_photos_and_request_guards(demo_server):
    demo, base = demo_server
    code, body, hd = call(base, "/")
    assert code == 200 and b"ShowMe-Bench" in body and "default-src 'self'" in hd["Content-Security-Policy"]
    sha = next(iter(demo.cat.photos))
    assert call(base, f"/photo/{sha}")[0] == 200
    assert call(base, f"/photo/{next(iter(demo.cat.test_hashes))}")[0] == 404
    assert call(base, "/api/status", headers={"Host": "evil.example"})[0] == 403
    req = urllib.request.Request(base + "/api/run", data=b"{}", headers={"Content-Type": "application/json"},
                                 method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 403
    st = call(base, "/api/status")[1]
    avail = {m["key"] for m in st["models"] if m["available"]}
    assert avail == {"fake_json", "fake_native"} and not st["critic"]["available"]
    # no server internals for visitors: no budget, paths, worker errors or exception texts; neutral reasons
    assert st["live"] is True and "budget_usd" not in st["spend"] and "local_worker" not in st
    blob = json.dumps(st)
    assert str(root) not in blob and str(REPO) not in blob and "/Users/" not in blob and "Error" not in blob
    assert "--key-file" not in blob
    assert {m["why"] for m in st["models"] if not m["available"]} <= {"Offline", "Needs API access"}
    assert st["critic"]["why"] == "Needs API access"
    code, cfg, hd = call(base, "/config.js")
    assert code == 200 and b'window.SHOWME_API = ""' in cfg and hd["Content-Type"].startswith("text/javascript")


def test_server_run_with_fake_models_and_a_hidden_photo(demo_server):
    demo, base = demo_server
    def mixed(g):     # a gold request with photos that show the part and photos that do not
        states = [x["state"] for x in g["photos"].values()]
        return "SUFFICIENT" in states and any(x != "SUFFICIENT" for x in states)
    pick = next(((p, g) for p in demo.cat.products.values() for g in p["gold"]
                 if mixed(g) and set(g["photos"]) >= {x["sha256"] for x in p["photos"]}), None)
    prod, g = pick or (next(iter(demo.cat.products.values())), dict(request="Show me the collar.", scope="whole"))
    if pick is None:
        prod["gold"] = []
    shas = [p["sha256"] for p in prod["photos"]]
    body = dict(product_id=prod["id"], photos=shas, noun=prod["noun"], request=g["request"], scope=g["scope"],
                models=["fake_json", "fake_native", "claude_opus55"], critic=True)
    code, est, _ = call(base, "/api/estimate", body)
    assert code == 200 and est["worst_usd"] == 0 and est["models"] == ["fake_json", "fake_native"]
    code, r, _ = call(base, "/api/run", body)
    run = wait_done(base, r["id"])
    assert set(run["contestants"]) == {"fake_json", "fake_native"}
    assert all(c["status"] == "done" and c["parsed"]["status"] for c in run["contestants"].values())
    if prod["gold"]:
        assert run["reference"]["kind"] == "gold" and all("verdict" in c for c in run["contestants"].values())
        ref = run["reference"]["photos"]
        keep = [s for s in shas if ref[s]["state"] != "SUFFICIENT"]
        if keep and len(keep) < len(shas):
            r2 = call(base, "/api/run", dict(body, photos=keep, hidden=[s for s in shas if s not in keep]))[1]
            run2 = wait_done(base, r2["id"])
            assert run2["reference"]["set_label"] in ("INSUFFICIENT_DETAIL", "NOT_VISIBLE")
            assert run2["input"]["hidden"]
    assert call(base, "/api/runs")[1]["runs"]
    assert call(base, "/api/run", dict(body, photos=shas + [next(iter(demo.cat.test_hashes))]))[0] == 400
    other = next(p for p in demo.cat.products.values() if p["id"] != prod["id"])
    assert call(base, "/api/run", dict(body, photos=[other["photos"][0]["sha256"]]))[0] == 400


def test_server_paid_run_needs_confirmation(demo_server, tmp_path):
    demo, base = demo_server
    demo.claude_ready = lambda: True
    prod = next(iter(demo.cat.products.values()))
    body = dict(product_id=prod["id"], photos=[p["sha256"] for p in prod["photos"]], noun=prod["noun"],
                request="Show me the collar.", scope="whole", models=["claude_sonnet55"], critic=False)
    est = call(base, "/api/estimate", body)[1]
    assert est["worst_usd"] > 0
    code, err, _ = call(base, "/api/run", body)
    assert code == 400 and "confirm" in err["error"]
    code, err, _ = call(base, "/api/run", dict(body, confirm_usd="nan"))
    assert code == 400 and "confirm" in err["error"]
    demo.spend.cap = 0.0001
    code, err, _ = call(base, "/api/run", dict(body, confirm_usd=est["worst_usd"]))
    assert code == 400 and "cap" in err["error"] and "$" not in err["error"]
    assert not demo.active


def test_server_bad_input_never_leaks_the_run_slot(demo_server):
    demo, base = demo_server
    prod = next(iter(demo.cat.products.values()))
    body = dict(product_id=prod["id"], photos=[p["sha256"] for p in prod["photos"]], noun=prod["noun"],
                request="Show me the collar.", scope="whole", models=["fake_json"], critic=False)
    assert call(base, "/api/run", dict(body, hidden=5))[0] == 400
    assert not demo.active
    code, r, _ = call(base, "/api/run", body)
    assert code == 200 and wait_done(base, r["id"])["contestants"]["fake_json"]["status"] == "done"
    assert not demo.active
    st = call(base, "/api/colab", dict(url="http://evil.example", token="x"))[1]
    assert st["connected"] is False and "https" in st["error"]


# ---------------------------------------------------------------------------------------------- results view

NUMBERS, LITERALS, REPORT = root / "report/NUMBERS.json", root / "report/LITERALS.json", root / "report/REPORT.md"
SLIDES = root / "report/SLIDES.md"


def _display():
    import models as MREG
    cfg = AR.load_config()
    return {**MREG.DISPLAY, **{k: cfg["models"][k]["display"] for k in RES.API}}


def _lits(obj):
    if isinstance(obj, dict):
        if set(obj) == {"lit", "text"}:
            yield obj
            return
        for v in obj.values():
            yield from _lits(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _lits(v)


def _prose(obj, skip=("id", "text", "value", "sha256", "path", "report", "key", "schema")):
    """Every plain string a person reads on the Results view (number cells and literals excluded)."""
    if isinstance(obj, dict):
        if set(obj) in ({"id", "text", "value"}, {"lit", "text"}, {"count", "text"}):
            return
        for k, v in obj.items():
            if k not in skip:
                yield from _prose(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _prose(v)
    elif isinstance(obj, str):
        yield obj


def test_results_numbers_are_the_ledgers_formatted_values_as_the_report_cites_them():
    res = RES.build(_display())
    led = json.loads(NUMBERS.read_text())["entries"]
    report = REPORT.read_text() + SLIDES.read_text()        # the two ledger-cited documents
    cells = list(RES.cells(res))
    assert len({c["id"] for c in cells}) >= 60
    for c in cells:
        e = led[c["id"]]
        assert c["text"] == format(e["value"], e["fmt"]) and c["value"] == e["value"], c["id"]
        assert f"{c['text']}<!--#{c['id']}-->" in report, c["id"]      # the page prints what the report prints
    lits = json.loads(LITERALS.read_text())["literals"]
    used = list(_lits(res))
    assert {x["lit"] for x in used} == {"ci", "iou"}
    for x in used:
        assert x["text"] in lits[x["lit"]]["values"] and f"{x['text']}<!--#lit:{x['lit']}-->" in report
    ids = lambda obj: [c["id"] for c in RES.cells(obj)]          # noqa: E731
    # title and subtitle: requests and families from the ledger, the model count from the table itself
    assert res["title"] == "Results on the test set"
    sub = res["subtitle"]
    assert ids(sub) == ["n.orig", "n.families"] and {"count": "models", "text": str(len(res["rows"]))} in sub
    assert len(res["rows"]) == 7
    # one table, all seven models sorted by G@0.5 (highest first); the Claude rows are tagged "API", carry only the
    # ledger's descriptive entries and fill every column (box given the right photo, BTS2, says no when unclear)
    assert {r["key"] for r in res["rows"]} == set(RES.OPEN + RES.API)
    g = [r["g50"]["est"]["value"] for r in res["rows"]]
    assert g == sorted(g, reverse=True) and res["rows"][0]["key"] == "claude_opus55"
    assert all((r["tag"] == "API") == (r["key"] in RES.API) for r in res["rows"])
    api = {c["id"] for r in res["rows"] if r["tag"] for c in RES.cells(r)}
    assert api and all(led[i].get("role") == "descriptive" and i.startswith("api.") for i in api)
    claude = lambda i: i.startswith(("api.", "apx."))          # noqa: E731 - base Claude runs and the later extension
    assert all(led[c["id"]].get("role") is None for c in cells if c["id"] not in api and not claude(c["id"]))
    assert all(led[c["id"]].get("role") == "descriptive" for c in cells if claude(c["id"]))
    for r in res["rows"]:
        k = r["key"]
        if r["tag"]:
            assert r["boxcond"]["id"] == f"api.{k}.box" and r["bts2"]["est"]["id"] == f"api.{k}.bts2"
            assert r["bts2"]["conditional"] and r["saysno"]["id"] == f"api.{k}.abst"
            assert "Anthropic API" in r["tag_help"] and "not part of the planned tests" in r["tag_help"]
        else:
            assert r["boxcond"]["id"] == f"boxcond.{k}" and r["saysno"]["id"] == f"fa.{k}.recall"
    cols = res["columns"]
    assert [c["key"] for c in cols] == ["g50", "photo", "boxcond", "bts2", "saysno"]
    assert [c["label"] for c in cols][2:] == ["Box given the right photo", "BTS₂", "Says no when unclear"]
    assert "n.Dnat" in ids(cols[4]["help"]) and "Not visible or Insufficient detail" in "".join(
        x for x in cols[4]["help"] if isinstance(x, str))
    b = res["baseline"]
    assert b["name"] == "Always says Not visible" and [b["g50"]["id"], b["photo"]["id"], b["bts2"]["id"]] == \
        ["base.nv.g50", "base.nv.photo", "base.nv.bts2"] and b["boxcond"] is None and b["saysno"] is None
    assert ids(res["definitions"]) == ["n.N_edit"] and "BTS₂" in "".join(x for x in res["definitions"]
                                                                       if isinstance(x, str))
    # three cross-model findings, from the ledger ids the report and slides cite
    f1, f2, f3 = res["findings"]
    assert ids(f1["big"]) == ["api.claude_opus55.g50"] and ids(f1["sub"]) == ["g50.qwen3vl4b"]
    assert "Claude Opus 5.5" in f1["label"] and "Qwen3-VL-4B" in f1["sub"][0]
    assert ids(f2["big"]) == ["fa.qwen3vl4b.ubox", "fa.internvl35_8b.ubox"]
    assert ids(f3["big"]) == ["sl.ts.migician.gain", "sl.ts.qwen3vl8b.gain"]
    assert led["ts.migician.gd.lo"]["value"] <= 0 <= led["ts.migician.gd.hi"]["value"]
    assert "not significant for Migician" in f3["sub"][0]
    # the two-step chart: every model, by one-step G@0.5; two-step only on the four main open models; the planned-test
    # mark follows the ledger and agrees with the report
    two = res["two_step"]["rows"]
    assert {r["key"] for r in two} == set(RES.OPEN + RES.API)
    one = [r["one"]["value"] for r in two]
    assert one == sorted(one, reverse=True) and [r["key"] for r in two][:2] == ["claude_opus55", "claude_sonnet55"]
    assert {r["key"] for r in two if r["two"]} == set(RES.TWO_STEP) | {k for k in RES.API if f"apx.{k}.g2" in led}
    notes = {r["key"]: r["note"] for r in two if not r["two"]}
    want = {k: "API · two-step not run" for k in RES.API if f"apx.{k}.g2" not in led}
    assert notes == {**want, "qwen2vl7b": "not run two-step"}
    assert all(r["note"] == "API · added after the main results" for r in two if r["key"] in RES.API and r["two"])
    assert two[-1]["key"] == "qwen2vl7b" and two[-1]["name"] == "Qwen2-VL-7B (control)"
    assert [r["one"]["id"] for r in two if r["key"] in RES.API] == ["api.claude_opus55.g50", "api.claude_sonnet55.g50"]
    assert [x if isinstance(x, str) else x["text"] for c in res["two_step"]["columns"] for x in c] == \
        ["Model", "G@0.5", "One → two steps", "Gain [", "95%", " CI]", "Planned test"]
    marks = [r["test"] for r in two if r["test"]]
    h3_rejected = led["H3.p"]["value"] < led["alpha"]["value"]           # Holm-adjusted p vs alpha, from the ledger
    assert len(marks) == 1 and marks[0]["id"] == "H3" and marks[0]["passed"] == h3_rejected is True
    assert marks[0]["label"] == "Planned test ✓" and ids(marks[0]["help"]) == ["H3.T", "H3.p"]
    assert "exploratory" in marks[0]["help"][-1]
    assert res["footer"] == "Full details, methods and limitations: see the report."
    assert res["footer_help"] == "Numbers are taken directly from the report."


def test_results_prose_types_no_numbers_and_names_no_photo():
    d = _display()
    res = RES.build(d)
    allowed = sorted(d.values(), key=len, reverse=True) + ["G@0.5", "BTS₂", "H3"]
    texts = list(_prose(res))
    assert len(texts) > 15
    for s in texts:
        for a in allowed:
            s = s.replace(a, "")
        assert not re.search(r"[0-9]", s), s
    blob = json.dumps(res)
    assert "/photo/" not in blob and '"photos":' not in blob and "request_id" not in blob
    assert re.findall(r"[0-9a-f]{64}", blob) == [res["ledger"]["sha256"]]     # no photo hash, only the ledger's


def test_results_refuse_a_broken_ledger_or_a_wrong_role(tmp_path):
    d = json.loads(NUMBERS.read_text())
    bad = tmp_path / "missing.json"
    bad.write_text(json.dumps(dict(d, entries={k: v for k, v in d["entries"].items() if k != "g50.qwen3vl8b"})))
    with pytest.raises(RES.ResultsError, match="g50.qwen3vl8b"):
        RES.build(_display(), RES.Ledger(bad))
    for eid, role in (("api.claude_opus55.g50", None), ("g50.migician", "descriptive")):
        e = dict(d["entries"][eid])
        e.pop("role", None)
        if role:
            e["role"] = role
        f = tmp_path / f"{eid}.json"
        f.write_text(json.dumps(dict(d, entries={**d["entries"], eid: e})))
        with pytest.raises(RES.ResultsError, match="role"):
            RES.build(_display(), RES.Ledger(f))
    with pytest.raises(RES.ResultsError):
        RES.Ledger(tmp_path / "nope.json")


@pytest.fixture
def results_server():
    """The demo's HTTP handler with no catalog behind it: the Results view needs no photos and no model."""
    import server as SV
    from http.server import ThreadingHTTPServer
    port = _free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), SV.make_handler(types.SimpleNamespace(), port))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()


def test_results_endpoint_serves_the_ledger_and_fails_closed(results_server, tmp_path, monkeypatch, caplog):
    base = results_server
    code, body, hd = call(base, "/api/results")
    assert code == 200 and hd["Content-Type"] == "application/json"
    assert body == json.loads(json.dumps(RES.build(_display())))
    assert body["ledger"] == dict(path="report/NUMBERS.json", report="report/REPORT.md",
                                  sha256=hashlib.sha256(NUMBERS.read_bytes()).hexdigest())
    assert call(base, "/api/results", headers={"Host": "evil.example"})[0] == 403
    d = json.loads(NUMBERS.read_text())
    del d["entries"]["bts2.qwen3vl8b.hi"]
    broken = tmp_path / "NUMBERS.json"
    broken.write_text(json.dumps(d))
    monkeypatch.setattr(RES, "LEDGER", broken)
    code, err, _ = call(base, "/api/results")
    assert code == 500 and err["error"] == "The results could not be loaded."       # details go to the log only
    assert "bts2.qwen3vl8b.hi" in caplog.text


@pytest.mark.skipif(not HAVE_STATIC, reason="demo page files absent")
def test_results_page_is_served_types_no_result_numbers_and_shows_no_photos(results_server):
    base = results_server
    code, page, hd = call(base, "/")
    assert code == 200 and "script-src 'self'" in hd["Content-Security-Policy"]
    html = page.decode()
    assert 'id="view-results"' in html and 'src="static/results.js"' in html and 'data-view="results"' in html
    assert html.index('id="tab-results"') < html.index('id="tab-demo"')       # Results first and selected
    assert re.search(r'id="tab-results"[^>]*aria-selected="true"[^>]*>Results<', html)
    assert re.search(r'id="tab-demo"[^>]*aria-selected="false"[^>]*>Demo<', html)
    view = html[html.index('id="view-results"'):]
    view = view[:view.index("</main>")]
    assert "<img" not in view
    code, js, hd = call(base, "/static/results.js")
    assert code == 200 and hd["Content-Type"].startswith("text/javascript")
    js = js.decode()
    assert "/api/results" in js and "/photo/" not in js and "innerHTML" not in js
    # no result number is typed into the page: every ledger value (4+ characters, or a 3-digit count) is absent
    led = json.loads(NUMBERS.read_text())["entries"]
    texts = {format(e["value"], e["fmt"]).lstrip("+-") for e in led.values()}
    texts = {t for t in texts if len(t) >= 4 or (t.isdigit() and len(t) >= 3)}
    assert {"0.204", "0.465", "0.648", "3e-05"} <= texts
    for name in ("index.html", "app.js", "results.js"):
        src = (STATIC / name).read_text()
        hits = [t for t in texts if re.search(r"(?<![\w.])" + re.escape(t) + r"(?![\w.]*\d)", src)]
        assert not hits, (name, hits)


def test_colab_pack_holds_code_only(tmp_path):
    import colab_pack as CP
    assert CP.OUT == DEMO / ".cache/colab_pack"             # the default output stays inside this repository
    z, nb = CP.pack(tmp_path)
    import zipfile
    names = zipfile.ZipFile(z).namelist()
    assert {"tools/demo/worker.py", "tools/demo/bench.py", "tools/infer/run_matrix.py", "tools/bench/metrics.py"} <= \
        set(names)
    assert zipfile.ZipFile(z).read("tools/demo/worker.py") == (DEMO / "worker.py").read_bytes()
    assert not [n for n in names if n.rsplit(".", 1)[-1].lower() in ("jpg", "jpeg", "png", "webp", "zip", "jsonl")]
    assert not [n for n in names if n.startswith(("data/", "runs/")) or ".cache" in n or "__pycache__" in n]
    # the bundle's layout is a checkout of its own: bench.py finds it there (Colab has no SHOWME_BENCH)
    bundle = tmp_path / "bundle"
    zipfile.ZipFile(z).extractall(bundle)
    assert B.find(env="", repo=tmp_path / "nowhere", here=bundle / "tools/demo") == bundle.resolve()
    cells = json.loads(nb.read_text())["cells"]
    src = "".join("".join(c["source"]) for c in cells)
    assert "--engine', 'cuda'" in src and "colab_setup.py" in src and "TOKEN" in src


# ---------------------------------------------------------------------------------------------- wording

BANNED = re.compile(r"AI[- ]review|AI[- ]assist|machine[- ]entered|codex|gemini|headline|human[- ](?:gold|label)", re.I)


def test_demo_wording_has_no_banned_terms():
    """None of the BANNED terms on the page, in the results JSON, the READMEs or the demo code (all models shown
    equally; gold is called gold labels)."""
    files = sorted(DEMO.glob("*.py")) + [f for f in (DEMO / "README.md", REPO / "README.md") if f.exists()]
    files += [STATIC / n for n in ("index.html", "app.js", "results.js", "style.css") if (STATIC / n).exists()]
    for f in files:
        hits = BANNED.findall(f.read_text())
        assert not hits, (f.name, hits)
    assert not BANNED.search(json.dumps(RES.build(_display()), ensure_ascii=False))


# ---------------------------------------------------------------------------------------------- curated examples

def _gold_product(pid, states, target, rid, boxes=1):
    """A synthetic product whose S2 gold labels every photo; SUFFICIENT photos get `boxes` gold boxes."""
    photos = [dict(sha256=f"{pid}-{i}", wh=[750, 1101]) for i in range(len(states))]
    gold = dict(request_id=rid, request=f"Show me the {target}.", scope="whole", product_text="the top", target=target,
                box_unit="part", photos={f"{pid}-{i}": dict(state=st, boxes=[[1, 1, 9, 9]] * (boxes if st == "SUFFICIENT"
                                                                                              else 0), wh=[750, 1101])
                                         for i, st in enumerate(states)})
    return dict(id=pid, noun="the top", photos=photos, gold=[gold])


def test_curation_rule_quotas_unique_products_and_parts():
    S_, V, A_ = "SUFFICIENT", "VISIBLE_INSUFFICIENT", "ABSENT"
    prods = [_gold_product("p1", [S_, V, A_], "sleeve", "r01"),
             _gold_product("p2", [S_, S_, V], "hem", "r02"),               # two right photos: not unambiguous
             _gold_product("p3", [S_, V, V], "collar", "r03", boxes=2),    # two boxes: not unambiguous
             _gold_product("p4", [V, V, A_], "sleeve", "r04"),             # target already used by r01
             _gold_product("p5", [V, A_, A_], "pocket", "r05"),
             _gold_product("p6", [S_, A_, A_, A_], "waistband", "r06"),    # N_edit: three ABSENT photos remain
             _gold_product("p7", [V, V, V], "cuff", "r07"),
             _gold_product("p8", [S_, V, V], "graphic", "r08"),
             _gold_product("p9", [V, V], "hood", "r09")]
    ex = CAT.curate({p["id"]: p for p in prods})
    assert [e["request_id"] for e in ex] == ["r01", "r08", "r05", "r07", "r06"]
    assert [e["expected"] for e in ex] == ["ANSWERABLE", "ANSWERABLE", "INSUFFICIENT_DETAIL", "INSUFFICIENT_DETAIL",
                                           "NOT_VISIBLE"]
    assert [e["n"] for e in ex] == [1, 2, 3, 4, 5]
    assert ex[-1]["edit"] == "N_edit" and ex[-1]["hidden"] == ["p6-0"]
    assert len({e["product_id"] for e in ex}) == len(ex) == len({e["target"] for e in ex})
    natural = _gold_product("p10", [A_, A_, A_], "belt", "r99")    # a natural NOT_VISIBLE beats the N_edit
    ex2 = CAT.curate({p["id"]: p for p in prods + [natural]})
    assert ex2[-1]["request_id"] == "r99" and ex2[-1]["hidden"] == [] and ex2[-1]["edit"] is None


@pytest.mark.private_data   # needs the local census, photos and the S2 dev label export
def test_curated_examples_are_the_recorded_unique_dev_products_covering_every_answer(tmp_path, monkeypatch, gold):
    import server as SV
    cat = CAT.Catalog(gold_dir=gold)
    ex = cat.examples
    assert tuple(e["request_id"] for e in ex) == CAT.CURATED and 4 <= len(ex) <= 5
    assert len({e["product_id"] for e in ex}) == len(ex)                                  # unique products
    assert {e["expected"] for e in ex} == {"ANSWERABLE", "INSUFFICIENT_DETAIL", "NOT_VISIBLE"}
    splits = json.loads(CAT.SPLIT.read_text())["splits"]
    s3 = CAT.s3_families()
    for e in ex:
        p = cat.products[e["product_id"]]
        assert splits[p["family"]] == "dev" and p["family"] not in s3                      # dev only, never Step 3
        shas = [x["sha256"] for x in p["photos"]]
        assert not set(shas) & cat.test_hashes
        g = cat.gold_for(e["product_id"], e["request"], e["scope"])
        shown = [s_ for s_ in shas if s_ not in e["hidden"]]
        assert g and g["request_id"] == e["request_id"]
        assert SCO.set_label(SCO.reference_gold(shown, g["photos"], g["box_unit"]), shown) == e["expected"]
    # the server lists exactly these (and nothing of the long dev list)
    monkeypatch.setattr(CAT, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(G.PhotoIndex, "build", lambda self: (self._set([], [], []), None)[1])
    import argparse
    from http.server import ThreadingHTTPServer
    args = argparse.Namespace(port=_free_port(), key_file=str(tmp_path / "missing_key"), demo_cap=5.0,
                              ledger=str(tmp_path / "ledger.jsonl"), colab_url=None, colab_token=None,
                              no_local_worker=True, worker_python="/nonexistent", no_gold=True, fake=True)
    demo = SV.Demo(args)
    demo.cat = cat
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), SV.make_handler(demo, args.port))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{args.port}"
        listed = call(base, "/api/examples")[1]["examples"]
        assert [x["request_id"] for x in listed] == list(CAT.CURATED) and [x["n"] for x in listed] == [1, 2, 3, 4, 5]
        assert call(base, "/api/products")[0] == 404
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------------------------- visitor wording

def test_page_and_results_show_no_internal_wording():
    """What visitors read: no internal decision numbers, "owner", "PLAN Rule", ledger ids or ledger hashes, and the
    plain refusal and example-label sentences."""
    bad = re.compile(r"\bowner\b|PLAN Rule|decision \d|Ledger entry|Provisional dev|sha256 |\bcodename", re.I)
    for name in ("index.html", "app.js", "results.js"):
        if (STATIC / name).exists():
            assert not bad.findall((STATIC / name).read_text()), name
    res = RES.build(_display())
    assert not bad.search(json.dumps({k: v for k, v in res.items() if k != "ledger"}, ensure_ascii=False))
    assert CAT.GOLD_STAMP.startswith("Examples come from a separate set of products, not the test set")
    assert G.REFUSE == {"test": "This photo is from our test set and can't be used here.",
                        "unexposed_dev": "This catalogue photo can't be used here; try one of the examples or your "
                                         "own photo."}
    if (STATIC / "app.js").exists():
        js = (STATIC / "app.js").read_text()
        for phrase in ("Correctly said no", "Said no, but a photo shows it", "Boxed it, but no photo shows it clearly",
                       "Said no, wrong reason", "Labelled by Claude Opus 5.5, which is also a contestant here.",
                       "From our labels for the example set (not the test set)",
                       "Not graded: right answers exist only for the example wording.",
                       "Only the first ${lim.photos} photos were used."):
            assert phrase in js, phrase
        html = (STATIC / "index.html").read_text()
        assert "Claude Opus 5.5 labels uploaded photos (blind) and comments" in html
        assert "Leaderboard" not in html and 'id="board"' not in html
        assert re.search(r'<textarea id="request" rows="2" maxlength="400"', html)
        assert "The live demo is offline right now; the results are final." in html


def test_saved_runs_from_older_versions_show_no_tracebacks():
    import server as SV
    old = dict(id="x", trace="Traceback ... /Users/someone/file.py", error="KeyError: 'photos'",
               critic=dict(status="failed", error="APIStatusError: 529 overloaded"),
               contestants=dict(a=dict(status="error", error="RuntimeError: worker HTTP 500: /private/path"),
                                b=dict(status="done", raw="{}")))
    v = SV.visitor_view(old)
    assert "trace" not in v and v["error"] == SV.RUN_FAILED and v["critic"]["error"] == SV.GRADER_FAILED
    assert v["contestants"]["a"]["error"] == SV.COULD_NOT_RUN and "error" not in v["contestants"]["b"]


@pytest.fixture
def fail_server(demo_server, monkeypatch):
    def boom(self, item, prompt, mode):
        raise RuntimeError("worker exploded at /Users/someone/secret/path.py")
    monkeypatch.setattr(RM.FakeAdapter, "generate", boom)
    return demo_server


def test_a_failing_model_is_logged_not_shown(fail_server, caplog):
    import server as SV
    demo, base = fail_server
    prod = next(iter(demo.cat.products.values()))
    body = dict(product_id=prod["id"], photos=[p["sha256"] for p in prod["photos"]], noun=prod["noun"],
                request="Show me the collar.", scope="whole", models=["fake_json"], critic=False)
    code, r, _ = call(base, "/api/run", body)
    run = wait_done(base, r["id"])
    assert run["contestants"]["fake_json"]["error"] == SV.COULD_NOT_RUN and "trace" not in run
    saved = (demo.runs_dir / f"{r['id']}.json").read_text()
    assert "exploded" not in saved and "/Users/" not in saved and "Traceback" not in saved
    assert "exploded" in caplog.text


def test_server_refuses_a_third_concurrent_run_with_429(demo_server):
    import server as SV
    demo, base = demo_server
    prod = next(iter(demo.cat.products.values()))
    body = dict(product_id=prod["id"], photos=[p["sha256"] for p in prod["photos"]], noun=prod["noun"],
                request="Show me the collar.", scope="whole", models=["fake_json"], critic=False)
    demo.max_runs = SV.PUBLIC_MAX_RUNS
    demo.active.update({"r1": 0.0, "r2": 0.0})            # two runs still going
    code, err, hd = call(base, "/api/run", body)
    assert code == 429 and err["error"] == "Busy, try again in a minute." and hd["Retry-After"] == "60"
    demo.active.clear()
    code, r, _ = call(base, "/api/run", body)
    assert code == 200 and wait_done(base, r["id"])["status"] == "done" and not demo.active


# ---------------------------------------------------------------------------------------------- public mode

def test_gate_hosts_and_origins():
    import server as SV
    local = SV.Gate(8811)
    assert local.host_ok("127.0.0.1:8811") and local.host_ok("localhost:8811")
    assert not local.host_ok("abc.trycloudflare.com") and not local.host_ok("127.0.0.1:8801") and not local.host_ok("")
    assert local.live()                                     # localhost mode is always live, flag or not
    pub = SV.Gate(8811, public=True, allow_origins=["https://me.github.io/"])
    assert pub.host_ok("127.0.0.1:8811") and pub.host_ok("quiet-river-abc.trycloudflare.com")
    assert pub.host_ok("Quiet-River-ABC.trycloudflare.com:443")
    for bad in ("evil.example", "trycloudflare.com.evil.example", "abc.trycloudflare.com:x", "a b.trycloudflare.com",
                "abc.trycloudflare.com.", "abc.trycloudflare.co"):
        assert not pub.host_ok(bad), bad
    assert pub.origins == {"https://me.github.io"}
    assert pub.origin_ok(None, "x") and pub.origin_ok("https://me.github.io", "abc.trycloudflare.com")
    assert pub.origin_ok("https://abc.trycloudflare.com", "abc.trycloudflare.com")      # the tunnel page itself
    assert not pub.origin_ok("https://evil.example", "abc.trycloudflare.com") and not pub.origin_ok("null", "x")
    own = SV.Gate(8811, public=True, allow_hosts=["demo.example.org"])
    assert own.host_ok("demo.example.org") and not own.host_ok("abc.trycloudflare.com")


class StubDemo:
    """Just enough of server.Demo for the HTTP gate: every live endpoint answers, nothing real runs."""
    public = True

    def __init__(self):
        self.cat = types.SimpleNamespace(listing=lambda: [dict(n=1)], gold_stamp="stamp", products={"p": dict(gold=[])})
        self.calls = []

    def status(self):
        return dict(live=True, public=True, models=[])

    def photo(self, sha):
        return None

    def runs(self, mine=()):
        return []

    def run(self, rid):
        return None

    def scoreboard(self):
        return {}

    def upload(self, items):
        self.calls.append("upload")
        return dict(photos=[], refused=[], note=None)

    def estimate(self, req):
        self.calls.append("estimate")
        return dict(worst_usd=0)

    def start(self, req):
        self.calls.append("start")
        return dict(id="r")

    def connect_colab(self, url, token):
        self.calls.append("colab")
        return dict(connected=False)


@pytest.fixture
def public_server(tmp_path):
    import server as SV
    from http.server import ThreadingHTTPServer
    port = _free_port()
    gate = SV.Gate(port, public=True, allow_origins=["https://me.github.io"], cache=tmp_path)
    demo = StubDemo()
    srv = ThreadingHTTPServer(("127.0.0.1", port), SV.make_handler(demo, port, gate))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield demo, f"http://127.0.0.1:{port}", tmp_path
    srv.shutdown()


def raw(base, path, method="GET", headers=None, body=None):
    req = urllib.request.Request(base + path, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


TUNNEL = {"Host": "quiet-river-abc.trycloudflare.com"}
PAGE = "https://me.github.io"
LIVE_GETS = ("/api/examples", "/api/product?id=p", "/api/runs", "/api/run?id=x", "/api/scoreboard", "/photo/abc")
LIVE_POSTS = ("/api/upload", "/api/estimate", "/api/run")


def test_public_mode_hosts_and_cors(public_server):
    demo, base, _ = public_server
    code, body, hd = raw(base, "/api/results", headers={**TUNNEL, "Origin": PAGE})
    assert code == 200 and hd["Access-Control-Allow-Origin"] == PAGE and hd["Vary"] == "Origin"
    assert json.loads(body) == json.loads(json.dumps(RES.build(_display())))
    code, _, hd = raw(base, "/api/results", headers={**TUNNEL, "Origin": "https://evil.example"})
    assert code == 200 and hd["Access-Control-Allow-Origin"] is None          # readable only by the allowed origin
    assert raw(base, "/api/results", headers={"Host": "evil.example"})[0] == 403
    # preflight for the page's POSTs
    code, _, hd = raw(base, "/api/run", "OPTIONS", headers={**TUNNEL, "Origin": PAGE,
                                                           "Access-Control-Request-Method": "POST",
                                                           "Access-Control-Request-Headers": "content-type,x-showme-demo"})
    assert code == 204 and hd["Access-Control-Allow-Origin"] == PAGE
    assert hd["Access-Control-Allow-Methods"] == "GET, POST"
    assert hd["Access-Control-Allow-Headers"] == "Content-Type, X-ShowMe-Demo"
    assert raw(base, "/api/run", "OPTIONS", headers={**TUNNEL, "Origin": "https://evil.example"})[0] == 403
    # POSTs still need the page's header, and an Origin (when sent) must be allowed
    post = {**TUNNEL, "Content-Type": "application/json", "X-ShowMe-Demo": "1"}
    assert raw(base, "/api/estimate", "POST", {**TUNNEL, "Content-Type": "application/json"}, b"{}")[0] == 403
    assert raw(base, "/api/estimate", "POST", {**post, "Origin": "https://evil.example"}, b"{}")[0] == 403
    # the page, its scripts and the static config work on the tunnel host
    for path in ("/", "/static/app.js", "/static/results.js", "/static/style.css", "/config.js"):
        assert raw(base, path, headers=TUNNEL)[0] == 200, path


def test_public_live_switch_off_then_on(public_server):
    import server as SV
    demo, base, cache = public_server
    hd = {**TUNNEL, "Origin": PAGE}
    post = {**hd, "Content-Type": "application/json", "X-ShowMe-Demo": "1"}
    # off (the default): every live endpoint answers 503 with one calm sentence; results, status and files still work
    for path in LIVE_GETS:
        code, body, h = raw(base, path, headers=hd)
        assert code == 503 and json.loads(body) == {"error": "The live demo is offline right now."}, path
        assert h["Access-Control-Allow-Origin"] == PAGE           # the page can read why
    for path in LIVE_POSTS:
        code, body, _ = raw(base, path, "POST", post, b"{}")
        assert code == 503 and json.loads(body)["error"] == "The live demo is offline right now.", path
    assert demo.calls == []
    code, body, _ = raw(base, "/api/status", headers=hd)
    assert code == 200 and json.loads(body)["live"] is False
    assert raw(base, "/api/results", headers=hd)[0] == 200 and raw(base, "/", headers=hd)[0] == 200
    # on: the flag file in the cache directory, checked on every request
    assert SV.main(["live", "on", "--cache", str(cache)]) == 0 and (cache / SV.LIVE_FLAG).exists()
    for path in ("/api/examples", "/api/runs", "/api/scoreboard"):
        assert raw(base, path, headers=hd)[0] == 200, path
    assert json.loads(raw(base, "/api/status", headers=hd)[1])["live"] is True
    for path in LIVE_POSTS:
        assert raw(base, path, "POST", post, b"{}")[0] == 200, path
    assert demo.calls == ["upload", "estimate", "start"]
    # Colab only through the command line in public mode, live or not
    code, body, _ = raw(base, "/api/colab", "POST", post, b'{"url": "https://x", "token": "t"}')
    assert code == 403 and "colab" not in demo.calls
    # off again
    assert SV.main(["live", "off", "--cache", str(cache)]) == 0 and not (cache / SV.LIVE_FLAG).exists()
    assert raw(base, "/api/examples", headers=hd)[0] == 503


def test_public_request_size_caps(public_server):
    import server as SV
    demo, base, cache = public_server
    (cache / SV.LIVE_FLAG).write_text("on")
    post = {**TUNNEL, "Content-Type": "application/json", "X-ShowMe-Demo": "1"}
    big = b'{"x": "' + b"a" * (SV.PUBLIC_BODY + 10) + b'"}'
    assert raw(base, "/api/estimate", "POST", post, big)[0] == 413
    assert raw(base, "/api/upload", "POST", post, big)[0] == 200            # an upload may carry one 10 MB photo
    huge = b'{"x": "' + b"a" * (SV.PUBLIC_UPLOAD_BODY + 10) + b'"}'
    assert raw(base, "/api/upload", "POST", post, huge)[0] == 413


def _bare_demo(tmp_path, public=True):
    """A server.Demo with only what upload() needs (no catalog, no photos, no model)."""
    import server as SV
    d = object.__new__(SV.Demo)
    d.public = public
    d.max_photo_bytes = SV.PUBLIC_PHOTO_BYTES if public else G.MAX_BYTES
    d.uploads_dir = tmp_path / "uploads_public"
    d.upload_lock = threading.Lock()
    d.uploads = {}
    d.cat = types.SimpleNamespace(test_hashes=set(), photos={}, unexposed_dev_hashes=set())
    d.index = _index([], tmp_path)
    return d


def _b64(data):
    return base64.b64encode(data).decode()


def test_public_upload_limits(tmp_path, monkeypatch):
    import os
    import server as SV
    d = _bare_demo(tmp_path)
    nine = [dict(name=f"p{i}.jpg", data_b64=_b64(jpeg(pattern=40 + i))) for i in range(9)]
    out = d.upload(nine)
    assert len(out["photos"]) + len(out["refused"]) == 8 and out["note"] == "Only the first 8 photos were used."
    assert d.upload(nine[:2])["note"] is None
    over = d.upload([dict(name="big.jpg", data_b64=_b64(b"\xff" * (SV.PUBLIC_PHOTO_BYTES + 1)))])
    assert over["refused"] == [dict(name="big.jpg", reason="This photo is larger than 10 MB.")]
    assert d.upload([dict(name="x", data_b64="!!not base64")])["refused"][0]["reason"].startswith("Could not read")
    # the stored total is capped: a new photo past the cap is deleted and refused; a repeat of a stored one is kept
    stored = len(list(d.uploads_dir.glob("*.jpg")))
    monkeypatch.setattr(SV, "PUBLIC_UPLOAD_CAP", d._uploads_bytes())
    full = d.upload([dict(name="new.jpg", data_b64=_b64(jpeg(pattern=99)))])
    assert full["refused"][0]["reason"] == "Upload space is full right now; try one of the examples."
    assert len(list(d.uploads_dir.glob("*.jpg"))) == stored
    assert d.upload(nine[:1])["photos"]
    # deleted after 24 h (photo and record), and forgotten
    old = time.time() - SV.PUBLIC_UPLOAD_TTL_S - 60
    first = d.uploads_dir / f"{out['photos'][0]['sha256']}.jpg"
    for f in (first, first.with_suffix(".json")):
        os.utime(f, (old, old))
    d.prune_uploads()
    assert not first.exists() and not first.with_suffix(".json").exists()
    assert out["photos"][0]["sha256"] not in d.uploads and len(d.uploads) == stored - 1
    # localhost mode keeps the larger per-photo limit and no total cap
    local = _bare_demo(tmp_path / "local", public=False)
    assert local.upload([dict(name="big.jpg", data_b64=_b64(b"\xff" * (SV.PUBLIC_PHOTO_BYTES + 1)))])["refused"][0][
        "reason"].startswith("This is not a readable photo")


@pytest.mark.skipif(not HAVE_STATIC, reason="demo page files absent")
def test_export_static_writes_a_self_contained_site(tmp_path, results_server):
    import server as SV
    out = tmp_path / "site"
    files = SV.export_static(out, "https://quiet-river-abc.trycloudflare.com/")
    assert files == [".nojekyll", "config.js", "index.html", "results.json", "static/app.js", "static/results.js",
                     "static/style.css"]
    assert sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file()) == files
    # results.json is exactly the /api/results payload
    served = urllib.request.urlopen(results_server + "/api/results").read()
    assert (out / "results.json").read_bytes() == served == json.dumps(SV.results_payload()).encode()
    assert (out / "config.js").read_text() == ('window.SHOWME_API = "https://quiet-river-abc.trycloudflare.com";\n'
                                               "window.SHOWME_STATIC = true;\n")
    html = (out / "index.html").read_text()
    csp = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', html).group(1)
    pol = dict(x.strip().split(" ", 1) for x in csp.split(";"))
    for d in ("connect-src", "img-src"):
        assert "'self'" in pol[d] and "https://*.trycloudflare.com" in pol[d]
    assert pol["script-src"] == "'self'" and "unsafe" not in csp
    assert 'src="config.js"' in html and 'src="static/app.js"' in html and 'href="static/style.css"' in html
    # no photos, keys, local paths or cache files
    for f in out.rglob("*"):
        if f.is_file():
            assert f.suffix not in (".jpg", ".jpeg", ".png", ".webp", ".gif"), f
            text = f.read_bytes().decode()
            assert str(root) not in text and str(REPO) not in text, f
            assert "/Users/" not in text and "/private/" not in text and "/home/" not in text, f
            assert ".cache" not in text and "sk-ant" not in text and "key_file" not in text, f
            assert not re.search(r"/photo/[0-9a-f]{64}", text), f
    # no live server: config says so; a local check server is allowed by the CSP; bad URLs are refused
    SV.export_static(out, "")
    assert 'window.SHOWME_API = ""' in (out / "config.js").read_text()
    SV.export_static(out, "http://127.0.0.1:8811")
    assert "http://127.0.0.1:8811" in (out / "index.html").read_text()
    for bad in ("http://evil.example", "https://x.trycloudflare.com/path", "ftp://x", "https://u:p@x.example"):
        with pytest.raises(ValueError):
            SV.export_static(out, bad)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="other files"):
        SV.export_static(tmp_path / "other", "")
    assert SV.main(["export-static", str(tmp_path / "cli")]) == 0 and (tmp_path / "cli" / "results.json").exists()


# ---------------------------------------------------------------------------------------------- the benchmark checkout

def _fake_checkout(path):
    for m in B.MARKERS:
        (path / m).parent.mkdir(parents=True, exist_ok=True)
        (path / m).write_text("")
    return path


def test_bench_is_found_by_env_then_sibling_else_one_clear_error(tmp_path):
    repo = tmp_path / "showmebench-demo"
    (repo / "demo").mkdir(parents=True)
    here = repo / "demo"
    with pytest.raises(B.BenchNotFound) as e:                      # nothing anywhere
        B.find(env="", repo=repo, here=here)
    assert "set SHOWME_BENCH to a ShowMe-Bench checkout" in str(e.value.code)
    with pytest.raises(B.BenchNotFound, match="is not a ShowMe-Bench checkout"):
        B.find(env=str(tmp_path / "empty"), repo=repo, here=here)
    sibling = _fake_checkout(tmp_path / "showmebench")
    assert B.find(env="", repo=repo, here=here) == sibling.resolve()        # ../showmebench
    other = _fake_checkout(tmp_path / "elsewhere")
    assert B.find(env=str(other), repo=repo, here=here) == other.resolve()  # SHOWME_BENCH wins
    assert issubclass(B.BenchNotFound, SystemExit)                         # a clean stop, not a traceback


def test_the_demo_writes_nothing_into_the_benchmark_checkout(tmp_path, monkeypatch):
    import server as SV
    import colab_pack as CP
    bench = B.BENCH.resolve()
    assert B.CACHE == DEMO / ".cache" and CAT.CACHE == B.CACHE and not B.CACHE.resolve().is_relative_to(bench)
    assert sys.pycache_prefix and Path(sys.pycache_prefix).resolve().is_relative_to(B.CACHE.resolve())
    assert not CP.OUT.resolve().is_relative_to(bench) and not SV.STATIC.resolve().is_relative_to(bench)
    # the demo's spend ledger lives in its cache; the benchmark's ledger is only read
    cfg = AR.load_config()
    project = tmp_path / "project_spend.jsonl"
    project.write_text(json.dumps(dict(kind="reserve", local_id="demo-old", worst_usd=4.0, source="demo")) + "\n" +
                       json.dumps(dict(kind="settle", local_id="demo-old", actual_usd=4.9, source="demo")) + "\n")
    before = project.read_bytes()
    spend = CL.Spend(cfg, 5.0, tmp_path / "demo_spend.jsonl", project_ledger=project)
    assert spend.demo_spent() == (pytest.approx(4.9), 0)                   # earlier demo rows still count
    with pytest.raises(CL.SpendRefused, match="demo cap"):
        spend.check(0.2)
    msgs = FakeMessages(['{"status":"NOT_VISIBLE","image_id":null,"bbox_2d":null}'])
    CL.run_contestant(_client(msgs), CL.Spend(cfg, 50.0, tmp_path / "demo_spend.jsonl", project_ledger=project), cfg,
                      "claude_sonnet55", "p", _gallery(tmp_path, 1))
    assert project.read_bytes() == before and len(CL.Spend(cfg, 5, tmp_path / "demo_spend.jsonl").ledger.rows()) == 2
    big = tmp_path / "big.jsonl"                                           # the project budget counts both ledgers
    big.write_text(json.dumps(dict(kind="settle", local_id="x", actual_usd=cfg["budget_usd"] - 0.05)) + "\n")
    with pytest.raises(CL.SpendRefused, match="project budget"):
        CL.Spend(cfg, 50.0, tmp_path / "demo_spend.jsonl", project_ledger=big).check(0.1)
    # the server's default ledger is in its cache, and it reads the benchmark's
    if HAVE_DATA:
        monkeypatch.setattr(CAT, "CACHE", tmp_path / "cache")
        monkeypatch.setattr(G.PhotoIndex, "build", lambda self: (self._set([], [], []), None)[1])
        import argparse
        demo = SV.Demo(argparse.Namespace(
            port=_free_port(), key_file=None, demo_cap=5.0, ledger=None, colab_url=None, colab_token=None,
            no_local_worker=True, worker_python="/nonexistent", no_gold=True, fake=True))
        assert demo.spend.ledger.path == tmp_path / "cache/spend.jsonl"
        assert demo.spend.project.path == AR.LEDGER and AR.LEDGER.resolve().is_relative_to(bench)


@pytest.mark.skipif(not HAVE_STATIC, reason="demo page files absent")
def test_export_static_saved_runs_are_example_runs_only(tmp_path, results_server):
    """--saved writes the finished example runs and their example photos; never an upload, an unfinished run, a run on
    another product or a test photo; a later export without --saved leaves saved/ as it is."""
    import server as SV
    img = tmp_path / "img"
    img.mkdir()
    shas = []
    for i in range(3):
        f = img / f"p{i}.jpg"
        f.write_bytes(b"\xff\xd8photo%d" % i)
        shas.append(hashlib.sha256(f.read_bytes()).hexdigest())
    up = hashlib.sha256(b"upload").hexdigest()
    photos = {s: dict(file=str(img / f"p{i}.jpg"), rel=f"x/p{i}.jpg", wh=(750, 1101), source="dev")
              for i, s in enumerate(shas)}
    prod = dict(id="WOMEN/Shorts/id_1/01", category="WOMEN/Shorts", noun="the shorts", family="f1",
                photos=[dict(sha256=s, view="front", wh=[750, 1101]) for s in shas], suggestions=[], gold=[])
    cat = types.SimpleNamespace(photos=photos, test_hashes=set(), products={prod["id"]: prod},
                                listing=lambda: [dict(n=1, product_id=prod["id"], request="Show me the pocket.",
                                                      scope="whole", hidden=[shas[2]], cover=shas[0])])
    runs = tmp_path / "runs"
    runs.mkdir()

    def save(rid, **kw):
        r = dict(id=rid, created="2026-12-10T18:51:01", status="done", best=["m"], best_is_correct=True,
                 input=dict(source="dev", product_id=prod["id"], noun="the shorts", request="Show me the pocket.",
                            scope="whole", photos=[dict(sha256=s, wh=[750, 1101]) for s in shas[:2]],
                            hidden=[shas[2]]),
                 contestants=dict(m=dict(display="Model M", host="colab", status="done", error="Traceback x")),
                 reference=dict(kind="gold"), cost_usd=0)
        for k, v in kw.items():
            if k in ("source", "product_id", "photos"):
                r["input"][k] = v
            else:
                r[k] = v
        (runs / f"{rid}.json").write_text(json.dumps(r))

    save("20261210-185101-aaaaaa")
    save("20261210-185102-bbbbbb", status="running")
    save("20261210-185103-cccccc", source="upload")
    save("20261210-185104-dddddd", product_id="MEN/Other/id_2/01")
    save("20261210-185105-eeeeee", photos=[dict(sha256=up, wh=[10, 10])])
    out = tmp_path / "site"
    files = SV.export_static(out, "", (cat, runs))
    saved = sorted(f for f in files if f.startswith("saved/"))
    assert saved == ["saved/index.json"] + [f"saved/photos/{s}.jpg" for s in sorted(shas)] + \
        ["saved/run/20261210-185101-aaaaaa.json"]
    idx = json.loads((out / "saved/index.json").read_text())
    assert [r["id"] for r in idx["runs"]] == ["20261210-185101-aaaaaa"] and idx["runs"][0]["models"] == ["Model M"]
    assert idx["products"][prod["id"]] == dict(id=prod["id"], category="WOMEN/Shorts", noun="the shorts",
                                                photos=[dict(sha256=s, wh=[750, 1101]) for s in shas])
    assert (out / f"saved/photos/{shas[1]}.jpg").read_bytes() == b"\xff\xd8photo1"
    run = json.loads((out / "saved/run/20261210-185101-aaaaaa.json").read_text())
    assert run["contestants"]["m"]["error"] == SV.COULD_NOT_RUN          # the visitor view, as GET /api/run sends it
    for f in out.rglob("*"):
        if f.is_file() and f.suffix == ".json":
            text = f.read_text()
            assert str(tmp_path) not in text and "/Users/" not in text and "/private/" not in text, f
    # a test photo on the product leaves the run out
    cat.test_hashes = {shas[2]}
    assert not [f for f in SV.export_static(tmp_path / "site2", "", (cat, runs)) if f.startswith("saved/run/")]
    cat.test_hashes = set()
    # without --saved, saved/ stays; a stray file in saved/ stops a --saved export
    SV.export_static(out, "")
    assert (out / "saved/index.json").exists()
    (out / "saved" / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="other files"):
        SV.export_static(out, "", (cat, runs))
