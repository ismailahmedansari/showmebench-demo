"""Claude in the demo: the two Claude contestants and the critic. Live Messages API (not batch: full list price).

Contestants (Claude Sonnet 5.5, Claude Opus 5.5): exactly the benchmark's request (api_runner.build_request: the
"Image k:" blocks, effort / thinking from config/api_models.json, the benchmark's output schema), the benchmark prompt
and the strict parser. No server-side fallback (an answer from another model would be mislabelled).

Critic (Claude Opus 5.5), two calls per run:
  1. reference: labels every photo under GUIDE v0.3-pilot d2 (condensed below) BLIND to the models' answers:
     state per photo + its own evidence boxes. Skipped when the request has dev gold (gold is the reference).
  2. critique: sees the reference, the anonymous answers (A, B, ...) and the benchmark scorer's verdicts, with every
     chosen photo drawn (reference boxes green, each answer's box in its own colour); writes one plain comment per
     answer and an overall comment. It never re-grades: verdicts and "best" come from tools/bench/metrics.
The critic is a demo aid, not gold: its labels never enter data/ or any annotation flow.

Spend: every call is reserved at its worst case in the demo's own spend ledger (demo/.cache/spend.jsonl by default,
rows tagged source "demo") and settled at the actual usage. The benchmark's ledger (runs/api/spend.jsonl in the
checkout) is only read: the demo cap counts the demo rows of both ledgers, and the project budget counts everything in
both, so both caps hold although the demo never writes into the benchmark checkout.
"""
import base64
import io
import json
import math
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402,F401  (puts the benchmark's tools/infer and tools/bench on the path)
import api_runner as AR  # noqa: E402
import parse as P  # noqa: E402

CRITIC_MODEL = "claude_opus55"          # config/api_models.json key (claude-opus-5-5)
REF_MAX_TOKENS, CRIT_MAX_TOKENS = 8000, 3000
STATES = ("SUFFICIENT", "VISIBLE_INSUFFICIENT", "ABSENT")
REASONS = ("TOO_SMALL", "BLUR", "COMPRESSION", "OCCLUSION", "TRUNCATION", "LIGHTING", "VIEW_ANGLE", "OTHER")
COLOURS = ["#e6194b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#9a6324", "#000075"]
REF_COLOUR = "#2ca02c"

REFERENCE_RULES = """You are the reference labeller for ShowMe-Bench, a benchmark that asks whether vision-language
models can show the photo and the box that answer a shopping request, or can tell when the requested detail cannot be
shown. You get numbered photos of one product and one request. Label EVERY photo by the ShowMe-Bench guide (rules
below). You are not shown any model's answer: give your own independent labels.

Rules (GUIDE v0.3-pilot d2, condensed):
- Anchor = the named unit the request is about (a cuff, a pocket, the top edge of a pocket, the back logo).
  Evidence demand = the feature that must be seen on it (stitches, ribs, holes, text).
  Checklist = every condition the request states ("whole outline", "close enough to see the separate stitches, at
  least three"). If the request states no condition, the checklist is: the anchor is visible as the scope requires.
- Judge each photo only by what is visible in that photo. Other photos may show that the part exists, never a photo's
  state.
- ABSENT: the anchor is not visibly identifiable on the product in this photo (fully hidden or wholly out of frame).
  It says nothing about whether the garment has the part.
- VISIBLE_INSUFFICIENT: the anchor is identifiable in this photo but at least one checklist item fails. Name the
  failed item and the reasons (TOO_SMALL, BLUR, COMPRESSION, OCCLUSION, TRUNCATION, LIGHTING, VIEW_ANGLE, OTHER).
- SUFFICIENT: every checklist item holds in this photo alone. Box every sufficient physical instance.
- Features are judged over the whole visible anchor, never on one good corner.
- Rule 1 (scope "whole"): anything covering any part of the anchor (a hand, hair, a sleeve, another garment, a belt,
  a bag) makes it VISIBLE_INSUFFICIENT with OCCLUSION; completely hidden is ABSENT.
- Rule 2: the frame edge is never an end point. If a required part runs out of the photo: VISIBLE_INSUFFICIENT with
  TRUNCATION; wholly out of frame: ABSENT.
- Rule 4: stitches (or ribs) are separable only when a gap is visible between neighbouring stitches for three
  consecutive stitches, along the whole visible named line, at the photo's own resolution. No enhancement.
- Boxes: the smallest axis-aligned rectangle enclosing the visible requested unit (the part; the line between its
  end points; the motif; the text). No padding, never past the image, never guess hidden extent. One box per
  physical instance (left cuff, right cuff); never one box over two instances. Boxes only on SUFFICIENT photos.
- Box coordinates: integers x1, y1, x2, y2 on a 0-1000 scale relative to that photo (x to the right, y down).
- Be decisive: choose one of the three states for every photo, and give a one-sentence reason ("why")."""

CRITIQUE_RULES = """You are the critic for a live ShowMe-Bench demo. Several anonymous models (A, B, ...) answered the
same request on the same numbered photos. Each model had to choose ONE photo and give ONE box around the requested
part, or answer NOT_VISIBLE (no photo shows the part) or INSUFFICIENT_DETAIL (the part is visible, but no photo shows
it fully or closely enough). The reference labels are fixed; the benchmark's own scorer has already graded every
answer against them. Do not re-grade and do not rank. For each answer write one or two plain sentences that a class
audience understands: what the model did and why that is right or wrong under the benchmark's rules (photo choice,
box extent, or knowing when to say it cannot be shown). Then write an overall comment of two or three sentences on
what this example shows. The attached images are the photos that answers chose: reference boxes in green, each
answer's box in its own colour with its letter."""

REFERENCE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["anchor", "evidence_demand", "checklist", "photos", "summary"],
    "properties": {
        "anchor": {"type": "string"}, "evidence_demand": {"type": "string"},
        "checklist": {"type": "array", "items": {"type": "string"}},
        "photos": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["image", "state", "failed_item", "reasons", "boxes", "why"],
            "properties": {
                "image": {"type": "integer"},
                "state": {"type": "string", "enum": list(STATES)},
                "failed_item": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "reasons": {"type": "array", "items": {"type": "string", "enum": list(REASONS)}},
                "boxes": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
                "why": {"type": "string"}}}},
        "summary": {"type": "string"}}}

CRITIQUE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["comments", "overall"],
    "properties": {
        "comments": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["label", "comment"],
            "properties": {"label": {"type": "string"}, "comment": {"type": "string"}}}},
        "overall": {"type": "string"}}}


class SpendRefused(Exception):
    pass


# ---------------------------------------------------------------------------------------------- money

def live_usd(tin, tout, m):
    """List price (live Messages API; the batch discount does not apply)."""
    return (tin * m["price_in_per_mtok"] + tout * m["price_out_per_mtok"]) / 1e6


def image_tokens(sizes, m, cfg):
    return sum(AR.image_tokens(w, h, m, cfg["image_patch_px"]) for w, h in sizes)


class Spend:
    """Demo spend. Rows are written to ledger_path only; project_ledger (the benchmark's own, optional) is read, never
    written. cap_usd bounds the demo rows (source "demo") of both; the project budget (config budget_usd) bounds
    everything in both, as api_runner's Ledger.check does for batches."""

    def __init__(self, cfg, cap_usd, ledger_path, project_ledger=None):
        self.cfg, self.cap = cfg, float(cap_usd)
        self.ledger = AR.Ledger(ledger_path)
        same = project_ledger is not None and Path(project_ledger).resolve() == Path(ledger_path).resolve()
        self.project = AR.Ledger(project_ledger) if project_ledger is not None and not same else None

    def _rows(self):
        return self.ledger.rows() + (self.project.rows() if self.project else [])

    def demo_spent(self):
        rows = self._rows()
        demo = {r["local_id"] for r in rows if r.get("source") == "demo"}
        settled = {r["local_id"]: r["actual_usd"] for r in rows if r["kind"] == "settle" and r["local_id"] in demo}
        open_ = sum(r["worst_usd"] for r in rows if r["kind"] == "reserve" and r.get("source") == "demo"
                    and r["local_id"] not in settled)
        return sum(settled.values()), open_

    def status(self):
        s, o = self.demo_spent()
        return dict(demo_settled_usd=round(s, 4), demo_open_usd=round(o, 4), demo_cap_usd=self.cap,
                    budget_usd=self.cfg["budget_usd"])

    def check(self, worst):
        s, o = self.demo_spent()
        if s + o + worst > self.cap + 1e-9:
            raise SpendRefused(f"demo cap: spent ${s:.2f} + open ${o:.2f} + this run's worst case ${worst:.2f} > "
                               f"the demo cap ${self.cap:.2f}")
        settled, reserved = self.ledger.committed()
        if self.project:
            ps, pr = self.project.committed()
            settled, reserved = settled + ps, reserved + pr
        budget = self.cfg["budget_usd"]
        if settled + reserved + worst > budget + 1e-9:
            raise SpendRefused(f"project budget: settled ${settled:.2f} + open ${reserved:.2f} + this run's worst case "
                               f"${worst:.2f} > ${budget:.2f}")

    def reserve(self, model, stage, worst):
        lid = f"demo-{uuid.uuid4().hex}"
        self.ledger.append(dict(kind="reserve", local_id=lid, model=model, stage=stage, n=1, worst_usd=worst,
                                source="demo"))
        return lid

    def settle(self, lid, tin, tout, usd, note=None):
        self.ledger.append(dict(kind="settle", local_id=lid, input_tokens=tin, output_tokens=tout, actual_usd=usd,
                                source="demo", **({"note": note} if note else {})))


# ---------------------------------------------------------------------------------------------- calls

def _text(resp):
    return "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")


def _usage(resp):
    """(input, output) tokens, or None when the response carries no usage (then the worst case is kept)."""
    u = getattr(resp, "usage", None)
    if u is None or getattr(u, "input_tokens", None) is None:
        return None
    return int(u.input_tokens or 0), int(getattr(u, "output_tokens", 0) or 0)


def _metered(client_fn, spend, mkey, m, stage, worst, params):
    """One API call reserved at its worst case and settled at the actual usage (worst case kept if unknown)."""
    lid = spend.reserve(mkey, stage, worst)
    try:
        resp = client_fn().messages.create(**params)
    except Exception as e:
        status = getattr(e, "status_code", None)
        if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
            spend.settle(lid, 0, 0, 0.0, note=f"rejected {status}")      # rejected before any work: not billed
        else:
            spend.settle(lid, None, None, worst, note=f"usage unknown ({type(e).__name__}); worst case kept")
        raise
    use = _usage(resp)
    if use is None:
        spend.settle(lid, None, None, worst, note="no usage in the response; worst case kept")
        return resp, worst, None, None
    tin, tout = use
    usd = live_usd(tin, tout, m)
    spend.settle(lid, tin, tout, usd)
    return resp, usd, tin, tout


def contestant_worst(cfg, mkey, prompt, sizes):
    m = cfg["models"][mkey]
    tin = image_tokens(sizes, m, cfg) + AR.text_tokens(prompt) + 8 * len(sizes)
    return live_usd(tin, m["max_tokens"], m)


def run_contestant(client_fn, spend, cfg, mkey, prompt, files):
    """files = absolute paths of the gallery in display order. Returns (raw text, meta)."""
    m = cfg["models"][mkey]
    params = AR.build_request(dict(files=[str(f) for f in files]), prompt, m, "/", "one_step")
    sizes = [_size(f) for f in files]
    worst = contestant_worst(cfg, mkey, prompt, sizes)
    resp, usd, tin, tout = _metered(client_fn, spend, mkey, m, "demo_one_step", worst, params)
    return _text(resp), dict(stop_reason=getattr(resp, "stop_reason", None), response_model=getattr(resp, "model", None),
                             input_tokens=tin, output_tokens=tout, cost_usd=round(usd, 5))


def _size(f):
    from PIL import Image
    with Image.open(f) as im:
        return im.size


def _image_block(data, media="image/jpeg"):
    return {"type": "image", "source": {"type": "base64", "media_type": media,
                                        "data": base64.standard_b64encode(data).decode("ascii")}}


def _gallery_blocks(files):
    content = []
    for k, f in enumerate(files, 1):
        content += [{"type": "text", "text": f"Image {k}:\n"}, _image_block(Path(f).read_bytes()), {"type": "text", "text": "\n"}]
    return content


def reference_worst(cfg, sizes):
    m = cfg["models"][CRITIC_MODEL]
    tin = image_tokens(sizes, m, cfg) + AR.text_tokens(REFERENCE_RULES) + 400
    return live_usd(tin, REF_MAX_TOKENS, m)


def critique_worst(cfg, sizes, n_answers):
    m = cfg["models"][CRITIC_MODEL]
    tin = image_tokens(sizes, m, cfg) + AR.text_tokens(CRITIQUE_RULES) + 600 + 120 * n_answers
    return live_usd(tin, CRIT_MAX_TOKENS, m)


def run_reference(client_fn, spend, cfg, product, request, scope, files):
    """Critic call 1 (blind). Returns (validated reference, meta)."""
    m = cfg["models"][CRITIC_MODEL]
    sizes = [_size(f) for f in files]
    text = (f"Product: {product}\nRequest: {request}\nScope: {scope}\n\nLabel all {len(files)} photos (image 1 to "
            f"{len(files)}).")
    params = dict(model=m["api_model"], max_tokens=REF_MAX_TOKENS, system=REFERENCE_RULES,
                  messages=[{"role": "user", "content": _gallery_blocks(files) + [{"type": "text", "text": text}]}],
                  output_config={"effort": "high", "format": {"type": "json_schema", "schema": REFERENCE_SCHEMA}})
    resp, usd, tin, tout = _metered(client_fn, spend, CRITIC_MODEL, m, "demo_critic_reference",
                                    reference_worst(cfg, sizes), params)
    meta = dict(stop_reason=getattr(resp, "stop_reason", None), cost_usd=round(usd, 5), input_tokens=tin,
                output_tokens=tout)
    if meta["stop_reason"] != "end_turn":
        raise ValueError(f"critic stopped early ({meta['stop_reason']})")
    return validate_reference(json.loads(_text(resp)), sizes), meta


def validate_reference(ref, sizes):
    """Critic output -> {anchor, evidence_demand, checklist, summary, photos: [{image, state, boxes_norm, boxes_px,
    failed_item, reasons, why, problem}]}. Malformed boxes are dropped and reported; boxes on non-SUFFICIENT photos are
    dropped (guide §5); a SUFFICIENT photo left without a valid box makes the reference unscorable for that photo."""
    by = {}
    for ph in ref.get("photos", []):
        k = ph.get("image")
        if isinstance(k, int) and 1 <= k <= len(sizes) and k not in by:
            by[k] = ph
    photos = []
    for k in range(1, len(sizes) + 1):
        ph = by.get(k)
        if ph is None:
            photos.append(dict(image=k, state=None, boxes_norm=[], boxes_px=[], failed_item=None, reasons=[],
                               why="", problem="critic gave no label for this photo"))
            continue
        w, h = sizes[k - 1]
        good = [list(b) for b in ph.get("boxes") or [] if P._box_checks(b) is None]
        problem = None
        if len(good) != len(ph.get("boxes") or []):
            problem = "malformed boxes dropped"
        if ph["state"] != "SUFFICIENT":
            good = []
        elif not good:
            problem = "SUFFICIENT without a valid box"
        photos.append(dict(image=k, state=ph["state"], boxes_norm=good,
                           boxes_px=[P.to_pixels(b, w, h) for b in good], failed_item=ph.get("failed_item"),
                           reasons=list(ph.get("reasons") or []), why=ph.get("why", ""), problem=problem))
    return dict(anchor=ref.get("anchor", ""), evidence_demand=ref.get("evidence_demand", ""),
                checklist=list(ref.get("checklist") or []), summary=ref.get("summary", ""), photos=photos)


def draw_overlays(files, chosen, ref_boxes_px, answer_boxes):
    """JPEG bytes of each chosen photo with the reference boxes (green) and the answers' boxes (own colour + letter).
    chosen: [image index]; ref_boxes_px: {k: [box]}; answer_boxes: {k: [(label, colour, box_px)]}."""
    from PIL import Image, ImageDraw, ImageFont
    out = []
    for k in chosen:
        im = Image.open(files[k - 1]).convert("RGB")
        d = ImageDraw.Draw(im)
        lw = max(2, round(max(im.size) / 300))
        try:
            font = ImageFont.load_default(size=max(14, lw * 7))
        except TypeError:
            font = ImageFont.load_default()
        for b in ref_boxes_px.get(k, []):
            d.rectangle(b, outline=REF_COLOUR, width=lw)
        for label, colour, b in answer_boxes.get(k, []):
            d.rectangle(b, outline=colour, width=lw)
            d.text((b[0] + lw, b[1] + lw), label, fill=colour, font=font)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        out.append((k, buf.getvalue(), im.size))
    return out


def run_critique(client_fn, spend, cfg, product, request, scope, files, reference_text, answers, source):
    """Critic call 2. answers: [{label, colour, text, verdict, image, box_px}]. Returns ({label: comment}, overall,
    meta)."""
    m = cfg["models"][CRITIC_MODEL]
    chosen = sorted({a["image"] for a in answers if a.get("image")})
    ref_px = {p["image"]: p["boxes_px"] for p in reference_text["photos"]}
    ans_px = {}
    for a in answers:
        if a.get("image"):
            ans_px.setdefault(a["image"], []).append((a["label"], a["colour"], a["box_px"]))
    drawn = draw_overlays(files, chosen, ref_px, ans_px)
    content = []
    for k, data, _ in drawn:
        content += [{"type": "text", "text": f"Image {k} (as chosen by at least one answer):\n"}, _image_block(data)]
    states = "\n".join(f"Image {p['image']}: {p['state']}" + (f" - {p['why']}" if p.get("why") else "")
                       for p in reference_text["photos"])
    lines = "\n".join(f"Answer {a['label']}: {a['text']}  ->  benchmark verdict: {a['verdict']}" for a in answers)
    content.append({"type": "text", "text": (
        f"Product: {product}\nRequest: {request}\nScope: {scope}\nGallery: {len(files)} photos.\n\n"
        f"Reference labels ({source}):\n{states}\n\nAnswers:\n{lines}\n\nWrite one comment per answer label "
        f"({', '.join(a['label'] for a in answers)}) and the overall comment.")})
    params = dict(model=m["api_model"], max_tokens=CRIT_MAX_TOKENS, system=CRITIQUE_RULES,
                  messages=[{"role": "user", "content": content}],
                  output_config={"effort": "medium", "format": {"type": "json_schema", "schema": CRITIQUE_SCHEMA}})
    worst = critique_worst(cfg, [s for _, _, s in drawn], len(answers))
    resp, usd, tin, tout = _metered(client_fn, spend, CRITIC_MODEL, m, "demo_critique", worst, params)
    meta = dict(stop_reason=getattr(resp, "stop_reason", None), cost_usd=round(usd, 5), input_tokens=tin,
                output_tokens=tout)
    if meta["stop_reason"] != "end_turn":
        raise ValueError(f"critic stopped early ({meta['stop_reason']})")
    out = json.loads(_text(resp))
    return {c["label"]: c["comment"] for c in out.get("comments", [])}, out.get("overall", ""), meta


def make_client_fn(key_file=None):
    """Lazy Anthropic client. The key comes from your key file (read here, never printed or logged) or from the
    environment / an `ant auth login` profile (the SDK's own resolution). max_retries=0: every attempt is one confirmed,
    reserved and settled call (an SDK retry could be billed without a reservation); a failed model shows as "could not
    run" and the presenter runs again."""
    state = {}

    def get():
        if "c" not in state:
            import anthropic
            if key_file:
                key = Path(key_file).expanduser().read_text().strip()
                state["c"] = anthropic.Anthropic(api_key=key, max_retries=0, timeout=300.0)
            else:
                state["c"] = anthropic.Anthropic(max_retries=0, timeout=300.0)
        return state["c"]
    return get


def credentials_available(key_file=None):
    import os
    if key_file:
        p = Path(key_file).expanduser()
        return p.is_file() and p.stat().st_size > 0
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def round_up_cents(x):
    return math.ceil(x * 100) / 100
