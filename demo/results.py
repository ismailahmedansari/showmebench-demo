"""Frozen benchmark results for the demo's Results view (GET /api/results).

Every number is read from the committed number ledger report/NUMBERS.json (showme-number-registry/1) and rendered as
format(value, fmt) — the same text report/REPORT.md cites as `<text><!--#<entry id>-->` — so the page always
matches the report; no number is typed in here. Literals that are not results (the confidence level of the intervals,
the IoU threshold) come from the reviewed allowlist report/LITERALS.json. The Claude API entries must carry the ledger's
"role": "descriptive" and every open-model entry must carry none, or the build refuses; the page itself only tags
those rows "API".

Output: plain JSON. Prose (labels, hover help) is a list of segments: a str (plain text, no typed numbers), a number
cell {"id", "text", "value"} (text = the ledger's formatted value; value only positions the bars and ranks rows), a
literal {"lit", "text"} or a row count {"count", "text"}. The page sets every segment with textContent. Results are numbers only: no photo, no item id.
"""
import hashlib
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BENCH  # noqa: E402

ROOT = BENCH                # the ShowMe-Bench checkout (read only)
LEDGER = ROOT / "report/NUMBERS.json"
LITERALS = ROOT / "report/LITERALS.json"
SCHEMA = "showme-demo-results/1"
LEDGER_SCHEMA = "showme-number-registry/1"
LIT_SCHEMA = "showme-literals/1"
OPEN = ("qwen3vl8b", "qwen3vl4b", "migician", "internvl35_8b", "qwen2vl7b")      # the report's row order
TWO_STEP = ("qwen3vl8b", "qwen3vl4b", "migician", "internvl35_8b")    # the four main open models (two-step ran on all)
CONTROL = "qwen2vl7b"
API = ("claude_opus55", "claude_sonnet55")
H3_MODEL = "qwen3vl8b"      # the model of planned test H3
DESCRIPTIVE = "descriptive"
API_HELP = ("Run through the Anthropic API with the same prompt, parser and items; descriptive, not part of the "
            "planned tests.")


class ResultsError(Exception):
    pass


class Ledger:
    def __init__(self, path=None, literals=None):
        path, literals = Path(path or LEDGER), Path(literals or LITERALS)
        try:
            raw = Path(path).read_bytes()
            d = json.loads(raw)
            lits = json.loads(Path(literals).read_text())
        except (OSError, ValueError) as e:
            raise ResultsError(f"cannot read the number ledger: {e}") from None
        if d.get("schema") != LEDGER_SCHEMA or not isinstance(d.get("entries"), dict):
            raise ResultsError(f"{Path(path).name} is not a {LEDGER_SCHEMA} ledger")
        if lits.get("schema") != LIT_SCHEMA:
            raise ResultsError(f"{Path(literals).name} is not a {LIT_SCHEMA} allowlist")
        self.entries, self.literals = d["entries"], lits.get("literals") or {}
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.path = Path(path)

    def n(self, eid, descriptive=False):
        """One number cell: the ledger's formatted text, exactly as the report cites it."""
        e = self.entries.get(eid)
        if e is None:
            raise ResultsError(f"ledger entry {eid!r} is missing")
        want = DESCRIPTIVE if descriptive else None
        if e.get("role") != want:
            raise ResultsError(f"ledger entry {eid!r} has role {e.get('role')!r}, expected {want!r}")
        try:
            text = format(e["value"], e["fmt"])
        except (KeyError, TypeError, ValueError) as ex:
            raise ResultsError(f"ledger entry {eid!r} cannot be formatted: {ex}") from None
        return dict(id=eid, text=text, value=e["value"])

    def ci(self, eid, descriptive=False, conditional=False):
        """Point estimate with its 95% interval (entries <id>, <id>.lo, <id>.hi)."""
        return dict(est=self.n(eid, descriptive), lo=self.n(eid + ".lo", descriptive),
                    hi=self.n(eid + ".hi", descriptive), conditional=conditional)

    def lit(self, name):
        vals = (self.literals.get(name) or {}).get("values") or []
        if len(vals) != 1:
            raise ResultsError(f"literal {name!r} needs exactly one allowed value in the allowlist")
        return dict(lit=name, text=vals[0])


def build(display, ledger=None):
    """The Results view as JSON: a title and subtitle, three cross-model findings, ONE table of all seven models sorted
    by G@0.5 (the Claude API rows tagged "API"; their ledger entries must be descriptive) plus the always-Not-visible
    baseline, a visible definitions line, the two-step chart (every model, sorted by one-step G@0.5) and one footer.
    Rankings and ranges are chosen by comparing ledger values; no number is computed. display: {model key: name}."""
    L = ledger or Ledger()
    n, ci, lit = L.n, L.ci, L.lit
    name = {k: display[k] for k in OPEN + API}
    val = lambda eid: n(eid)["value"]          # noqa: E731 - only to rank and compare, never shown

    columns = [
        dict(key="g50", label="G@0.5", sub=[lit("ci"), " CI"], bar=True, help=[
            "Main score: the right photo and a box that overlaps the right box with IoU of at least ", lit("iou"),
            "."]),
        dict(key="photo", label="Photo choice", sub=[lit("ci"), " CI"], bar=True,
             help=["How often the model picks a photo that shows the detail."]),
        dict(key="boxcond", label="Box given the right photo",
             help=["Of the answers on a right photo, how often the box is right too."]),
        dict(key="bts2", label="BTS₂", sub=[lit("ci"), " CI"], help=[
            "Mean of G@0.5 and the share of Not-visible edits answered Not visible. That half rests on only ",
            n("n.N_edit"), " edits, so its intervals (†) are conditional and wide: read G@0.5 first."]),
        dict(key="saysno", label="Says no when unclear", help=[
            "Share of the ", n("n.Dnat"), " not-clear-enough requests answered Not visible or Insufficient detail."]),
    ]
    rows = [dict(key=k, name=name[k], tag=None, g50=ci(f"g50.{k}"), photo=ci(f"photo.{k}"), boxcond=n(f"boxcond.{k}"),
                 bts2=ci(f"bts2.{k}", conditional=True), saysno=n(f"fa.{k}.recall")) for k in OPEN]
    rows += [dict(key=k, name=name[k], tag="API", tag_help=API_HELP,
                  g50=ci(f"api.{k}.g50", descriptive=True), photo=ci(f"api.{k}.photo", descriptive=True),
                  boxcond=n(f"api.{k}.box", descriptive=True),
                  bts2=ci(f"api.{k}.bts2", descriptive=True, conditional=True),
                  saysno=n(f"api.{k}.abst", descriptive=True)) for k in API]
    rows.sort(key=lambda r: -r["g50"]["est"]["value"])          # G@0.5, highest first (stable on ties)
    baseline = dict(key="always_not_visible", name="Always says Not visible", baseline=True,
                    help="A fixed answer, not a model: it gives BTS₂ its floor.",
                    g50=n("base.nv.g50"), photo=n("base.nv.photo"), boxcond=None, bts2=n("base.nv.bts2"), saysno=None)
    definitions = [
        "G@0.5: the right photo and a box overlapping the right box (IoU ≥ ", lit("iou"), "). ",
        "Photo choice: picks a photo that shows the detail. ",
        "BTS₂: mean of G@0.5 and Not-visible recall on only ", n("n.N_edit"), " edits (†: conditional interval). ",
        "Brackets: ", lit("ci"), " CI."]

    # three cross-model findings, each chosen by comparing ledger values (no single-model framing)
    best = rows[0]
    best_open = next(r for r in rows if r["tag"] is None)
    ubox = sorted(TWO_STEP, key=lambda k: val(f"fa.{k}.ubox"))
    gains = sorted(TWO_STEP, key=lambda k: val(f"sl.ts.{k}.gain"))
    lo_gain, hi_gain = gains[0], max(TWO_STEP, key=lambda k: val(f"sl.ts.{k}.gain"))
    flat = [name[k] for k in TWO_STEP if val(f"ts.{k}.gd.lo") <= 0 <= val(f"ts.{k}.gd.hi")]
    findings = [
        dict(big=[best["g50"]["est"]], label=f"Best G@0.5: {best['name']}",
             sub=None if best is best_open else [f"Best open model: {best_open['name']}, ", best_open["g50"]["est"]],
             help=["G@0.5: the right photo and a box that overlaps the right box (IoU ≥ ", lit("iou"), ")."]),
        dict(big=[n(f"fa.{ubox[0]}.ubox"), "–", n(f"fa.{ubox[-1]}.ubox")], label="Unclear details still get a box",
             sub=["Across the four main open models"],
             help=["Share of the ", n("n.Dnat"), " requests that no photo shows clearly enough where the model still "
                   f"draws a box: lowest {name[ubox[0]]}, highest {name[ubox[-1]]}."]),
        dict(big=[n(f"sl.ts.{lo_gain}.gain"), " to ", n(f"sl.ts.{hi_gain}.gain")], label="Two steps raise G@0.5",
             sub=["All four models it was run on" + (f"; not significant for {', '.join(flat)}" if flat else "")],
             help=["Pick the photo first, then box the detail in a second call. Gain in G@0.5 over one call."]
             + ([" The ", lit("ci"), f" interval includes zero for {', '.join(flat)}."] if flat else [])),
    ]

    # the two-step chart: every model, by one-step G@0.5; two-step ran on the four main open models only
    p3, alpha = n("H3.p"), n("alpha")
    two_rows = []
    for k in TWO_STEP:
        test = None
        if k == H3_MODEL:
            ok = p3["value"] < alpha["value"]
            test = dict(id="H3", passed=ok, label="Planned test " + ("✓" if ok else "✗"), help=[
                "The planned test H3 is on BTS₂: two-step − one-step = ", n("H3.T"), " with Holm-adjusted p = ", p3,
                ". The other rows are exploratory."])
        two_rows.append(dict(key=k, name=name[k], one=n(f"ts.{k}.g1"), two=n(f"ts.{k}.g2"), gain=ci(f"ts.{k}.gd"),
                             test=test, note=None))
    for k in API:     # the Claude two-step runs were added after the main results (descriptive)
        if f"apx.{k}.g2" in L.entries:
            two_rows.append(dict(key=k, name=name[k], one=n(f"api.{k}.g50", descriptive=True),
                                 two=n(f"apx.{k}.g2", descriptive=True), gain=ci(f"apx.{k}.gd", descriptive=True),
                                 test=None, note="API · added after the main results"))
        else:
            two_rows.append(dict(key=k, name=name[k], one=n(f"api.{k}.g50", descriptive=True), two=None, gain=None,
                                 test=None, note="API · two-step not run"))
    two_rows.append(dict(key=CONTROL, name=f"{name[CONTROL]} (control)", one=n(f"g50.{CONTROL}"), two=None, gain=None,
                         test=None, note="not run two-step"))
    two_rows.sort(key=lambda r: -r["one"]["value"])
    two_step = dict(title="Two steps: pick the photo, then draw the box", rows=two_rows,
                    columns=[["Model"], ["G@0.5"], ["One → two steps"], ["Gain [", lit("ci"), " CI]"],
                             ["Planned test"]],
                    help=[f"Only {name[H3_MODEL]} carries a planned test (H3, on BTS₂); the other rows are "
                          "exploratory."])
    n_models = len(rows)
    return dict(
        schema=SCHEMA,
        ledger=dict(path=L.path.relative_to(ROOT).as_posix() if L.path.is_relative_to(ROOT) else L.path.name,
                    sha256=L.sha256, report="report/REPORT.md"),
        title="Results on the test set",
        subtitle=[n("n.orig"), " requests · ", n("n.families"), " product families · ",
                  dict(count="models", text=str(n_models)), " models"],
        findings=findings, columns=columns, rows=rows, baseline=baseline, definitions=definitions,
        two_step=two_step,
        footer="Full details, methods and limitations: see the report.",
        footer_help="Numbers are taken directly from the report.")


def cells(obj):
    """Every number cell in a build() result (for tests and checks)."""
    if isinstance(obj, dict):
        if set(obj) == {"id", "text", "value"}:
            yield obj
            return
        for v in obj.values():
            yield from cells(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from cells(v)
