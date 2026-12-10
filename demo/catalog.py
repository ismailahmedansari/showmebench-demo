"""ShowMe-Bench demo catalog: which galleries the demo may show, their photos, suggested requests and dev gold.

Safety rules for the demo:
  * DEV ONLY. A gallery is offered only if its family is split "dev" in the frozen split manifest AND was already
    dev-exposed at the split (data/DEV_EXPOSURE.csv / split_manifest.dev_exposed_at_split), so the demo creates no
    new exposure. Start-up refuses (CatalogError) if any offered family is in the test split or in any
    Step 3 family file (data/build/s3_families.json, data/build/s3_150/s3_families.json).
  * Test photos are known only as hashes (test_hashes), used by the upload guard to refuse them; no test photo path
    is ever served or sent anywhere.
  * Right answers = the benchmark's S2 dev label build (tools/freeze/s2_dev.py build, the project's own export). It is
    built into demo/.cache (gitignored) and never leaves this machine.
The benchmark checkout (bench.BENCH) is only read: its frozen inputs, photos and label tools.
"""
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BENCH, CACHE  # noqa: E402,F401  (CACHE: demo/.cache; server --cache replaces it)
import metrics as M  # noqa: E402  (the benchmark's own label rule, never re-implemented)

IMAGES = BENCH / "data/raw/deepfashion/img_highres"
CENSUS = BENCH / "data/freeze_inputs/census.json"
SPLIT = BENCH / "data/freeze_inputs/split_manifest.json"
REQUESTS = BENCH / "data/freeze_inputs/request_manifest.json"
DEV_EXPOSURE = BENCH / "data/DEV_EXPOSURE.csv"
S3_FILES = (BENCH / "data/build/s3_families.json", BENCH / "data/build/s3_150/s3_families.json")
GOLD_STAMP = ("Examples come from a separate set of products, not the test set; their right answers are our labels "
              "for that set. Test photos are never shown or sent to a model.")
MIN_PHOTOS, MAX_PHOTOS = 3, 8      # the benchmark's 3-8 photo gallery contract


class CatalogError(Exception):
    pass


def _json(p):
    return json.loads(Path(p).read_text())


def s3_families(files=S3_FILES):
    out = set()
    for f in files:
        if Path(f).exists():
            out |= set(_json(f)["families"])
    return out


def exposed_items(path=DEV_EXPOSURE):
    """Item ids (inshop:id_xxxxxxxx) logged in DEV_EXPOSURE.csv."""
    with open(path, newline="") as f:
        return {r["family_key"].split(":", 1)[1] for r in csv.DictReader(f)}


class Catalog:
    def __init__(self, census=CENSUS, split=SPLIT, requests=REQUESTS, dev_exposure=DEV_EXPOSURE, s3_files=S3_FILES,
                 images=IMAGES, gold_dir=None):
        self.images = Path(images)
        products = _json(census)["products"]
        sm = _json(split)
        splits = sm["splits"]
        exposed_fams = set(sm.get("dev_exposed_at_split", []))
        items = exposed_items(dev_exposure)
        exposed_fams |= {p["family"] for p in products.values() if p["directory_item_id"] in items}
        s3 = s3_families(s3_files)
        allowed = {f for f in exposed_fams if splits.get(f) == "dev"}
        bad = sorted(f for f in allowed if splits.get(f) != "dev" or f in s3)
        if bad:
            raise CatalogError(f"refusing to start: offered families outside the dev split or in Step 3: {bad[:5]}")
        self.test_hashes = {ph["sha256"] for p in products.values() if splits.get(p["family"]) == "test"
                            for ph in p["photo_meta"]}
        self.test_files = sorted(str(self.images / k.rsplit("/", 1)[0] / ph["photo_id"]) for k, p in products.items()
                                 if splits.get(p["family"]) == "test" for ph in p["photo_meta"])
        # dev photos of families never exposed: an upload of one is refused (it would be a new exposure)
        self.unexposed_dev_hashes = {ph["sha256"] for p in products.values()
                                     if splits.get(p["family"]) == "dev" and p["family"] not in allowed
                                     for ph in p["photo_meta"]}
        self.unexposed_dev_files = sorted(str(self.images / k.rsplit("/", 1)[0] / ph["photo_id"])
                                          for k, p in products.items()
                                          if splits.get(p["family"]) == "dev" and p["family"] not in allowed
                                          for ph in p["photo_meta"])
        rows = _json(requests)
        by_family = {}
        for r in rows:
            if r["family"] in allowed:
                by_family.setdefault(r["family"], []).append(r)
        self.products, self.photos = {}, {}
        for key, p in sorted(products.items()):
            fam = p["family"]
            if fam not in allowed or not MIN_PHOTOS <= len(p["photo_meta"]) <= MAX_PHOTOS:
                continue
            item_dir = key.rsplit("/", 1)[0]
            photos = []
            for ph in p["photo_meta"]:
                rel = f"{item_dir}/{ph['photo_id']}"
                self.photos[ph["sha256"]] = dict(file=str(self.images / rel), rel=rel, wh=(ph["width"], ph["height"]),
                                                 family=fam, source="dev")
                photos.append(dict(sha256=ph["sha256"], view=ph["view"], wh=[ph["width"], ph["height"]]))
            reqs = by_family.get(fam, [])
            noun = next((r["product_description"] for r in reqs), None) or _noun_from_category(p["category"])
            self.products[key] = dict(id=key, family=fam, category=p["category"], noun=noun, photos=photos,
                                      suggestions=[dict(request=r["request"], scope=r["scope"], kind=r["kind"],
                                                        target=r["target"], request_id=r["request_id"])
                                                   for r in sorted(reqs, key=lambda r: r["slot"])],
                                      gold=[])
        for fam in {p["family"] for p in self.products.values()}:
            if splits.get(fam) != "dev" or fam in s3:    # belt and braces: re-checked on the final list
                raise CatalogError(f"refusing to start: {fam} is not a dev family")
        self.gold_stamp = None
        self.examples = []
        if gold_dir is not None:
            self._load_gold(Path(gold_dir))

    # ------------------------------------------------------------------ gold (S2 dev build)
    def _load_gold(self, d):
        stim, gold = _json(d / "dev_stimuli.json"), _json(d / "dev_gold.json")
        if stim.get("split") != "dev":
            raise CatalogError("gold export is not a dev stimulus set")
        sha_of = {pid: ph["sha256"] for pid, ph in stim["photos"].items()}
        for rid, g in sorted(gold.items()):
            q = stim["requests"].get(rid)
            prod = self.products.get(g["product"])
            if q is None or prod is None:
                continue
            photos = {sha_of[pid]: dict(state=ph["state"], boxes=[list(map(float, b)) for b in ph["boxes"]],
                                        wh=list(ph["wh"]))
                      for pid, ph in g["photos"].items()}
            prod["gold"].append(dict(request_id=rid, request=q["request"], scope=q["scope"],
                                     product_text=q["product_text"], box_unit=g["box_unit"], photos=photos,
                                     target=q.get("target")))
        self.gold_stamp = GOLD_STAMP
        self.examples = curate(self.products)

    def gold_for(self, product_id, request, scope):
        """The gold record whose request text and scope equal the run's (exact match), else None."""
        p = self.products.get(product_id)
        for g in (p or {}).get("gold", []):
            if g["request"].strip() == request.strip() and g["scope"] == scope:
                return g
        return None

    # ------------------------------------------------------------------ listing
    def listing(self):
        """What the page offers: the curated examples only (no long product list)."""
        out = []
        for e in self.examples:
            p = self.products[e["product_id"]]
            shown = [x["sha256"] for x in p["photos"] if x["sha256"] not in set(e["hidden"])]
            out.append(dict(e, category=p["category"], n_photos=len(p["photos"]), cover=shown[0]))
        return out

    def photo_path(self, sha):
        ph = self.photos.get(sha)
        return Path(ph["file"]) if ph else None


# ---------------------------------------------------------------------------------------------- curated examples
# The live demo offers only a few curated examples, chosen from the S2 dev gold requests by
# the written rule in curate() — never by looking at model outputs. CURATED records what the rule returns on the
# PROVISIONAL S2 dev gold export; tests/test_demo.py checks that the rule still gives exactly these.
EXAMPLE_QUOTA = (("NOT_VISIBLE", 1), ("ANSWERABLE", 2), ("INSUFFICIENT_DETAIL", 2))   # filled in this order
EXAMPLE_ORDER = ("ANSWERABLE", "INSUFFICIENT_DETAIL", "NOT_VISIBLE")                    # Example 1, 2, ... order
N_EDIT_MIN = 3        # EVAL_SPEC N_edit (A -> N): keep exactly the ABSENT photos; eligible iff at least 3 remain
CURATED = ("scr_22398be792", "scr_516d2b66dd", "scr_194a8d966e", "scr_665c56330f", "scr_77dfc687ab")


def example_candidates(products):
    """Every S2 dev gold request that can be a clean example, as (answer, edited, request_id, product, gold, hidden):
      * the gold labels every photo of the product's gallery (the run is graded on the whole gallery);
      * ANSWERABLE only when the right photo is unambiguous: exactly one SUFFICIENT photo with exactly one gold box;
      * INSUFFICIENT_DETAIL / NOT_VISIBLE as labelled on the whole gallery;
      * NOT_VISIBLE also by the benchmark's N_edit of an ANSWERABLE request (keep exactly the ABSENT photos, at least
        N_EDIT_MIN of them): the other photos start hidden. A natural one is preferred (edited=1 sorts after 0)."""
    out = []
    for p in products.values():
        shas = [x["sha256"] for x in p["photos"]]
        for g in p["gold"]:
            if not set(shas) <= set(g["photos"]):
                continue
            states = {s: g["photos"][s]["state"] for s in shas}
            label = M.derive_label(states.values())
            if label == "ANSWERABLE":
                suff = [s for s in shas if states[s] == "SUFFICIENT"]
                if len(suff) == 1 and len(g["photos"][suff[0]]["boxes"]) == 1:
                    out.append((label, 0, g["request_id"], p, g, []))
                absent = [s for s in shas if states[s] == "ABSENT"]
                if len(absent) >= N_EDIT_MIN:
                    out.append(("NOT_VISIBLE", 1, g["request_id"], p, g, [s for s in shas if s not in absent]))
            else:
                out.append((label, 0, g["request_id"], p, g, []))
    return out


def curate(products):
    """The curated examples. Answer classes are filled in EXAMPLE_QUOTA order (most constrained first); inside a class
    candidates go natural before edited, then by request id; a candidate is skipped when its product or its target
    part (e.g. stitching, pocket) is already used, so every example is a different product and a different part."""
    cands = sorted(example_candidates(products), key=lambda c: (c[1], c[2]))
    chosen, used_products, used_targets = [], set(), set()
    for answer, quota in EXAMPLE_QUOTA:
        k = 0
        for c in cands:
            if k == quota:
                break
            target = c[4].get("target")
            if c[0] != answer or c[3]["id"] in used_products or (target and target in used_targets):
                continue
            chosen.append(c)
            used_products.add(c[3]["id"])
            used_targets.add(target)
            k += 1
    chosen.sort(key=lambda c: (EXAMPLE_ORDER.index(c[0]), c[2]))
    return [dict(n=i + 1, request_id=c[2], product_id=c[3]["id"], request=c[4]["request"], scope=c[4]["scope"],
                 noun=c[4].get("product_text") or c[3]["noun"], target=c[4].get("target"), expected=c[0],
                 hidden=list(c[5]), edit="N_edit" if c[5] else None) for i, c in enumerate(chosen)]


def _noun_from_category(cat):
    leaf = cat.split("/", 1)[-1].lower()
    for k, v in (("dress", "the dress"), ("skirt", "the skirt"), ("short", "the shorts"), ("pant", "the pants"),
                 ("jean", "the jeans"), ("denim", "the jeans"), ("jacket", "the jacket"), ("sweater", "the sweater"),
                 ("cardigan", "the cardigan"), ("hood", "the sweatshirt"), ("romper", "the romper")):
        if k in leaf:
            return v
    return "the top"


def build_gold(out=None):
    """Run the benchmark's S2 dev export (tools/freeze/s2_dev.py build) into the demo cache (never into the benchmark
    checkout); returns the directory."""
    out = Path(out or CACHE / "s2dev")
    if (out / "dev_gold.json").exists() and (out / "dev_stimuli.json").exists():
        return out
    spec = importlib.util.spec_from_file_location("s2_dev_demo", BENCH / "tools/freeze/s2_dev.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["s2_dev_demo"] = m
    spec.loader.exec_module(m)
    m.build(out, "provisional")
    return out


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
