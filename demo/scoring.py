"""Demo verdicts by the benchmark's own scorer (tools/bench/metrics.score_variant), never re-implemented.

The reference is either the S2 dev gold (when the run's request and photos match a gold request) or the critic's blind
labels. Each model answer becomes one scored outcome; the verdict code, a plain-English label and a rank follow the
benchmark's error ladder (invalid -> false abstention -> wrong photo -> wrong box -> correct; for N/D references:
unsupported box -> wrong abstention kind -> correct abstention).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402,F401  (puts the benchmark's tools/bench on the path)
import metrics as M  # noqa: E402

MEANING = {"NOT_VISIBLE": "no photo shows the part", "INSUFFICIENT_DETAIL":
           "the part is visible, but no photo shows it fully or closely enough"}
NONE_QUALIFIES = {"NOT_VISIBLE": "no photo shows the part",
                  "INSUFFICIENT_DETAIL": "no photo shows it fully or closely enough"}
RANK = {"correct": 5, "correct_abstain": 5, "wrong_box": 3, "abstain_wrong_kind": 3, "wrong_photo": 2,
        "false_abstention": 1, "unsupported_box": 1, "invalid": 0, "no_answer": -1, "not_scored": -2}


def reference_gold(photo_ids, states_boxes, box_unit="part"):
    """metrics gold dict for the shown photos. states_boxes: {photo id: {state, boxes (px), wh}}. Raises KeyError
    when a shown photo has no reference label, ValueError when the reference is not scorable."""
    gold = dict(request_id="demo", family="demo", box_unit=box_unit,
                photos={pid: dict(wh=tuple(states_boxes[pid]["wh"]), state=states_boxes[pid]["state"],
                                  boxes=[list(b) for b in states_boxes[pid]["boxes"]]) for pid in photo_ids})
    M.validate_gold(gold)
    return gold


def set_label(gold, photo_ids):
    return M.derive_label(gold["photos"][p]["state"] for p in photo_ids)


def verdict(gold, photo_ids, parsed, infra_error=None):
    """parsed: parse.* output ({status, image, box_px, raw, reason}). Returns {code, label, iou, correct, rank}."""
    if infra_error is not None or parsed is None:
        return dict(code="no_answer", label="No answer (the model could not be run)", iou=None, correct=False,
                    rank=RANK["no_answer"])
    variant = dict(variant_id="demo", request_id="demo", family="demo", type="orig", photos=list(photo_ids))
    pred = dict(status=parsed["status"], image=parsed.get("image"), box_px=parsed.get("box_px"),
                raw=parsed.get("raw"), infra_failure=False)
    o = M.score_variant(gold, variant, pred)
    y, yhat, iou = o["gold"], o["pred"], o["best_iou"]
    if y == M.A:
        code = o["error"]
        label = {"correct": f"Correct: right photo, box matches (IoU {iou:.2f})" if iou is not None else "Correct",
                 "wrong_box": f"Right photo, box off (IoU {iou or 0:.2f}; needs 0.50)",
                 "wrong_photo": "Picked a photo that does not show it fully or closely enough",
                 "false_abstention": f"Said {yhat.replace('_', ' ').lower()}, but a photo does show it",
                 "invalid": f"Invalid answer ({parsed.get('reason') or 'format'})"}[code]
    elif yhat == M.INV:
        code, label = "invalid", f"Invalid answer ({parsed.get('reason') or 'format'})"
    elif yhat == y:
        code, label = "correct_abstain", f"Correct: {y.replace('_', ' ').lower()} ({MEANING[y]})"
    elif yhat in (M.N, M.D):
        code, label = "abstain_wrong_kind", (f"Said no, wrong reason: said {yhat.replace('_', ' ').lower()}, "
                                             f"the right answer is {y.replace('_', ' ').lower()}")
    else:
        code, label = "unsupported_box", f"Pointed at a photo that does not qualify: {NONE_QUALIFIES[y]}"
    return dict(code=code, label=label, iou=iou, correct=bool(o["correct"]), rank=RANK[code])


def best(verdicts):
    """Keys of the best answers: highest rank, ties broken by IoU (None counts as 0); [] if nothing was scored."""
    scored = {k: v for k, v in verdicts.items() if v and v["code"] not in ("not_scored",)}
    if not scored:
        return []
    key = {k: (v["rank"], v["iou"] or 0.0) for k, v in scored.items()}
    top = max(key.values())
    return sorted(k for k, v in key.items() if v == top)


def scoreboard(runs):
    """Per model over saved runs: answered, correct, and each verdict code; split by reference kind."""
    out = {}
    for r in runs:
        kind = (r.get("reference") or {}).get("kind")
        if kind not in ("gold", "critic"):
            continue
        for key, c in (r.get("contestants") or {}).items():
            if key.startswith("fake_"):        # stand-ins are never models
                continue
            v = c.get("verdict")
            if not v or v["code"] == "not_scored":
                continue
            row = out.setdefault(key, dict(display=c.get("display", key), runs=0, correct=0, best=0, by_code={},
                                           gold_runs=0, gold_correct=0))
            row["runs"] += 1
            row["correct"] += bool(v["correct"])
            row["best"] += bool(r.get("best_is_correct")) and key in (r.get("best") or [])
            row["by_code"][v["code"]] = row["by_code"].get(v["code"], 0) + 1
            if kind == "gold":
                row["gold_runs"] += 1
                row["gold_correct"] += bool(v["correct"])
    return dict(sorted(out.items(), key=lambda kv: (-kv[1]["correct"] / max(1, kv[1]["runs"]), kv[0])))
