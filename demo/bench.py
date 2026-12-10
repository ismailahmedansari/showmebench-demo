"""Where the ShowMe-Bench checkout is.

The demo runs on top of a ShowMe-Bench checkout: it imports the benchmark's code (tools/infer, tools/bench, tools/data,
tools/freeze) and reads its frozen data inputs, its photos and its number ledger (report/NUMBERS.json). It never
writes into that checkout: everything the demo writes (cache, uploads, saved runs, spend ledger, Colab pack, Python
bytecode) goes under demo/.cache in this repository.

The checkout is, in this order:
  1. the directory named by the environment variable SHOWME_BENCH;
  2. a sibling checkout ../showmebench next to this repository;
  3. the Colab code bundle (demo/colab_pack.py), which carries the benchmark's tools/ next to tools/demo/worker.py.
Otherwise the demo stops with one clear error.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # demo/
REPO = HERE.parent                              # this repository
CACHE = HERE / ".cache"                         # everything the demo writes (gitignored)
MARKERS = ("tools/bench/metrics.py", "tools/infer/run_matrix.py")
HELP = "set SHOWME_BENCH to a ShowMe-Bench checkout (https://github.com/ismailahmedansari/showmebench)"


class BenchNotFound(SystemExit):
    """Raised (as a clean exit with one message) when no ShowMe-Bench checkout can be found."""


def is_checkout(path):
    return path is not None and all((Path(path) / m).is_file() for m in MARKERS)


def find(env=None, repo=REPO, here=HERE):
    """The ShowMe-Bench checkout (an absolute Path), or BenchNotFound."""
    env = os.environ.get("SHOWME_BENCH", "") if env is None else env
    if env.strip():
        p = Path(env.strip()).expanduser().resolve()
        if is_checkout(p):
            return p
        raise BenchNotFound(f"SHOWME_BENCH={env.strip()} is not a ShowMe-Bench checkout (no {MARKERS[0]}): {HELP}.")
    sibling = Path(repo).resolve().parent / "showmebench"
    if is_checkout(sibling):
        return sibling
    bundle = Path(here).resolve().parents[1]          # Colab bundle: <bundle>/tools/demo/worker.py
    if is_checkout(bundle):
        return bundle
    raise BenchNotFound(f"No ShowMe-Bench checkout found: {HELP} (or clone it next to this repository as "
                        f"../showmebench).")


BENCH = find()
# Python writes bytecode next to the modules it imports; send it to the demo's own cache instead, so importing the
# benchmark's code never writes into the checkout.
if sys.pycache_prefix is None:
    sys.pycache_prefix = str(CACHE / "pycache")
for _d in ("tools/data", "tools/bench", "tools/infer"):
    if str(BENCH / _d) not in sys.path:
        sys.path.insert(0, str(BENCH / _d))
if str(HERE) in sys.path:                         # the demo's own modules stay first
    sys.path.remove(str(HERE))
sys.path.insert(0, str(HERE))
