"""Pack the Colab worker for the demo: a code bundle (the benchmark's tools/infer + tools/bench, read from the
ShowMe-Bench checkout, plus this repository's demo/worker.py and demo/bench.py, stored as tools/demo/) and the
notebook, written to demo/.cache/colab_pack (gitignored) by default. No photo, label, gold or run file is ever packed;
dev photos and uploads reach the Colab worker as bytes per request, verified against their sha256 there.

  SHOWME_BENCH=<checkout> python -I demo/colab_pack.py [--out DIR]

Then upload both files to your own Drive, folder MyDrive/showmebench/private/ (never a shared drive), open the
notebook in Colab with an A100 runtime and run it top to bottom (demo/README.md, "Colab worker").
"""
import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench import BENCH, CACHE  # noqa: E402

DIRS = ("tools/infer", "tools/bench")                      # from the benchmark checkout (read only)
FILES = {"tools/demo/worker.py": HERE / "worker.py",       # from this repository, in the bundle's layout
         "tools/demo/bench.py": HERE / "bench.py"}
SKIP = ("__pycache__", ".pyc", ".DS_Store", "/.cache/")
OUT = CACHE / "colab_pack"


def files():
    """[(path in the bundle, file on disk)]."""
    out = []
    for d in DIRS:
        out += [(p.relative_to(BENCH).as_posix(), p) for p in sorted((BENCH / d).rglob("*"))
                if p.is_file() and not any(s in p.as_posix() for s in SKIP)]
    out += list(FILES.items())
    for name, p in out:   # only code and its small docs: a data or image file here would be a packing mistake
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".zip", ".jsonl"):
            raise SystemExit(f"refusing to pack {name}")
    return out


def pack(out=OUT):
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    z = out / "showme_demo_code.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, p in files():
            zf.write(p, name)
    nb = out / "showme_demo_colab_worker.ipynb"
    shutil.copyfile(HERE / "colab_worker.ipynb", nb)
    return z, nb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(OUT), help="output folder (default demo/.cache/colab_pack)")
    a = ap.parse_args(argv)
    z, nb = pack(a.out)
    print(f"{z}  ({z.stat().st_size // 1024} KB, sha256 {hashlib.sha256(z.read_bytes()).hexdigest()[:16]}...)")
    print(nb)
    print("Upload both to MyDrive/showmebench/private/ on your own Drive, then open the notebook in Colab (A100).")


if __name__ == "__main__":
    main()
