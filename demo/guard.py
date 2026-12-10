"""Upload guard for the demo: uploaded photos become safe, uniform model inputs; test photos and never-used dev photos
are refused.

  * Refused when the uploaded bytes are a test-split photo (exact sha256 from the census) or a near copy of one:
    dHash AND pHash both within 6 bits of the same indexed photo (tools/data/phash.py "both hashes <= d" merge rule),
    checked on the original upload, the normalised photo, its mirror image and its border-trimmed crop. Resized,
    re-encoded, mirrored and letterboxed copies keep both hashes close. The looser "either hash" audit rule (R26 L2)
    refused plain studio-like images in testing (any centred garment on a light background is within 6 bits of one of
    ~40k photos on a single hash), so it is not used here. Test photos never reach a model or an API.
  * Dev photos of families the project never used (not dev-exposed) are refused the same way, exact or near copy:
    sending one to a model would expose a product the project has kept unseen.
  * Accepted uploads: EXIF orientation applied, every metadata block dropped (EXIF, XMP, comments, ICC: phones store
    GPS in EXIF and XMP), converted to RGB, downscaled to fit the benchmark's 1 MP per-photo cap (never upscaled), saved
    as JPEG quality 92. Every model sees these exact bytes; their sha256 is the photo id.
  * An upload whose bytes equal a dev-exposed photo is mapped to that dev photo (same id as the catalog's).
Refusals are plain sentences for the visitor: no rule names, file names or hash distances.
"""
import hashlib
import io
import json
import math
import sys
import threading
from pathlib import Path

from PIL import Image, ImageChops, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402,F401  (puts the benchmark's tools/data on the path)
import phash as PH  # noqa: E402

MAX_PIXELS = 1_000_000        # the benchmark's frozen per-photo cap: 1 MP for all models
MAX_BYTES = 30 * 2 ** 20
MAX_DISTANCE = 6              # bits, on BOTH hashes of the same indexed photo
JPEG_QUALITY = 92
STILL_MULTIFRAME = {"MPO"}    # phone JPEGs with a depth / HDR gain map: the first frame is the photo
REFUSE = {"test": "This photo is from our test set and can't be used here.",
          "unexposed_dev": "This catalogue photo can't be used here; try one of the examples or your own photo."}


class Refused(Exception):
    pass


def fit_cap(w, h, cap=MAX_PIXELS):
    if w * h <= cap:
        return w, h
    s = math.sqrt(cap / (w * h))
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    while nw * nh > cap:
        nw, nh = nw - 1, max(1, int((nw - 1) * h / w))
    return nw, nh


def too_big(data, max_bytes=MAX_BYTES):
    if len(data) > max_bytes:
        raise Refused(f"This photo is larger than {max_bytes // 2 ** 20} MB.")


def decode(data, max_bytes=MAX_BYTES):
    too_big(data, max_bytes)
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as e:  # noqa: BLE001 - any decode failure is a refusal
        raise Refused("This is not a readable photo; use a JPEG, PNG or WebP photo.") from e
    if getattr(im, "n_frames", 1) > 1 and im.format not in STILL_MULTIFRAME:
        raise Refused("Animated images can't be used; use a still photo.")
    return im


def clean_rgb(im):
    """Pixels only: orientation applied, RGB, a fresh image object carrying no metadata at all."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    out = Image.new("RGB", im.size)
    out.paste(im)
    out.info.clear()
    return out


def normalise(data, max_bytes=MAX_BYTES):
    """Bytes of an uploaded photo -> (jpeg bytes, (w, h)). Raises Refused on anything that is not a still image."""
    im = clean_rgb(decode(data, max_bytes))
    w, h = fit_cap(*im.size)
    if (w, h) != im.size:
        im = im.resize((w, h), Image.LANCZOS)
        im.info.clear()
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)   # no exif / xmp / comment / icc arguments
    return buf.getvalue(), (w, h)


def trim_border(im, tol=12):
    """Crop a uniform border (letterbox / padding / screenshot frame) away; the image itself if there is none."""
    bg = Image.new(im.mode, im.size, im.getpixel((0, 0)))
    diff = ImageChops.difference(im, bg).convert("L").point(lambda v: 255 if v > tol else 0)
    box = diff.getbbox()
    return im.crop(box) if box and box != (0, 0) + im.size else im


def variants(data, jpg, max_bytes=MAX_BYTES):
    """PIL images whose hashes are checked: the normalised photo, its mirror, its border-trimmed crop (and mirror)
    and the original as uploaded."""
    norm = Image.open(io.BytesIO(jpg)).convert("RGB")
    trimmed = trim_border(norm)
    out = [norm, ImageOps.mirror(norm), trimmed, ImageOps.mirror(trimmed)]
    try:
        out.append(clean_rgb(decode(data, max_bytes)))
    except Refused:
        pass
    return out


class PhotoIndex:
    """dHash / pHash of every photo the demo must refuse (test split, never-used dev), computed once from the local
    photos and cached as hashes only. files_by_kind: {"test": [...], "unexposed_dev": [...]}."""

    def __init__(self, files_by_kind, cache):
        self.files = [(k, str(f)) for k in sorted(files_by_kind) for f in files_by_kind[k]]
        self.cache = Path(cache)
        self.key = hashlib.sha256((PH.PHASH_VERSION + "\n" + "\n".join(f"{k}\t{f}" for k, f in self.files))
                                  .encode()).hexdigest()
        self.dh = self.ph = self.kinds = None
        self.ready = threading.Event()
        self.error = None

    def build(self):
        try:
            if self.cache.exists():
                d = json.loads(self.cache.read_text())
                if d.get("key") == self.key:
                    self._set(d["dh"], d["ph"], d["kinds"])
                    return
            dh, ph = [], []
            for _, f in self.files:
                a, b = PH.hash_bytes(Path(f).read_bytes())
                dh.append(int(a))
                ph.append(int(b))
            kinds = [k for k, _ in self.files]
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            self.cache.write_text(json.dumps(dict(key=self.key, version=PH.PHASH_VERSION, dh=dh, ph=ph, kinds=kinds)))
            self._set(dh, ph, kinds)
        except Exception as e:  # noqa: BLE001 - reported on /api/status; uploads stay refused
            self.error = repr(e)
            self.ready.set()

    def _set(self, dh, ph, kinds):
        import numpy as np
        self.dh, self.ph = np.array(dh, dtype=np.uint64), np.array(ph, dtype=np.uint64)
        self.kinds = list(kinds)
        self.ready.set()

    def nearest(self, img):
        """(distance, kind) of the closest indexed photo under the "both hashes" rule: min over photos of
        max(dHash distance, pHash distance) (tools/data/phash.py merge rule; R21 §2b)."""
        import numpy as np
        if not self.ready.is_set() or self.error or self.dh is None:
            raise Refused("The photo check is still being prepared; try again in a minute."
                          if self.error is None else "Uploads are not available right now.")
        if len(self.dh) == 0:
            return 64, None
        buf = io.BytesIO()                 # hashed through the index's own path (hash_bytes: JPEG draft decode)
        img.convert("RGB").save(buf, format="JPEG", quality=95)
        a, b = (np.uint64(int(x)) for x in PH.hash_bytes(buf.getvalue()))
        m = np.maximum(np.bitwise_count(np.bitwise_xor(self.dh, a)), np.bitwise_count(np.bitwise_xor(self.ph, b)))
        i = int(m.argmin())
        return int(m[i]), self.kinds[i]


def check_and_store(data, test_hashes, index, dev_photos, store_dir, unexposed_dev=frozenset(), max_bytes=MAX_BYTES):
    """Validate one uploaded photo. Returns {sha256, wh, source, file}. Raises Refused for test photos, never-used
    dev photos (exact or near copies), photos over max_bytes and anything that is not a still photo."""
    raw_sha = hashlib.sha256(data).hexdigest()
    if raw_sha in test_hashes:
        raise Refused(REFUSE["test"])
    if raw_sha in unexposed_dev:
        raise Refused(REFUSE["unexposed_dev"])
    too_big(data, max_bytes)
    if raw_sha in dev_photos:
        ph = dev_photos[raw_sha]
        return dict(sha256=raw_sha, wh=list(ph["wh"]), source="dev", file=ph["file"])
    jpg, wh = normalise(data, max_bytes)     # validates the photo first: anything unreadable is a Refused, per photo
    best = min((index.nearest(im) for im in variants(data, jpg, max_bytes)), key=lambda x: x[0])
    if best[0] <= MAX_DISTANCE:              # a near copy (both hashes within MAX_DISTANCE bits) of a refused photo
        raise Refused(REFUSE[best[1]])
    sha = hashlib.sha256(jpg).hexdigest()
    if sha in test_hashes or sha in unexposed_dev:   # a re-encoded copy can never equal a census file; checked anyway
        raise Refused(REFUSE["test"] if sha in test_hashes else REFUSE["unexposed_dev"])
    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    f = store_dir / f"{sha}.jpg"
    if not f.exists():
        f.write_bytes(jpg)
    return dict(sha256=sha, wh=list(wh), source="upload", file=str(f))
