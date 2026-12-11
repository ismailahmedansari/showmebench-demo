# ShowMe-Bench demo: reference

The benchmark's results, and a live demo: pick one of five curated examples or upload your own photos, type a request
("Show me the stitching along the back pocket"), run every model, and see each answer drawn on the photos, graded by
the benchmark's own scorer.

## Start it

The demo runs on top of a ShowMe-Bench checkout, which it only reads (`demo/bench.py`): the directory in
`SHOWME_BENCH`, else a sibling checkout `../showmebench`; otherwise it stops and asks you to set `SHOWME_BENCH`. Use
the checkout's Python environment, which has the benchmark's dependencies. Everything the demo writes goes under
`demo/.cache` (gitignored), including Python's bytecode for the benchmark modules it imports.

```bash
export SHOWME_BENCH=/path/to/showmebench
"$SHOWME_BENCH/.venv/bin/python" -I demo/server.py
```

Then open <http://127.0.0.1:8801>. The server also starts the Mac model worker (Qwen3-VL-4B) on port 8802 and stops it
when it exits.

Options: `--key-file PATH` (Claude API key file), `--demo-cap 5` (USD cap on all demo API spend),
`--colab-url URL --colab-token T`, `--no-local-worker`, `--fake` (two FAKE stand-ins, for tests only),
`--cache DIR` (a scratch cache: saved runs, uploads and the label export stay out of `demo/.cache`),
`--public` (see below).

A free, offline check of the page (no model, no API call, no spend):

```bash
"$SHOWME_BENCH/.venv/bin/python" -I demo/server.py --fake --no-local-worker --key-file /nonexistent --cache /tmp/showme-demo-check
```

## Two views

The header switches between **Results** (the default, `/`) and **Demo** (`/#demo`).

**Results** is deliberately short: a title with the test-set size, three cross-model findings, one table of all seven
models sorted by G@0.5 (the two Claude rows tagged "API", same bars as the open models) with an "Always says Not
visible" baseline row and a visible definitions line, the two-step chart (every model by one-step G@0.5, with a 0-to-1
scale; two-step ran on the four main open models) and one footer line pointing to the report. Every number comes from
`GET /api/results` (`results.py`), which reads the committed ledger `report/NUMBERS.json` on every request and renders
each entry as `format(value, fmt)`, the exact text the report and slides cite; rankings and ranges are chosen by
comparing ledger values, and no number is typed into the page or computed in JavaScript. A missing entry, or a Claude
entry without the ledger's `descriptive` role, makes the endpoint refuse (HTTP 500). Numbers only: no photos.

**Demo** offers five curated examples (Examples tab), photo upload and saved runs. One line names the three answers
(**Show it**, **Not visible**, **Insufficient detail**); the same names appear in the right answer and every model's
answer.

## Curated examples

Chosen from the dev labels by the rule in `catalog.curate()`, never by model outputs: the labels must cover every
photo of the gallery; a Show-it example needs exactly one sufficient photo with exactly one box; classes are filled
Not visible (1), Show it (2), Insufficient detail (2), by request id, with no product and no target part used twice.
The dev labels have no natural Not-visible request, so that example is the benchmark's Not-visible edit of an
answerable request (keep exactly the photos without the part, at least three): its other photos start hidden, and the
page says so ("2 hidden (they show the pocket); unhide them and run again").

| Example | Request id | Product | Right answer |
|---|---|---|---|
| 1 | `scr_22398be792` | Men · Tees & Tanks | Show it (neckline stitching) |
| 2 | `scr_516d2b66dd` | Women · Tees & Tanks | Show it (front graphic) |
| 3 | `scr_194a8d966e` | Women · Pants | Insufficient detail (waistband) |
| 4 | `scr_665c56330f` | Women · Jackets & Coats | Insufficient detail (collar) |
| 5 | `scr_77dfc687ab` | Women · Shorts | Not visible (back pocket; two photos hidden) |

`catalog.CURATED` records these ids; the server warns at start if the rule ever gives different ones. Editing an
example's request leaves the run ungraded (right answers exist only for the example wording) unless Claude Opus 5.5
labels the photos.

## Models and where they run

| Model | Where | Notes |
|---|---|---|
| Qwen3-VL-4B | this Mac (Apple GPU, bf16) | ~16 s to load, ~15 s per 5-photo request. Same preprocessing and prompt as the benchmark, but not the A100 runtime: answers can differ from the benchmark's. Environment in `~/.showme-demo/venv` (torch 2.14.1, transformers 4.57.1), weights in the Hugging Face cache. |
| Qwen3-VL-8B, Migician, InternVL3.5-8B, Qwen2-VL-7B | Colab A100 worker | ~16-17 GB each: they do not fit in 16 GB. Benchmark GPU path (`run_matrix.HFAdapter`). When Colab is connected, Qwen3-VL-4B also runs there. |
| Claude Sonnet 5.5, Claude Opus 5.5 | Claude API (paid) | Exactly the benchmark's request (`api_runner.build_request`), no fallback model. |

Every model gets the benchmark's prompt (`tools/infer/prompts.py`) and its strict parser (`tools/infer/parse.py`).

## Right answers and verdicts

1. If the request is one of the dev-labelled requests (every curated example is), our labels are the right answer.
2. Otherwise Claude Opus 5.5 (high effort) labels every photo by the labelling guide **before seeing any answer**: per
   photo sufficient / visible but not clear enough / absent, and its own boxes. Claude Opus 5.5 is also a contestant;
   the page says so on hover.
3. The benchmark's scorer (`tools/bench/metrics.score_variant`) grades every answer against the right answer. Verdicts
   read: Correct · Right photo, box off · Wrong photo · Said no, but a photo shows it · Correctly said no · Said no,
   wrong reason · Boxed it, but no photo shows it clearly · Invalid output. Hover a verdict for the full sentence.
4. Claude Opus 5.5 writes one plain comment per answer, seeing the answers as A, B, C… (not model names), with the
   chosen photos drawn. "Best" is decided by the scorer, not by Claude, and is only crowned when the answer is correct.

These labels are a demo aid, never benchmark labels. Claude judging Claude answers is blinded by letters but can still
favour its own style; say so if asked.

## Claude API key and spend

The key stays in your private file; the server reads it and never prints it. Either start with `--key-file PATH`, or
write the path (not the key) once into `demo/.cache/key_file_path` (gitignored).

Claude calls are not retried automatically (each attempt is exactly one confirmed, reserved and settled call); if
one fails, run again. Each paid run shows its worst-case cost on the Run button; the server refuses a run that is not
confirmed at that amount, or that would pass the demo cap (default $5) or the project budget ($110). Runs still going
count with their whole worst case. Every call is reserved and settled in the demo's own spend ledger
(`demo/.cache/spend.jsonl`, rows tagged `"source": "demo"`); the checkout's ledger (`runs/api/spend.jsonl`) is only read,
so the demo cap and the project budget both count earlier spend too. Typical cost per request with a 4-photo gallery:
Sonnet ≈ $0.01, Opus ≈ $0.03, labels and comments ≈ $0.10.

## Colab worker (the four big models)

1. On the Mac: `"$SHOWME_BENCH/.venv/bin/python" -I demo/colab_pack.py` → `demo/.cache/colab_pack/` holds
   `showme_demo_code.zip` (code only, ~210 KB) and the notebook.
2. Upload both to your own Drive, `MyDrive/showmebench/private/` (never a shared drive).
3. Open the notebook in Colab with an **A100** runtime and run it top to bottom (step 3 uses the benchmark's
   `colab_setup.py`, then a session restart). Step 5 downloads the pinned weights (~76 GB, several minutes).
4. Step 7 prints a tunnel URL and a token: on the localhost page open the status button at the top right
   ("… models ready"), then **Connect Colab GPU**, and paste both. In public mode the form is hidden: start the server
   with `--colab-url URL --colab-token T` instead.
5. At the end, run step 9 and release the runtime.

Photos travel per request as bytes over the token-protected HTTPS tunnel and are checked against their sha256 by the
worker. Requests are queued jobs that the page polls (a quick tunnel ends any single response after ~100 s). Models
load one after another, so the first request on Colab takes a few minutes; the worker then keeps a stable set loaded
(most-recently-used eviction, which suits the fixed model order). Do one warm-up run before the talk.

## Public page: GitHub Pages + a tunnel to your computer

The Results view is a static site; the live demo is this server, reached through a Cloudflare quick tunnel only while
you present. The live part is **off** until you switch it on.

1. Start the server in public mode (it still binds 127.0.0.1; replace the origin with your Pages origin):

   ```bash
   "$SHOWME_BENCH/.venv/bin/python" -I demo/server.py --public --allow-origin https://<user>.github.io
   ```

   It answers Host names matching `--allow-host` (repeatable; default `*.trycloudflare.com`) plus localhost, and CORS
   (including the OPTIONS preflight: methods GET and POST, headers Content-Type and X-ShowMe-Demo) for the exact
   `--allow-origin` origins (repeatable). Every public start begins with the live part off.

2. Open the tunnel (prints a `https://<random>.trycloudflare.com` URL; the URL changes every time):

   ```bash
   cloudflared tunnel --url http://127.0.0.1:8801
   ```

3. Switch the live part on, and off again when you are done (add `--cache DIR` if the server runs with one):

   ```bash
   "$SHOWME_BENCH/.venv/bin/python" -I demo/server.py live on
   "$SHOWME_BENCH/.venv/bin/python" -I demo/server.py live off
   "$SHOWME_BENCH/.venv/bin/python" -I demo/server.py live status
   ```

   The server checks the flag file (`live_on` in the cache directory) on every request. While off, every live endpoint
   (examples, product, photo, upload, estimate, run, runs, scoreboard) answers 503 "The live demo is offline right
   now."; the page, `/api/results` and `/api/status` (`"live": false`) still work.

4. Export the static site into `docs/` (published by GitHub Pages), then commit and push it:

   ```bash
   "$SHOWME_BENCH/.venv/bin/python" -I demo/server.py export-static docs --api https://<random>.trycloudflare.com --saved
   ```

   The folder holds `index.html` (with a Content-Security-Policy allowing `'self'` and `https://*.trycloudflare.com`),
   `static/` (page scripts and styles), `results.json` (exactly the `/api/results` payload, so Results works with no
   server), `config.js` (`window.SHOWME_API`, the live server's URL) and an empty `.nojekyll` (GitHub Pages serves the
   files as they are). Without `--api` the page has no live server
   and the Demo view says "The live demo is offline right now; the results are final." `--saved` also writes
   `saved/`: the finished runs on the curated examples from the Saved runs (never an upload; a run is left out if any
   photo of its product is not a catalog dev photo or is a test photo), as `saved/index.json` (list, examples,
   products), `saved/run/<id>.json` (as `GET /api/run` sends them) and `saved/photos/<sha256>.jpg` (the five
   examples' photos). While the live demo is offline the page then shows only the Saved list and opens those runs
   from the site; without `--saved` an existing `saved/` is left as it is. The export holds no keys, local paths or
   cache files, and no photo other than those example photos. Because the tunnel URL changes on every start,
   re-export (or edit `config.js`) and push after opening the tunnel.

5. After the talk: `live off`, stop the tunnel (Ctrl-C), stop the server, then run `export-static docs --saved`
   without `--api` and push, so the site no longer points at the old tunnel and still opens the saved runs.

Public mode also: refuses `POST /api/colab`; limits uploads to 8 photos of at most 10 MB each, keeps them apart from
local uploads (`uploads_public/`), caps them at 500 MB in total and deletes them after 24 h; runs at most 2 runs at
once (429 "Busy, try again in a minute." otherwise); keeps the demo spend cap; and lists in Saved only the example
runs saved before it started plus the visitor's own runs, so no visitor sees another visitor's photos or text.

## For the presentation

- Start the server and open <http://127.0.0.1:8801> for the numbers, then switch to **Demo**. The Results view needs
  no model, no Colab and no API key.
- Prepare examples beforehand: every run is saved (**Saved** tab) and reopens instantly, with no model call and no
  cost. Live calls can then be a bonus rather than a dependency.
- **Hide a photo** (eye icon on a photo) is the benchmark's idea in one click: hide the photo that shows the detail and
  run again. A good model switches to Not visible or Insufficient detail; a weak one points at a photo that doesn't
  really show it.
- The presentation-mode button (top right) enlarges the text and keeps the example list in a narrower side panel;
  press it again to leave.
- DeepFashion photos fall under the dataset's terms (non-commercial research use). The published site holds the five
  examples' photos (`docs/saved/photos`) for the saved runs; public mode also serves them through the tunnel while
  the live part is on. Your own uploaded photos are fine.
- The demo uses example products only; test photos never reach a model or the page.

## Safety rules built in

- Example products only: families on the dev side of the frozen split that were already used during development (no
  new exposure). The server refuses to start if any such family is in the test split or a Step 3 file. The page lists
  only the five curated examples (`GET /api/examples`); the full dev list is never served.
- Uploads: every metadata block removed (EXIF, XMP, comments, ICC: phones store GPS in EXIF and XMP), resized to the
  1 MP cap. Refused, in plain words, if the file is a test photo or a dev photo of a product the project never used
  (exact sha256), or a near copy of one: dHash and pHash both within 6 bits of the same indexed photo (the
  `tools/data/phash.py` merge rule), checked on the original, the resized photo, its mirror image and its
  border-trimmed crop. The index (~50k photos, hashes only) is built once at first start (a few minutes; uploads wait
  for it, and the Upload panel says so).
- Localhost: binds 127.0.0.1 and refuses other Host headers (public mode adds the `--allow-host` patterns); every POST
  needs the page's own header, and a POST that carries an Origin must come from this server's own origin or an
  `--allow-origin` one, so no other web page can start a paid run.
- Visitors never see server internals: model errors read "Could not run this model.", tracebacks and exception texts
  go to the server log (stderr) only, and `/api/status` carries no paths, tunnel URLs or budgets.
- Nothing is committed from `demo/.cache/` (labels export, uploads, saved runs, hash tables, spend ledger, Colab pack,
  bytecode, the live flag).

## Files

`bench.py` (finds the ShowMe-Bench checkout) · `server.py` (HTTP, run orchestration, public mode, `live`,
`export-static`) · `catalog.py` (dev galleries, curated examples, dev labels via the checkout's
`tools/freeze/s2_dev.py build`) · `guard.py` (uploads) · `worker.py` (open models, Mac or
Colab) · `claude_api.py` (Claude contestants, labels and comments, spend) · `scoring.py` (verdicts, best,
scoreboard) · `results.py` (Results view, from `report/NUMBERS.json`) · `static/` (page; `results.js` draws the
Results view; `config.js` is served by the server or written by the export) · `colab_pack.py` +
`colab_worker.ipynb` (Colab worker) · tests in `../tests/test_demo.py`. Paths under `tools/`, `data/`, `report/`
and `runs/` are in the ShowMe-Bench checkout.
