# ShowMe-Bench demo

The website for [ShowMe-Bench](https://github.com/ismailahmedansari/showmebench), a benchmark that asks whether a
vision-language model can show a requested product detail across a gallery of photos, or say that it can't.

**Site: <https://ismailahmedansari.github.io/showmebench-demo/>**

- **Results** (the default view): the frozen test-set results of seven models, the two-step chart and the key
  findings. Every number is taken from the benchmark's number ledger, exactly as the report prints it.
- **Demo**: pick an example (or upload photos), type a request, run the models and see each answer boxed on the
  photos and graded by the benchmark's scorer. The live demo works only while its server is on; otherwise the page
  says so and still opens the saved example runs (**Saved**), and the results stay available.

## Layout

| Folder | What it holds |
|---|---|
| `docs/` | the published site (GitHub Pages): the page, its scripts, `results.json` and `saved/` (the saved example runs with their example photos) |
| `demo/` | the server, the page sources, the model worker, the Colab worker notebook ([details](demo/README.md)) |
| `tests/` | the demo's tests |

## Run it locally

You need:

- a [ShowMe-Bench](https://github.com/ismailahmedansari/showmebench) checkout with its Python environment, its frozen
  inputs and a local copy of the DeepFashion In-shop photos (`data/raw/deepfashion/img_highres` in the checkout);
- optional: an Anthropic API key file (the two Claude models, and the labels for uploaded photos), and the Colab
  worker for the four larger open models (`demo/colab_pack.py`, see [demo/README.md](demo/README.md)).

```bash
export SHOWME_BENCH=/path/to/showmebench          # or clone it next to this repository as ../showmebench
"$SHOWME_BENCH/.venv/bin/python" -I demo/server.py --key-file /path/to/key-file
```

Then open <http://127.0.0.1:8801>. The demo only reads the checkout; everything it writes (labels export, uploads,
saved runs, spend ledger) goes to `demo/.cache`, which is not committed.

Tests: `"$SHOWME_BENCH/.venv/bin/python" -I -m pytest -q tests`

## Public mode (for a presentation)

The site runs from `docs/`; the live demo is this server on your computer, reached through a temporary
Cloudflare tunnel. The live part stays off until you switch it on.

```bash
PY="$SHOWME_BENCH/.venv/bin/python"

# 1. start the server in public mode (it still listens on 127.0.0.1 only)
$PY -I demo/server.py --public --allow-origin https://ismailahmedansari.github.io

# 2. in a second terminal, open the tunnel; it prints https://<random>.trycloudflare.com
cloudflared tunnel --url http://127.0.0.1:8801

# 3. point the site at the tunnel, then commit and push docs/
$PY -I demo/server.py export-static docs --api https://<random>.trycloudflare.com --saved
git add docs && git commit -m "Point the site at the live demo" && git push

# 4. switch the live demo on
$PY -I demo/server.py live on

# 5. afterwards: switch it off, stop the tunnel and the server (Ctrl-C), and put the site back to offline
$PY -I demo/server.py live off
$PY -I demo/server.py export-static docs --saved
git add docs && git commit -m "Live demo off" && git push
```

The tunnel URL changes every time, so repeat step 3 for each session. In public mode the server answers only the
tunnel and localhost, accepts page requests only from the allowed origin, caps uploads (8 photos, 10 MB each, deleted
after 24 h), runs at most two runs at once and keeps the spending cap for Claude calls.

## Licence and photos

The code is licensed under Apache-2.0 ([LICENSE](LICENSE)). The product photos come from DeepFashion In-shop and fall
under the dataset's own terms (non-commercial research use), not this licence. The site in `docs/` holds only the 23
photos of the five curated examples (`docs/saved/photos`), so the saved example runs open without the live server; all
other photos stay in your local copy and only the live server shows them. Check the dataset's terms before you switch
the live demo on for others. Uploaded photos have their metadata removed and are never committed.
