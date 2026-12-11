"use strict";
// ShowMe-Bench demo page. Every piece of text from a model, a file or the server is set with textContent (never
// innerHTML), so model output cannot inject markup. config.js (loaded first) sets window.SHOWME_API (the live
// server's URL, "" for this page's own server) and window.SHOWME_STATIC (true on the static export). A static export
// made with --saved also holds saved/ (the example runs and their photos): while the live demo is offline, the page
// still opens those from there.

const $ = (q, el = document) => el.querySelector(q);
const $$ = (q, el = document) => Array.from(el.querySelectorAll(q));
const SVGNS = "http://www.w3.org/2000/svg";
const API_BASE = (typeof window.SHOWME_API === "string" ? window.SHOWME_API : "").replace(/\/+$/, "");
const STATIC_SITE = window.SHOWME_STATIC === true;
const OFFLINE_MSG = "The live demo is offline right now.";
const SAVED_DIR = "saved/";
const SAVED_LINE = "The live demo is offline right now. The saved runs still open.";
const apiUrl = (path) => API_BASE + path;
const photoUrl = (sha) => (S.saved && S.saved.photos.has(sha) ? `${SAVED_DIR}photos/${sha}.jpg` : apiUrl(`/photo/${sha}`));
const PALETTE = { qwen3vl8b: "#e11d48", qwen3vl4b: "#2563eb", migician: "#ea580c", internvl35_8b: "#9333ea",
  qwen2vl7b: "#a16207", claude_sonnet55: "#0891b2", claude_opus55: "#111827", fake_json: "#64748b",
  fake_native: "#6b7280" };
const REF = "#16a34a";
const WHERE = { mac: "This Mac", colab: "GPU worker", api: "Anthropic API", fake: "Stand-in" };
const SHORT = { correct: "Correct", correct_abstain: "Correctly said no", wrong_box: "Right photo, box off",
  abstain_wrong_kind: "Said no, wrong reason", wrong_photo: "Wrong photo",
  false_abstention: "Said no, but a photo shows it", unsupported_box: "Boxed it, but no photo shows it clearly",
  invalid: "Invalid output", no_answer: "No answer" };
const TONE = { correct: "good", correct_abstain: "good", wrong_box: "mid", abstain_wrong_kind: "mid" };
const GRADER = "Claude Opus 5.5";
const HELP_GOLD = "From our labels for the example set (not the test set)";
const HELP_CRITIC = "Labelled by Claude Opus 5.5, which is also a contestant here.";
const COULD_NOT_RUN = "Could not run this model.";
// The three answer types, named the same way everywhere on the page (intro line, right answer, each answer).
const ANSWER = { FOUND: "show", ANSWERABLE: "show", NOT_VISIBLE: "nv", INSUFFICIENT_DETAIL: "insuf" };
const ANSWER_TYPES = {
  show: { label: "Show it", icon: "box", help: "Pick the photo that shows the detail and draw a box around it." },
  nv: { label: "Not visible", icon: "eyeOff", help: "No photo shows that part of the product." },
  insuf: { label: "Insufficient detail", icon: "search",
    help: "The part is visible, but no photo shows the detail fully or closely enough." } };
const STATE = { SUFFICIENT: "Shows it", VISIBLE_INSUFFICIENT: "Not clear enough", ABSENT: "Not in photo" };
const ICONS = {
  info: [["circle", { cx: 12, cy: 12, r: 10 }], ["line", { x1: 12, y1: 16, x2: 12, y2: 12 }], ["line", { x1: 12, y1: 8, x2: 12.01, y2: 8 }]],
  present: [["path", { d: "M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3" }]],
  eye: [["path", { d: "M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" }], ["circle", { cx: 12, cy: 12, r: 3 }]],
  eyeOff: [["path", { d: "M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24" }], ["line", { x1: 1, y1: 1, x2: 23, y2: 23 }]],
  upload: [["path", { d: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" }], ["polyline", { points: "17 8 12 3 7 8" }], ["line", { x1: 12, y1: 3, x2: 12, y2: 15 }]],
  x: [["line", { x1: 18, y1: 6, x2: 6, y2: 18 }], ["line", { x1: 6, y1: 6, x2: 18, y2: 18 }]],
  award: [["circle", { cx: 12, cy: 8, r: 6 }], ["polyline", { points: "8.21 13.89 7 23 12 20 17 23 15.79 13.88" }]],
  box: [["rect", { x: 4, y: 4, width: 16, height: 16, rx: 2 }]],
  search: [["circle", { cx: 11, cy: 11, r: 7 }], ["line", { x1: 21, y1: 21, x2: 16.65, y2: 16.65 }]],
};

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return el;
}
function s(tag, attrs) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}
function icon(name) {
  const svg = s("svg", { viewBox: "0 0 24 24", class: "i", "aria-hidden": "true" });
  for (const [t, a] of ICONS[name]) svg.append(s(t, a));
  return svg;
}
function photo(sha, alt) {          // photos come from the live server (cross-origin on the static site: CORS mode)
  return h("img", { src: photoUrl(sha), alt: alt || "", crossorigin: "anonymous" });
}
function swatch(cls, col) { const e = h("span", { class: cls }); e.style.background = col; return e; }
function answerTag(status) {          // FOUND / ANSWERABLE / NOT_VISIBLE / INSUFFICIENT_DETAIL -> labelled badge
  const k = ANSWER[status], t = ANSWER_TYPES[k];
  return h("span", { class: `atag ${k}`, title: t.help }, icon(t.icon), t.label);
}
async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", body: JSON.stringify(body),
    headers: { "Content-Type": "application/json", "X-ShowMe-Demo": "1" } };
  let r;
  try { r = await fetch(apiUrl(path), opt); } catch (e) { throw new Error("Could not reach the demo server."); }
  const j = await r.json().catch(() => ({}));
  if (r.status === 503) { setLive(false); throw new Error(j.error || OFFLINE_MSG); }
  if (!r.ok) throw new Error(j.error || (r.status >= 500 ? COULD_NOT_RUN : "This request was refused."));
  return j;
}
const money = (x) => `$${(x || 0).toFixed(2)}`;
const colour = (k) => PALETTE[k] || "#6b7280";
const cap = (t) => t.charAt(0).toUpperCase() + t.slice(1).toLowerCase();
const NAMES = { Graphic_Tees: "Graphic Tees" };      // category folders whose "_" is not an "and"
const kind = (cat) => { const k = (cat || "").split("/")[1] || "Product"; return NAMES[k] || k.replace(/_/g, " & "); };
const gender = (cat) => cap((cat || "").split("/")[0] || "");
const plural = (ks) => (ks.length === 1 ? `Image ${ks[0]}` : `Images ${ks.slice(0, -1).join(", ")} and ${ks[ks.length - 1]}`);
const words = (t) => String(t || "").split(/\s+/).filter(Boolean).join(" ");
const PERCENT = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 0 });
const nphotos = (k) => `${k} photo${k === 1 ? "" : "s"}`;

const S = { status: null, live: null, loaded: false, fails: 0, examples: [], example: null, product: null, gallery: [],
  hidden: new Set(), uploads: [], picked: null, seen: new Set(), run: null, poll: null, estimate: null,
  est_timer: null, muted: new Set(), saved: null, offlineLine: "", emptyTitle: "" };

// ------------------------------------------------------------------------------------------- saved runs on the static site
async function loadSaved() {          // never throws: with no saved/ the page only says the live demo is offline
  if (!STATIC_SITE) return;
  try {
    const r = await fetch(`${SAVED_DIR}index.json`, { cache: "no-cache" });
    if (!r.ok) return;
    const j = await r.json();
    const photos = new Set();
    for (const p of Object.values(j.products || {})) for (const x of p.photos || []) photos.add(x.sha256);
    if (Array.isArray(j.runs) && j.runs.length) S.saved = { runs: j.runs, examples: j.examples || [], products: j.products || {}, photos };
  } catch (e) { /* no saved runs */ }
}
const fromSaved = () => !S.live && !!S.saved;
async function getProduct(id) {
  if (!fromSaved()) return api(`/api/product?id=${encodeURIComponent(id)}`);
  const p = S.saved.products[id];
  if (!p) throw new Error("This product is not in the saved runs.");
  return p;
}
async function getRun(id) {
  if (!fromSaved()) return api(`/api/run?id=${encodeURIComponent(id)}`);
  let r;
  try { r = await fetch(`${SAVED_DIR}run/${encodeURIComponent(id)}.json`); } catch (e) { r = null; }
  if (!r || !r.ok) throw new Error("This saved run could not be loaded.");
  return r.json();
}
async function getRuns() {
  if (fromSaved()) return S.saved.runs;
  const ids = mine();
  return (await api(`/api/runs${ids.length ? `?mine=${encodeURIComponent(ids.join(","))}` : ""}`)).runs;
}
function showTab(tab) {
  $$(".seg button").forEach((x) => x.classList.toggle("on", x.dataset.tab === tab));
  $$(".panel").forEach((p) => p.classList.toggle("hidden", p.dataset.panel !== tab));
}

// ------------------------------------------------------------------------------------------- own runs (public Saved)
const MINE_KEY = "showme-own-runs";
function mine() {
  try { return JSON.parse(localStorage.getItem(MINE_KEY) || "[]").filter((x) => typeof x === "string").slice(0, 50); }
  catch (e) { return []; }
}
function rememberRun(id) {
  try { localStorage.setItem(MINE_KEY, JSON.stringify([id, ...mine().filter((x) => x !== id)].slice(0, 50))); }
  catch (e) { /* storage off: the run still opens now */ }
}

// ------------------------------------------------------------------------------------------- live or offline
function setLive(on) {
  if (S.live === on) return;
  const was = S.live;
  S.live = on;
  const saved = !on && !!S.saved;       // offline, but the static site holds saved runs: show those
  document.body.classList.toggle("offline", !on && !saved);
  document.body.classList.toggle("saved-only", saved);
  $("#offline").classList.toggle("hidden", on);
  $("#offline").textContent = saved ? SAVED_LINE : S.offlineLine;
  $("#request").readOnly = saved;
  $("#empty h1").textContent = saved ? "Pick a saved run" : S.emptyTitle;
  if (!on) {
    clearTimeout(S.poll);
    $("#status-pop").classList.add("hidden");
    if (saved) {
      S.examples = S.saved.examples;
      showTab("runs");
      loadRuns().catch(() => {});
    }
  } else if (!S.loaded) {
    S.loaded = true;
    loadExamples().then(loadRuns).catch(() => { S.loaded = false; });
  } else if (was === false) {
    loadRuns().catch(() => {});
  }
}

// ------------------------------------------------------------------------------------------- status
async function refreshStatus() {
  if (STATIC_SITE && !API_BASE) { setLive(false); return; }
  let st;
  try { st = await api("/api/status"); } catch (e) {
    S.fails += 1;                     // one lost poll through a tunnel is not "offline"; two in a row are
    if (S.fails >= 2 || !S.live) setLive(false);
    return;
  }
  S.fails = 0;
  if (!st || st.live === false || !st.models) { setLive(false); return; }
  S.status = st;
  setLive(true);
  const ready = st.models.filter((m) => m.available && m.host !== "fake").length;
  const btn = $("#status-btn");
  btn.classList.toggle("ok", ready > 0);
  btn.classList.toggle("warn", ready === 0);
  $("#status-text").textContent = `${ready} model${ready === 1 ? "" : "s"} ready`;
  $("#status-models").replaceChildren(...st.models.map((m) => h("li", { class: m.available ? "" : "off", title: m.why },
    swatch("sw", colour(m.key)), h("span", { text: m.display }),
    h("span", { class: "where", text: m.available ? WHERE[m.host] || "" : m.why || "Offline" }))));
  const sp = st.spend;
  $("#spend-row").textContent = st.critic.available
    ? `Claude spend in this demo: ${money(sp.demo_settled_usd + sp.demo_open_usd)} of ${money(sp.demo_cap_usd)}`
    : "Claude models need API access.";
  $("#colab-form").classList.toggle("hidden", !(st.colab && st.colab.form));
  $("#critic").disabled = !st.critic.available;
  if (!st.critic.available) $("#critic").checked = false;
  $("#about-fine").textContent = st.gold_stamp || "";
  const chk = $("#upload-check"), uc = st.upload_check || {};
  chk.textContent = uc.ready ? "" : uc.failed ? "Uploads are not available right now." : "Preparing the photo check…";
  chk.classList.toggle("hidden", !!uc.ready);
  const lim = st.limits || {};
  if (lim.photos) $("#drop-limits").textContent = `Up to ${lim.photos} photos of one product` +
    (st.public && lim.photo_mb ? `, ${lim.photo_mb} MB each` : "");
  renderModels();
}

const DEFAULT_ON = new Set(["qwen3vl8b", "claude_opus55", "claude_sonnet55"]);
function renderModels() {
  const list = $("#model-list");
  const avail = S.status.models.filter((m) => m.available);
  if (!S.picked) S.picked = new Set();
  // Start with the fast set only: one open model kept loaded on the GPU plus the two Claude models. On a GPU that holds
  // one 8B model at a time, every other open model in a run swaps it out (about a minute each), so the rest start off;
  // anyone can still add them. With no GPU worker the first available open model (the Mac's) starts on instead.
  const openAvail = avail.filter((m) => m.host !== "api" && m.host !== "fake");
  const fallback = openAvail.some((m) => DEFAULT_ON.has(m.key)) ? null : (openAvail[0] || {}).key;
  for (const m of avail) if (!S.seen.has(m.key)) {
    S.seen.add(m.key);
    if (DEFAULT_ON.has(m.key) || m.key === fallback || m.host === "fake") S.picked.add(m.key);
  }
  const offline = S.status.models.filter((m) => !m.available && m.host !== "fake").length;
  list.replaceChildren(...avail.map((m) => h("button", { type: "button", class: "pill",
    "aria-pressed": S.picked.has(m.key) ? "true" : "false", title: `${m.display} · ${WHERE[m.host] || ""}`,
    onclick: () => { if (S.picked.has(m.key)) S.picked.delete(m.key); else S.picked.add(m.key); renderModels(); scheduleEstimate(); } },
  swatch("sw", colour(m.key)), m.display)),
  ...(offline ? [h("button", { type: "button", class: "pill ghost", title: "Models that are offline right now",
    onclick: (e) => { e.stopPropagation(); $("#status-btn").click(); }, text: `+${offline} offline` })] : []));
}
const selectedModels = () => (S.status ? S.status.models.filter((m) => m.available && S.picked && S.picked.has(m.key)).map((m) => m.key) : []);

// ------------------------------------------------------------------------------------------- curated examples
async function loadExamples() {
  const r = await api("/api/examples");
  S.examples = r.examples;
  renderExamples();
}
function renderExamples() {
  const ul = $("#example-list");
  ul.replaceChildren(...S.examples.map((x) => h("li", {
    tabindex: "0", role: "button", class: S.example && S.example.n === x.n ? "sel" : "", onclick: () => selectExample(x),
    onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectExample(x); } } },
  photo(x.cover),
  h("div", {}, h("div", { class: "t", text: `Example ${x.n}` }), h("div", { class: "s req", text: x.request })),
  h("span"))));
  if (!S.examples.length) ul.append(h("li", { class: "empty-row", text: "No examples loaded." }));
}
async function selectExample(x) {
  try {
    await selectProduct(x.product_id, { hidden: x.hidden, noun: x.noun });
  } catch (e) { showError(e.message); return; }
  S.example = x;
  $("#result-card").classList.add("hidden");
  setRequest(x.request, x.scope);
  renderGallery();
  renderExamples();
}
async function selectProduct(id, keep) {
  const p = await getProduct(id);
  S.product = p;
  S.example = null;
  S.gallery = p.photos.map((x) => ({ sha256: x.sha256, wh: x.wh }));
  S.hidden = new Set(keep ? keep.hidden : []);
  $("#noun").value = keep ? keep.noun : p.noun;
  if (!keep) { $("#request").value = ""; $("#result-card").classList.add("hidden"); }
  showWorkspace(kind(p.category));
  renderGallery();
  scheduleEstimate();
}
function setRequest(text, scope) {
  $("#request").value = text;
  $("#scope").value = scope;
  scheduleEstimate();
}
function showWorkspace(name) {
  $("#empty").classList.add("hidden");
  $("#workspace").classList.remove("hidden");
  $("#gallery-title").textContent = name;
}
function gallerySub() {        // how many photos, and why any are hidden (from the example's own data only)
  const k = S.hidden.size, ex = S.example;
  const base = S.product ? `${gender(S.product.category)} · ${nphotos(S.gallery.length)}`
    : `${nphotos(S.gallery.length)} · metadata removed`;
  if (!k) return base;
  const same = ex && ex.hidden.length === k && ex.hidden.every((x) => S.hidden.has(x));
  if (same && ex.target) return `${base} · ${k} hidden (they show the ${ex.target})${S.live ? "; unhide them and run again" : ""}`;
  return `${base} · ${k} hidden`;
}

// ------------------------------------------------------------------------------------------- gallery
function usedPhotos() { return S.gallery.filter((p) => !S.hidden.has(p.sha256)); }
function renderGallery() {
  let k = 0;
  $("#gallery-sub").textContent = gallerySub();
  $("#gallery").replaceChildren(...S.gallery.map((p) => {
    const off = S.hidden.has(p.sha256);
    if (!off) k += 1;
    return h("div", { class: "ph" + (off ? " off" : "") },
      photo(p.sha256, off ? "Hidden photo" : `Image ${k}`),
      h("span", { class: "tag", text: off ? "Hidden" : `Image ${k}` }),
      h("button", { type: "button", class: "eye", "aria-pressed": off ? "true" : "false",
        "aria-label": off ? "Use this photo" : "Hide this photo", title: off ? "Use this photo" : "Hide this photo",
        onclick: () => { if (off) S.hidden.delete(p.sha256); else S.hidden.add(p.sha256); renderGallery(); scheduleEstimate(); } },
      icon(off ? "eyeOff" : "eye")));
  }));
}

// ------------------------------------------------------------------------------------------- upload
async function handleFiles(files) {
  const msgs = $("#upload-msgs");
  const lim = (S.status && S.status.limits) || { photos: 8, photo_mb: 10 };
  const all = [...files], picked = all.slice(0, lim.photos);
  msgs.replaceChildren(h("li", {}, h("span", { class: "spinner" }), " Checking photos…"));
  const photos = [], early = [];
  for (const f of picked) {
    if (lim.photo_mb && f.size > lim.photo_mb * 1048576) {
      early.push(h("li", { class: "bad", text: `✗ ${f.name}: This photo is larger than ${lim.photo_mb} MB.` }));
      continue;
    }
    const data = await new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => res(String(r.result).split(",", 2)[1] || "");
      r.onerror = rej;
      r.readAsDataURL(f);
    });
    photos.push({ name: f.name, data_b64: data });
  }
  msgs.replaceChildren(...early);
  if (all.length > picked.length) msgs.prepend(h("li", { class: "note-row", text: `Only the first ${lim.photos} photos were used.` }));
  S.uploads = [];
  for (const ph of photos) {           // one photo per request: large phone photos never hit the request size cap
    try {
      const r = await api("/api/upload", { photos: [ph] });
      for (const p of r.photos) { S.uploads.push(p); msgs.append(h("li", { class: "ok", text: `✓ ${p.name}` })); }
      for (const p of r.refused) msgs.append(h("li", { class: "bad", text: `✗ ${p.name}: ${p.reason}` }));
    } catch (e) {
      msgs.append(h("li", { class: "bad", text: `✗ ${ph.name}: ${e.message}` }));
    }
  }
  $("#use-uploads").classList.toggle("hidden", !S.uploads.length);
}
function useUploads(keep) {
  S.product = null;
  S.example = null;
  S.gallery = (keep ? keep.photos : S.uploads).map((p) => ({ sha256: p.sha256, wh: p.wh }));
  S.hidden = new Set(keep ? keep.hidden : []);
  $("#noun").value = keep ? keep.noun : ($("#noun").value || "the product");
  if (!keep) $("#result-card").classList.add("hidden");
  showWorkspace("Your photos");
  renderGallery();
  renderExamples();
  scheduleEstimate();
}

// ------------------------------------------------------------------------------------------- estimate + run
function formBody() {
  return { product_id: S.product ? S.product.id : null,
    photos: usedPhotos().map((p) => p.sha256), hidden: [...S.hidden], noun: $("#noun").value.trim(),
    request: words($("#request").value), scope: $("#scope").value, models: selectedModels(),
    critic: $("#critic").checked };
}
function scheduleEstimate() {
  clearTimeout(S.est_timer);
  S.est_timer = setTimeout(estimate, 250);
}
async function estimate() {
  if (!S.live || !S.status) return;
  const b = formBody(), btn = $("#run-btn"), note = $("#cost-line");
  S.estimate = null;
  btn.disabled = true;
  btn.textContent = "Run";
  $("#ask-error").classList.add("hidden");
  if (!b.photos.length || !b.request || !b.models.length) {
    const any = S.status && S.status.models.some((m) => m.available);
    note.textContent = !b.photos.length ? "All photos are hidden." : !b.request ? "" :
      any ? "Choose at least one model." : "No model is available yet: see the status menu at the top right.";
    return;
  }
  try {
    const e = await api("/api/estimate", b);
    S.estimate = e;
    const graded = e.gold ? "★ Graded against the right answer"
      : e.critic ? `Graded with ${GRADER}'s blind labels`
        : S.product && S.example ? "Not graded: right answers exist only for the example wording."
          : "Not graded: no right answer for this request";
    note.textContent = [graded, e.worst_usd > 0 ? `Claude calls up to ${money(e.worst_usd_rounded)}` : null]
      .filter(Boolean).join(" · ");
    btn.disabled = !!(S.run && S.run.status === "running");
    if (e.worst_usd > 0) btn.textContent = `Run · ${money(e.worst_usd_rounded)}`;
  } catch (err) {
    note.textContent = "";
    showError(err.message);
  }
}
function showError(msg) {
  const el = $("#ask-error");
  el.textContent = msg;
  el.classList.remove("hidden");
}
async function run() {
  if (!S.estimate || $("#run-btn").disabled) return;
  const b = formBody();
  b.confirm_usd = S.estimate.worst_usd;
  $("#run-btn").disabled = true;
  try {
    const r = await api("/api/run", b);
    rememberRun(r.id);
    S.run = null;
    await pollRun(r.id);
    $("#result-card").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    showError(e.message);
    $("#run-btn").disabled = false;
  }
}
async function pollRun(id) {
  clearTimeout(S.poll);
  try {
    S.run = await api(`/api/run?id=${encodeURIComponent(id)}`);
  } catch (e) { showError(e.message); return; }
  renderRun(S.run);
  if (S.run.status === "running") S.poll = setTimeout(() => pollRun(id), 1200);
  else { await refreshStatus(); loadRuns(); scheduleEstimate(); }
}

// ------------------------------------------------------------------------------------------- results
function said(c) {
  const p = c.parsed || {};
  if (c.status === "error") return h("div", { class: "said", text: COULD_NOT_RUN });
  if (p.status === "INVALID") return h("div", { class: "said", text: "Answer not in the required format" });
  if (!ANSWER[p.status]) return h("div", { class: "said" });
  return h("div", { class: "said" }, h("span", { class: "said-k", text: "Answer" }), answerTag(p.status),
    p.status === "FOUND" ? h("span", { text: ` Image ${p.image}` }) : null);
}
function renderRun(r) {
  try { drawRun(r); } catch (e) {
    $("#result-card").classList.remove("hidden");
    $("#summary").replaceChildren(h("p", { class: "error", text: "Could not show this run." }));
  }
}
function drawRun(r) {
  $("#result-card").classList.remove("hidden");
  const inp = r.input, keys = Object.keys(r.contestants), ref = r.reference, running = r.status === "running";
  const showRef = !!(ref && ref.set_label === "ANSWERABLE");     // a right-answer box exists only for "Show it"
  // summary
  const right = h("div", { class: "stat" }, h("h3", { text: "Right answer" }));
  if (ref && ref.set_label) {
    const ok = inp.photos.map((p, i) => [i + 1, ref.photos[p.sha256]]).filter(([, x]) => x && x.state === "SUFFICIENT").map(([k]) => k);
    right.append(h("div", { class: "big" }, answerTag(ref.set_label), showRef ? h("span", {
      class: "light", text: ` ${ok.length > 1 && ok.length === inp.photos.length ? "any photo" : plural(ok)}` }) : null));
    right.title = ref.kind === "gold" ? HELP_GOLD : HELP_CRITIC;
  } else {
    right.append(h("div", { class: "big light" }, running ? h("span", { class: "spinner" }) : null,
      running ? (r.critic && r.critic.enabled ? ` ${GRADER} is labelling the photos` : " Waiting for answers") :
        h("span", { class: "light", text: "Not graded" })));
  }
  const winner = h("div", { class: "stat" + (r.best_is_correct ? " win" : "") }, h("h3", { text: "Best model" }));
  if (running) winner.append(h("div", { class: "big light" }, h("span", { class: "spinner" }), " Running"));
  else if (r.best && r.best.length && r.best_is_correct) winner.append(h("div", { class: "big" }, icon("award"), " ",
    r.best.map((k) => r.contestants[k].display).join(", ")));
  else winner.append(h("div", { class: "big light", text: ref ? "No model got it right" : "—" }));
  $("#summary").replaceChildren(right, winner);
  const crit = r.critic || {};
  $("#overall").textContent = r.overall || (crit.status === "failed" ? crit.error || "" : r.error || "");
  // one row of toggle chips: the right-answer box (only when the right answer is "Show it") and each model's box
  const boxed = keys.filter((k) => (r.contestants[k].parsed || {}).status === "FOUND");
  const chips = [];
  if (showRef) chips.push(legendBtn("ref", "Right answer", REF, true));
  for (const k of boxed) chips.push(legendBtn(k, r.contestants[k].display, colour(k)));
  $("#legend").replaceChildren(...chips);
  // photos
  $("#result-photos").replaceChildren(...inp.photos.map((p, i) => {
    const k = i + 1, [w, hh] = p.wh, sw = Math.max(2, Math.round(Math.max(w, hh) / 170));
    const svg = s("svg", { viewBox: `0 0 ${w} ${hh}`, preserveAspectRatio: "none", class: "ov", "aria-hidden": "true" });
    const rp = ref && ref.photos[p.sha256];
    if (showRef && rp && rp.state === "SUFFICIENT" && !S.muted.has("ref")) for (const b of rp.boxes || [])
      svg.append(s("rect", { x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1], fill: "none", stroke: REF,
        "stroke-width": sw, "stroke-dasharray": `${sw * 3} ${sw * 2}` }));
    const chose = [];
    for (const key of keys) {
      const pr = r.contestants[key].parsed;
      if (!pr || pr.status !== "FOUND" || pr.image !== k) continue;
      chose.push(r.contestants[key].display);
      if (S.muted.has(key)) continue;
      const b = pr.box_px;
      svg.append(s("rect", { x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1], fill: "none", stroke: colour(key),
        "stroke-width": sw, rx: sw }));
    }
    const state = rp && rp.state;
    return h("div", { class: "rph", title: [rp && rp.why, chose.length ? `Picked by ${chose.join(", ")}` : null].filter(Boolean).join(" · ") || null },
      photo(p.sha256, `Image ${k}`), svg,
      h("div", { class: "foot" }, state ? h("span", { class: `sdot ${state}` }) : null,
        state ? `Image ${k} · ${STATE[state]}` : `Image ${k}`));
  }));
  // answers
  const order = keys.slice().sort((a, b) => ((r.contestants[b].verdict || {}).rank ?? -9) - ((r.contestants[a].verdict || {}).rank ?? -9));
  $("#answers").replaceChildren(...order.map((k) => {
    const c = r.contestants[k], v = c.verdict, won = r.best_is_correct && (r.best || []).includes(k);
    const busy = c.status === "running" || c.status === "queued";
    const head = h("div", { class: "ans-head" }, swatch("sw", colour(k)), h("b", { text: c.display }),
      won ? icon("award") : null, h("span", { class: "where", text: WHERE[c.host] || "" }));
    if (busy) return h("div", { class: "ans" }, head, h("div", { class: "skel" }), h("div", { class: "skel short" }));
    let pill = null;
    if (v) {
      const extra = v.code === "wrong_box" && v.iou != null ? ` · ${PERCENT.format(v.iou)} overlap` : "";
      pill = h("span", { class: `v ${TONE[v.code] || (v.code === "no_answer" ? "none" : "bad")}`, title: v.label,
        text: (SHORT[v.code] || v.code) + extra });
    }
    const meta = [c.latency_s != null ? `${c.latency_s} s` : null, c.meta && c.meta.cost_usd ? money(c.meta.cost_usd) : null,
      c.meta && c.meta.runtime ? c.meta.runtime : null].filter(Boolean).join(" · ");
    const raw = c.status === "error" ? "" : c.raw || "";
    return h("div", { class: "ans" + (won ? " win" : "") }, head, said(c), pill,
      c.comment ? h("p", { class: "comment", text: c.comment }) : null,
      raw || meta ? h("details", {}, h("summary", { text: "Details" }), raw ? h("pre", { text: raw }) : null,
        meta ? h("div", { text: meta }) : null) : null);
  }));
}
function legendBtn(key, label, col, dashed) {
  const off = S.muted.has(key);
  return h("button", { type: "button", class: "chip" + (off ? " muted" : ""), "aria-pressed": off ? "false" : "true",
    title: off ? `Show the ${label} box` : `Hide the ${label} box`,
    onclick: () => { if (S.muted.has(key)) S.muted.delete(key); else S.muted.add(key); if (S.run) renderRun(S.run); } },
  dashed ? h("span", { class: "sw dashed" }) : swatch("sw", col), label);
}

// ------------------------------------------------------------------------------------------- intro line
function renderIntro() {
  const tags = ["show", "nv", "insuf"].map((k) => h("span", { class: `atag ${k}`, title: ANSWER_TYPES[k].help },
    icon(ANSWER_TYPES[k].icon), ANSWER_TYPES[k].label));
  $("#answer-types").replaceChildren(tags[0], ", ", tags[1], " or ", tags[2], ".");
}

// ------------------------------------------------------------------------------------------- saved runs
async function loadRuns() {
  const runs = await getRuns();
  const ul = $("#run-list");
  ul.replaceChildren(...runs.map((x) => h("li", { tabindex: "0", role: "button", onclick: () => openRun(x.id),
    onkeydown: (e) => { if (e.key === "Enter") openRun(x.id); } },
  photo(x.cover),
  h("div", {}, h("div", { class: "t", text: x.request }),
    h("div", { class: "s", text: [x.status === "running" ? "Running…" : x.best.length && x.best_is_correct ? `Best: ${x.best.join(", ")}` : "No model right",
      x.models ? `${x.models.length} model${x.models.length === 1 ? "" : "s"}` : null].filter(Boolean).join(" · ") })),
  h("span"))));
  if (!runs.length) ul.append(h("li", { class: "empty-row", text: "Runs you make appear here." }));
}
async function openRun(id) {
  clearTimeout(S.poll);
  let r;
  try { r = await getRun(id); } catch (e) { showError(e.message); return; }
  const inp = r.input;
  if (inp.product_id) await selectProduct(inp.product_id, { hidden: inp.hidden || [], noun: inp.noun });
  else useUploads({ photos: inp.photos.concat((inp.hidden || []).map((sha) => ({ sha256: sha, wh: [1, 1] }))), hidden: inp.hidden || [], noun: inp.noun });
  S.example = (inp.product_id && S.examples.find((x) => x.product_id === inp.product_id)) || null;
  renderGallery();
  renderExamples();
  $("#request").value = inp.request;
  $("#scope").value = inp.scope;
  S.run = r;
  renderRun(r);
  if (r.status === "running") pollRun(r.id);
  scheduleEstimate();
  $("#result-card").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ------------------------------------------------------------------------------------------- wiring
function init() {
  $("#about-btn").append(icon("info"));
  $("#present-btn").append(icon("present"));
  $(".drop-icon").append(icon("upload"));
  $("#about .close").append(icon("x"));
  renderIntro();
  $$(".seg button").forEach((b) => b.addEventListener("click", () => {
    showTab(b.dataset.tab);
    if (b.dataset.tab === "runs" && (S.live || S.saved)) loadRuns().catch(() => {});
  }));
  for (const id of ["#noun", "#request", "#scope"]) $(id).addEventListener("input", scheduleEstimate);
  $("#critic").addEventListener("change", scheduleEstimate);
  $("#request").addEventListener("keydown", (e) => {      // Enter runs; Shift+Enter adds a new line
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); run(); }
  });
  $("#run-btn").addEventListener("click", run);
  $("#present-btn").addEventListener("click", (e) => {
    const on = document.body.classList.toggle("present");
    e.currentTarget.setAttribute("aria-pressed", String(on));
    e.currentTarget.title = on ? "Exit presentation mode" : "Presentation mode";
  });
  document.addEventListener("keydown", (e) => {        // Escape closes the status menu and any open menu
    if (e.key !== "Escape") return;
    $("#status-pop").classList.add("hidden");
    $("#status-btn").setAttribute("aria-expanded", "false");
    for (const d of $$("details.menu[open]")) d.open = false;
  });
  $("#about-btn").addEventListener("click", () => $("#about").showModal());
  const pop = $("#status-pop"), sbtn = $("#status-btn");
  sbtn.addEventListener("click", (e) => { e.stopPropagation(); const open = pop.classList.toggle("hidden"); sbtn.setAttribute("aria-expanded", String(!open)); });
  document.addEventListener("click", (e) => {
    if (!pop.contains(e.target)) { pop.classList.add("hidden"); sbtn.setAttribute("aria-expanded", "false"); }
    for (const d of $$("details.menu[open]")) if (!d.contains(e.target)) d.open = false;
  });
  $("#file-input").addEventListener("change", (e) => handleFiles(e.target.files));
  const drop = $("#drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); handleFiles(e.dataTransfer.files); });
  $("#use-uploads").addEventListener("click", () => useUploads());
  $("#colab-btn").addEventListener("click", async () => {
    $("#colab-msg").textContent = "Connecting…";
    try {
      const r = await api("/api/colab", { url: $("#colab-url").value, token: $("#colab-token").value });
      $("#colab-msg").textContent = r.connected ? `Connected: ${r.models.length} models` : `Not connected: ${r.error}`;
      refreshStatus();
    } catch (e) { $("#colab-msg").textContent = e.message; }
  });
  S.offlineLine = $("#offline").textContent;
  S.emptyTitle = $("#empty h1").textContent;
  loadSaved().then(refreshStatus);
  if (!STATIC_SITE || API_BASE) setInterval(refreshStatus, 5000);
}
document.addEventListener("DOMContentLoaded", init);
