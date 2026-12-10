"use strict";
// ShowMe-Bench: the Results view (the default view: a title, three cross-model findings, one table of all seven
// models sorted by G@0.5 with a visible definitions line, the two-step chart and one footer line). Every number comes
// from the server's /api/results or, on the static site, ./results.json (the same payload), built by
// demo/results.py from the benchmark's committed number ledger report/NUMBERS.json: each number cell carries the ledger's
// formatted text (exactly what the report prints) and its raw value, used only to size the bars and place the dots.
// No number is typed or computed here. Text is set with textContent only. Uses h, $, $$, apiUrl, STATIC_SITE from
// app.js (loaded first).

const R = { data: null, loading: false };

// ------------------------------------------------------------------------------------------- views (tabs)
function showView(view) {
  const results = view !== "demo";
  if (results !== document.body.classList.contains("view-results")) window.scrollTo(0, 0);
  $("#view-demo").classList.toggle("hidden", results);
  $("#view-results").classList.toggle("hidden", !results);
  document.body.classList.toggle("view-results", results);
  for (const b of $$(".views [role=tab]")) b.setAttribute("aria-selected", String(b.dataset.view === (results ? "results" : "demo")));
  if (results) {
    $("#status-pop").classList.add("hidden");
    loadResults();
  }
}
function viewFromHash() { return location.hash === "#demo" ? "demo" : "results"; }

// ------------------------------------------------------------------------------------------- segments and cells
function num(c, cls) {         // one ledger number: the report's text
  return h("span", { class: "num" + (cls ? ` ${cls}` : ""), text: c.text });
}
function seg(parts) {          // strings, ledger numbers {id,text,value}, literals {lit,text} and row counts {count,text}
  return (parts || []).map((p) => (typeof p === "string" ? document.createTextNode(p) : p.id ? num(p)
    : h("span", { class: "lit", text: p.text })));
}
const plain = (parts) => (parts || []).map((p) => (typeof p === "string" ? p : p.text)).join("");
function ciText(ci) {          // "estimate [low, high]" (+ † when the interval is conditional)
  return [num(ci.est, "est"), h("span", { class: "ci" }, " [", num(ci.lo), ", ", num(ci.hi), "]", ci.conditional ? "†" : "")];
}
const clamp = (x) => Math.max(0, Math.min(1, Number(x) || 0));
// positions are fractions of the 0-to-1 track, set as CSS custom properties (the CSS turns them into lengths)
const at = (el, prop, x) => el.style.setProperty(prop, String(clamp(x)));
function meter(v) {            // a 0-to-1 track, a bar to the estimate, a whisker for the interval (when there is one)
  const est = v.est || v;
  const m = h("div", { class: "meter", "aria-hidden": "true" });
  const fill = h("span", { class: "fill" });
  at(fill, "--w", est.value);
  m.append(fill);
  if (v.lo && v.hi) {
    const w = h("span", { class: "whisker" });
    at(w, "--x", v.lo.value);
    at(w, "--w", clamp(v.hi.value) - clamp(v.lo.value));
    m.append(w);
  }
  return m;
}
function dumbbell(r) {         // one-step dot, and the two-step dot joined to it when two-step was run
  const g = h("div", { class: "dumbbell", "aria-hidden": "true" });
  if (r.two) {
    const lo = Math.min(clamp(r.one.value), clamp(r.two.value)), hi = Math.max(clamp(r.one.value), clamp(r.two.value));
    const line = h("span", { class: "link" });
    at(line, "--x", lo);
    at(line, "--w", hi - lo);
    g.append(line);
  }
  const a = h("span", { class: "dot one" });
  at(a, "--x", r.one.value);
  g.append(a);
  if (r.two) {
    const b = h("span", { class: "dot two" });
    at(b, "--x", r.two.value);
    g.append(b);
  }
  return g;
}
function axis() {              // the dot chart's scale: G@0.5 from 0 to 1
  const a = h("div", { class: "axis", "aria-hidden": "true" });
  for (let i = 0; i <= 4; i += 1) {
    const t = h("span", { class: "tick", text: String(i / 4) });
    at(t, "--x", i / 4);
    a.append(t);
  }
  return a;
}
const dash = () => h("span", { class: "muted", text: "—" });

// ------------------------------------------------------------------------------------------- sections
function renderFindings(d) {
  $("#res-findings").replaceChildren(...d.findings.map((f) => h("article", { class: "tile", title: plain(f.help) },
    h("div", { class: "big" }, seg(f.big)), h("div", { class: "tile-label", text: f.label }),
    f.sub ? h("div", { class: "tile-sub" }, seg(f.sub)) : null)));
}
function renderTable(d) {
  const head = h("tr", {}, h("th", { scope: "col", class: "model", text: "Model" }), d.columns.map((c) => h("th", {
    scope: "col", class: c.bar ? "wide" : "", title: plain(c.help) }, h("span", { text: c.label }),
  c.sub ? h("span", { class: "sub", text: plain(c.sub) }) : null)));
  const cell = (r, c) => {
    const v = r[c.key];
    if (v === null || v === undefined) return h("td", { class: "numc" }, dash());
    if (c.bar) return h("td", { class: "mcell" }, meter(v), h("div", { class: "mval" }, v.est ? ciText(v) : num(v, "est")));
    return h("td", { class: "numc" }, v.est ? ciText(v) : num(v));
  };
  const rows = d.rows.map((r) => h("tr", {},
    h("th", { scope: "row", class: "model" }, h("span", { class: "mname", text: r.name }),
      r.tag ? h("span", { class: "rtag", title: r.tag_help || null, text: r.tag }) : null),
    d.columns.map((c) => cell(r, c))));
  const b = d.baseline;
  if (b) rows.push(h("tr", { class: "base-row" }, h("th", { scope: "row", class: "model", title: b.help || null },
    h("span", { class: "mname", text: b.name })), d.columns.map((c) => cell(b, c))));
  $("#res-table").replaceChildren(h("div", { class: "tbl-wrap" }, h("table", { class: "rtable" },
    h("caption", { class: "sr", text: "Results of all seven models on the test set, sorted by G@0.5" }),
    h("thead", {}, head), h("tbody", {}, rows))),
  d.definitions ? h("p", { class: "defs" }, seg(d.definitions)) : null);
}
function renderTwo(d) {
  const t = d.two_step, ncol = t.columns.length;
  const rows = t.rows.map((r) => {
    const name = h("th", { scope: "row", class: "model" }, h("span", { class: "mname", text: r.name }));
    const chart = h("td", { class: "mcell" }, dumbbell(r));
    if (!r.two) return h("tr", { class: "muted-row" }, name, chart, h("td", { class: "numc" }, num(r.one)),
      h("td", { class: "note", colspan: String(ncol - 3), text: r.note || "" }));
    return h("tr", {}, name, chart,
      h("td", { class: "numc" }, num(r.one), " → ", num(r.two, "est")),
      h("td", { class: "numc" }, ciText(r.gain)),
      h("td", { class: "numc" }, r.test ? h("span", { class: `mark ${r.test.passed ? "yes" : "no"}`, title: plain(r.test.help),
        text: r.test.label }) : null));
  });
  $("#res-two").replaceChildren(
    h("div", { class: "sec-head", title: plain(t.help) }, h("h2", { text: t.title }),
      h("span", { class: "chart-key" }, h("span", { class: "kmark one" }), "one step", h("span", { class: "kmark two" }), "two steps")),
    h("div", { class: "tbl-wrap" }, h("table", { class: "rtable two" },
      h("caption", { class: "sr", text: t.title }),
      h("thead", {}, h("tr", {}, t.columns.map((c, i) => h("th", { scope: "col", class: i === 0 ? "model" : "" }, seg(c))))),
      h("tbody", {}, rows),
      h("tfoot", {}, h("tr", {}, h("th", { class: "model" }), h("td", { class: "mcell" }, axis()),
        h("td", { colspan: String(ncol - 2) }))))));
}

async function loadResults() {
  if (R.data || R.loading) return;
  R.loading = true;
  $("#res-error").classList.add("hidden");
  try {
    const r = await fetch(STATIC_SITE ? "results.json" : apiUrl("/api/results"));
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.error || "The results could not be loaded.");
    $("#res-title").textContent = d.title;
    $("#res-sub").replaceChildren(...seg(d.subtitle));
    renderFindings(d); renderTable(d); renderTwo(d);
    const foot = $("#res-foot");
    foot.textContent = d.footer;
    foot.title = d.footer_help || "";
    R.data = d;
  } catch (e) {
    $("#res-error").textContent = e.message && e.message !== "Failed to fetch" ? e.message : "The results could not be loaded.";
    $("#res-error").classList.remove("hidden");
  } finally {
    R.loading = false;
  }
}

function initResults() {
  for (const b of $$(".views [role=tab]")) b.addEventListener("click", () => {
    history.replaceState(null, "", b.dataset.view === "demo" ? "#demo" : location.pathname + location.search);
    showView(b.dataset.view);
  });
  window.addEventListener("hashchange", () => showView(viewFromHash()));
  showView(viewFromHash());
}
document.addEventListener("DOMContentLoaded", initResults);
