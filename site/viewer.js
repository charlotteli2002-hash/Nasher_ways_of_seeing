// Simple viewer: reads data.json, draws each artwork as a tiny image tile,
// switches between layouts (model × method × slider level), and shows metadata + 5 neighbours on click.
// The Search tab filters artworks by their metadata: matches stay bright on the map.

const el = (id) => document.getElementById(id);
let data, tiles = [], selected = null;
let matches = null;            // null = no filter active, else array of matching indices
let searchIndex = [];          // per image: { text, classes, colls, maker, years }

fetch("data.json")
  .then((r) => r.json())
  .then((d) => { data = d; setup(); })
  .catch((e) => { el("status").textContent = "Could not load data.json — are you using a local server? " + e; });

function setup() {
  // Fill the two dropdowns
  for (const m of data.models) el("model").add(new Option(m, m));
  for (const m of data.methods) el("method").add(new Option(m.toUpperCase(), m));

  // Create one <div> per artwork, showing its cell of the sprite as a background
  const map = el("map");
  data.images.forEach((img, i) => {
    const t = document.createElement("div");
    t.className = "pt";
    t.title = img.meta.Title || img.key;
    t.onclick = (e) => { e.stopPropagation(); select(i, true); };
    map.appendChild(t);
    tiles.push(t);
  });
  map.onclick = clearSelection;              // click empty space to deselect

  el("model").onchange = draw;
  el("method").onchange = () => { resetLevel(); draw(); };
  el("level").oninput = draw;
  resetLevel();
  el("size").oninput = draw;
  window.onresize = draw;
  document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));

  setupSearch();
  renderEmptyDetail();
  draw();
}

// The slider steps through the parameter values computed for the current method
// (UMAP n_neighbors or t-SNE perplexity). Switching method puts it back on that method's default.
function resetLevel() {
  const lv = data.levels[el("method").value];
  el("level").max = lv.values.length - 1;
  el("level").value = lv.default;
  el("level-name").textContent = lv.param;
}

// "method_value" part of a layout key, e.g. "umap_15" or "tsne_30"
function methodKey() {
  const m = el("method").value;
  return m + "_" + data.levels[m].values[+el("level").value];
}

const layoutKey = () => el("model").value + "_" + methodKey();

// Position and size every tile for the current model/method/level
function draw() {
  el("level-value").textContent = data.levels[el("method").value].values[+el("level").value];
  const key = layoutKey();
  const coords = data.layouts[key];
  const size = +el("size").value;
  const map = el("map");
  const W = map.clientWidth, H = map.clientHeight;
  const side = Math.min(W, H) - size * 2;              // square drawing area
  const offX = (W - side) / 2, offY = (H - side) / 2;

  // the sprite is drawn at `cell` px per image; scale it so one cell = `size` px
  const s = data.sprite, scale = size / s.cell;

  tiles.forEach((t, i) => {
    const [x, y] = coords[i];
    const [sx, sy] = data.images[i].sprite;
    t.style.left = offX + x * side + "px";
    t.style.top = offY + (1 - y) * side + "px";          // flip so y goes up
    t.style.width = t.style.height = size + "px";
    t.style.backgroundImage = `url(${s.file})`;
    t.style.backgroundSize = `${s.width * scale}px ${s.height * scale}px`;
    t.style.backgroundPosition = `${-sx * scale}px ${-sy * scale}px`;
  });

  updateStatus();
  if (selected !== null) select(selected);             // refresh neighbours for the new model
}

function updateStatus() {
  const key = layoutKey();
  const q = data.quality[el("model").value][methodKey() + "_trustworthiness"];
  const m = matches ? ` · ${matches.length} matching` : "";
  el("status").textContent = `${data.images.length} objects${m} · ${key} · trustworthiness ${q}`;
}

// Click an artwork: highlight it + its 5 neighbours, fill the Metadata/Neighbours tabs
function select(i, openMeta = false) {
  selected = i;
  const img = data.images[i];
  const nn = data.neighbours[el("model").value][i];   // [[index, score], ...]

  tiles.forEach((t) => t.classList.remove("selected", "neighbour"));
  tiles[i].classList.add("selected");
  nn.forEach(([j]) => tiles[j].classList.add("neighbour"));
  el("map").classList.add("has-selection");

  // Metadata tab: image + every non-empty field
  el("tab-meta").innerHTML = `<img id="panel-img" src="${img.panel}" alt=""><dl>` + Object.entries(img.meta)
    .filter(([k, v]) => v !== null && v !== "" && k !== "image_url")
    .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("") +
    (img.agreement !== null ? `<dt>Agreement across models</dt><dd>${img.agreement}</dd>` : "") +
    `<dt>Index in data</dt><dd>${i}</dd></dl>`;

  // Neighbours tab: 5 most similar in this model's full embedding space
  el("tab-nn").innerHTML = `<p>Most similar according to <b>${el("model").value}</b>:</p>` + nn.map(([j, score]) => {
    const o = data.images[j];
    return `<div class="nn" data-j="${j}"><img src="${o.panel}" alt="">
            <div>${esc(o.meta.Title || o.key)}<div class="score">similarity ${score}</div></div></div>`;
  }).join("");
  el("tab-nn").querySelectorAll(".nn").forEach((d) => (d.onclick = () => select(+d.dataset.j)));

  el("results").querySelectorAll(".result").forEach((r) => r.classList.toggle("active", +r.dataset.i === i));
  if (openMeta) showTab("meta");
}

function clearSelection() {
  selected = null;
  tiles.forEach((t) => t.classList.remove("selected", "neighbour"));
  el("map").classList.remove("has-selection");
  el("results").querySelectorAll(".result.active").forEach((r) => r.classList.remove("active"));
  renderEmptyDetail();
}

function renderEmptyDetail() {
  el("tab-meta").innerHTML = el("tab-nn").innerHTML =
    `<p class="empty">Click an artwork on the map or in the search results.</p>`;
}

function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  for (const t of ["search", "meta", "nn"]) el("tab-" + t).hidden = name !== t;
}

// --------------------------------------------------------------------------
// Search tab
// --------------------------------------------------------------------------

function setupSearch() {
  const split = (v) => (v ? String(v).split(" | ").map((s) => s.trim()).filter(Boolean) : []);

  searchIndex = data.images.map((img) => {
    const m = img.meta;
    return {
      text: norm([img.key, ...Object.entries(m).filter(([k]) => k !== "image_url").map(([, v]) => v ?? "")].join(" ")),
      classes: split(m.Classifications),
      colls: split(m.Collections),
      maker: m["Primary Maker"] || "",
      years: parseYears(m.Date),
    };
  });

  fillSelect("f-class", searchIndex.flatMap((s) => s.classes));
  fillSelect("f-coll", searchIndex.flatMap((s) => s.colls));
  fillSelect("f-maker", searchIndex.map((s) => s.maker).filter(Boolean));

  for (const id of ["q", "f-from", "f-to"]) el(id).oninput = runSearch;
  for (const id of ["f-class", "f-coll", "f-maker"]) el(id).onchange = runSearch;
  el("reset").onclick = () => {
    for (const id of ["q", "f-from", "f-to", "f-class", "f-coll", "f-maker"]) el(id).value = "";
    runSearch();
  };
  el("export").onclick = exportMatches;
  runSearch();
}

// Dropdown of distinct values with counts, most common first
function fillSelect(id, values) {
  const counts = new Map();
  values.forEach((v) => counts.set(v, (counts.get(v) || 0) + 1));
  const sel = el(id);
  sel.add(new Option("Any", ""));
  [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .forEach(([v, n]) => sel.add(new Option(`${v} (${n})`, v)));
}

function runSearch() {
  const terms = norm(el("q").value).split(/\s+/).filter(Boolean);
  const cls = el("f-class").value, coll = el("f-coll").value, maker = el("f-maker").value;
  const from = el("f-from").value === "" ? null : +el("f-from").value;
  const to = el("f-to").value === "" ? null : +el("f-to").value;
  const active = terms.length || cls || coll || maker || from !== null || to !== null;

  const hits = [];
  searchIndex.forEach((s, i) => {
    if (!terms.every((t) => s.text.includes(t))) return;
    if (cls && !s.classes.includes(cls)) return;
    if (coll && !s.colls.includes(coll)) return;
    if (maker && s.maker !== maker) return;
    if (from !== null || to !== null) {
      if (!s.years) return;                              // undated objects drop out of a year filter
      if (from !== null && s.years[1] < from) return;    // keep anything whose date range overlaps
      if (to !== null && s.years[0] > to) return;
    }
    hits.push(i);
  });

  matches = active ? hits : null;
  const hitSet = new Set(hits);
  tiles.forEach((t, i) => t.classList.toggle("dim", !!active && !hitSet.has(i)));
  el("map").classList.toggle("filtering", !!active);

  el("match-count").textContent = active ? `${hits.length} of ${data.images.length} match` : `${data.images.length} objects`;
  el("export").disabled = !hits.length;
  renderResults(active ? hits : []);
  updateStatus();
}

function renderResults(list) {
  const box = el("results");
  if (!matches) { box.innerHTML = `<p class="empty">Type or pick a filter to find artworks.</p>`; return; }
  if (!list.length) { box.innerHTML = `<p class="empty">No artworks match.</p>`; return; }
  box.innerHTML = list.map((i) => {
    const m = data.images[i].meta;
    const sub = [m["Primary Maker"], m.Date, m.Classifications].filter(Boolean).map(esc).join(" · ");
    return `<div class="nn result${i === selected ? " active" : ""}" data-i="${i}"><img src="${data.images[i].panel}" alt="" loading="lazy">
            <div>${esc(m.Title || data.images[i].key)}<div class="sub">${sub}</div></div></div>`;
  }).join("");
  box.querySelectorAll(".result").forEach((r) => (r.onclick = () => select(+r.dataset.i)));
}

// Download the matching objects: index = row in every model's embedding (reference order)
function exportMatches() {
  if (!matches || !matches.length) return;
  const key = layoutKey();
  const cols = ["index", "object_number", "title", "maker", "date", "classification", "collections", `x_${key}`, `y_${key}`];
  const rows = matches.map((i) => {
    const m = data.images[i].meta, [x, y] = data.layouts[key][i];
    return [i, data.images[i].key, m.Title, m["Primary Maker"], m.Date, m.Classifications, m.Collections, x, y];
  });
  const csv = [cols, ...rows].map((r) => r.map(csvCell).join(",")).join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["﻿" + csv], { type: "text/csv;charset=utf-8" }));
  a.download = "nasher_selection.csv";
  a.click();
  URL.revokeObjectURL(a.href);
}

// --------------------------------------------------------------------------
// Helpers
// --------------------------------------------------------------------------

// lower-case and strip accents, so "chimu" finds "Chimú"
function norm(s) {
  return String(s).normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
}

// "c. 1490" -> [1490,1490]; "100 BCE–100 CE" -> [-100,100]; "19th century" -> [1800,1899]
function parseYears(date) {
  if (!date) return null;
  const parts = String(date).split(/\s*[–—]\s*|\s+-\s+|(?<=\d)-(?=\d)|\s+or\s+/i);
  const lastBCE = /\bB\.?C/i.test(parts[parts.length - 1]);
  const ranges = parts.map((p) => {
    const bce = /\bB\.?C/i.test(p) || (lastBCE && !/\b(C\.?E|A\.?D)\b/i.test(p));
    const c = p.match(/(\d+)(?:st|nd|rd|th)\s*(?:century|c\.)/i)
      || p.match(/^\D*?(\d+)(?:st|nd|rd|th)\s*$/i);   // first half of "late 14th–early 15th century"
    let lo, hi;
    if (c) { const n = +c[1]; lo = (n - 1) * 100; hi = n * 100 - 1; }
    else { const y = p.match(/(\d{1,4})/); if (!y) return null; lo = hi = +y[1]; }
    return bce ? [-hi, -lo] : [lo, hi];
  }).filter(Boolean);
  if (!ranges.length) return null;
  return [Math.min(...ranges.map((r) => r[0])), Math.max(...ranges.map((r) => r[1]))];
}

function csvCell(v) {
  const s = v === null || v === undefined ? "" : String(v);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function esc(v) {
  return String(v).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
