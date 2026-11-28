// Simple viewer: reads data.json, draws each artwork as a tiny image tile,
// switches between the 10 layouts, and shows metadata + 5 neighbours on click.

const el = (id) => document.getElementById(id);
let data, tiles = [], selected = null;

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
    t.onclick = (e) => { e.stopPropagation(); select(i); };
    map.appendChild(t);
    tiles.push(t);
  });
  map.onclick = clearSelection;              // click empty space to deselect

  el("model").onchange = el("method").onchange = draw;
  el("size").oninput = draw;
  window.onresize = draw;
  el("close").onclick = clearSelection;
  document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));

  draw();
}

// Position and size every tile for the current model/method
function draw() {
  const key = el("model").value + "_" + el("method").value;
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

  const q = data.quality[el("model").value][el("method").value + "_trustworthiness"];
  el("status").textContent = `${data.images.length} objects · ${key} · trustworthiness ${q}`;
  if (selected !== null) select(selected);             // refresh neighbours for the new model
}

// Click an artwork: highlight it + its 5 neighbours, fill the side panel
function select(i) {
  selected = i;
  const img = data.images[i];
  const nn = data.neighbours[el("model").value][i];   // [[index, score], ...]

  tiles.forEach((t) => t.classList.remove("selected", "neighbour"));
  tiles[i].classList.add("selected");
  nn.forEach(([j]) => tiles[j].classList.add("neighbour"));
  el("map").classList.add("has-selection");

  el("panel").hidden = false;
  el("panel-img").src = img.panel;

  // Metadata tab: every non-empty field
  el("tab-meta").innerHTML = "<dl>" + Object.entries(img.meta)
    .filter(([k, v]) => v !== null && v !== "" && k !== "image_url")
    .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("") +
    (img.agreement !== null ? `<dt>Agreement across models</dt><dd>${img.agreement}</dd>` : "") +
    "</dl>";

  // Neighbours tab: 5 most similar in this model's full embedding space
  el("tab-nn").innerHTML = `<p>Most similar according to <b>${el("model").value}</b>:</p>` + nn.map(([j, score]) => {
    const o = data.images[j];
    return `<div class="nn" data-j="${j}"><img src="${o.panel}" alt="">
            <div>${esc(o.meta.Title || o.key)}<div class="score">similarity ${score}</div></div></div>`;
  }).join("");
  el("tab-nn").querySelectorAll(".nn").forEach((d) => (d.onclick = () => select(+d.dataset.j)));
}

function clearSelection() {
  selected = null;
  tiles.forEach((t) => t.classList.remove("selected", "neighbour"));
  el("map").classList.remove("has-selection");
  el("panel").hidden = true;
}

function showTab(name) {
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  el("tab-meta").hidden = name !== "meta";
  el("tab-nn").hidden = name !== "nn";
}

function esc(v) {
  return String(v).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
