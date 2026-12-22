"use strict";

const $ = id => document.getElementById(id);
const create = (tag, text, css) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (css) el.className = css;
  return el;
};
const methods = {real3:"Parallax", sprint:"Sprint", five_plane:"Five planes", frozen:"Static"};
const metrics = ["ssim", "psnr"];
const pageSize = 12;
const charts = new Map();
let clips = [], visible = [], selected, page = 0, sortBy = "clip", direction = 1;
let suffix = "";

function score(c, metric, method = "real3") {
  return c[method + "_" + metric + suffix];
}
function difference(c, metric, method = "real3", base = "frozen") {
  // Source clip means have nine decimals. Preserve the last digit on subtraction.
  return (Math.round(score(c, metric, method) * 1e9) - Math.round(score(c, metric, base) * 1e9)) / 1e9;
}
const fmt = (n, digits) => n.toFixed(digits);
function signed(n, digits) {
  if (!n) return fmt(0, digits);
  const value = fmt(Math.abs(n), digits);
  return (n > 0 ? "+" : "−") + (Number(value) ? value : "<" + fmt(10 ** -digits, digits));
}
const tone = n => n > 0 ? "positive" : n < 0 ? "negative" : "neutral";
const family = c => c.split === "real" ? "Real" : "Synthetic";
const sample = c => c.development ? "Development" : "Outside development";
const scene = c => c.clip.replace(/_\d+$/, "");
function outcome(c) {
  const a = difference(c, "ssim"), b = difference(c, "psnr");
  return a > 0 && b > 0 ? "win" : a < 0 && b < 0 ? "loss" : "mixed";
}
function matches(c, filter) {
  switch (filter) {
    case "all": return true;
    case "ssimWin": return difference(c, "ssim") > 0;
    case "ssimLoss": return difference(c, "ssim") < 0;
    case "psnrWin": return difference(c, "psnr") > 0;
    case "psnrLoss": return difference(c, "psnr") < 0;
    default: return outcome(c) === filter;
  }
}

const columns = [
  ["clip", "Clip", c => c.clip],
  ["family", "Family", family],
  ["split", "Split", sample],
  ["ssim", "Parallax SSIM", c => score(c, "ssim"), 5],
  ["deltaSSIM", "Δ SSIM", c => difference(c, "ssim"), 5],
  ["psnr", "Parallax dB", c => score(c, "psnr"), 3],
  ["deltaPSNR", "Δ dB", c => difference(c, "psnr"), 3],
  ["outcome", "Outcome", c => ({win:"Wins both", loss:"Loses both", mixed:"Mixed"})[outcome(c)]]
];
for (const [id, title, , digits] of columns) {
  const th = create("th"), button = create("button", title);
  th.scope = "col";
  button.append(create("span"));
  button.onclick = () => {
    direction = sortBy === id ? -direction : digits ? -1 : 1;
    sortBy = id;
    sortRows();
    page = 0;
    renderTable();
  };
  th.append(button);
  $("list").tHead.rows[0].append(th);
}
function sortRows() {
  const get = columns.find(x => x[0] === sortBy)[2];
  visible.sort((a, b) => {
    const x = get(a), y = get(b);
    return direction * (typeof x === "number" ? x - y : x.localeCompare(y, "en", {numeric:true}));
  });
  $("clip").replaceChildren(...visible.map(c => new Option(c.clip, c.clip)));
  if (selected) $("clip").value = selected.clip;
}
function renderTable() {
  const start = page * pageSize, subset = visible.slice(start, start + pageSize);
  $("range").textContent = `${start + 1}–${start + subset.length} of ${visible.length}`;
  $("prevPage").disabled = !page;
  $("nextPage").disabled = start + pageSize >= visible.length;
  Array.from($("list").tHead.rows[0].cells).forEach((th, i) => {
    const active = sortBy === columns[i][0];
    th.setAttribute("aria-sort", active ? direction > 0 ? "ascending" : "descending" : "none");
    th.querySelector("span").textContent = active ? direction > 0 ? "↑" : "↓" : "";
  });
  $("list").tBodies[0].replaceChildren(...subset.map(c => {
    const tr = create("tr");
    tr.classList.toggle("active", c === selected);
    tr.onclick = () => {
      choose(c, false);
      if ($("inspector").getBoundingClientRect().top < 0) $("inspector").scrollIntoView({block:"center"});
      $("clip").focus({preventScroll:true});
    };
    for (const [id, , get, digits] of columns) {
      const td = create("td"), value = get(c);
      if (id === "clip") td.append(create("button", value));
      else if (id === "family") td.append(create("i", "", c.split), value);
      else if (id.startsWith("delta")) {
        td.textContent = signed(value, digits);
        td.className = tone(value);
      } else if (id === "outcome") {
        td.append(create("span", value, {win:"positive", loss:"negative"}[outcome(c)]));
      } else td.textContent = digits ? fmt(value, digits) : value;
      if (id === "ssim" || id === "psnr") {
        const d = difference(c, id);
        td.append(create("span", signed(d, digits), "smallDelta " + tone(d)));
      }
      tr.append(td);
    }
    return tr;
  }));
}
function renderInspector() {
  const exact = $("exact").checked, base = $("base").value;
  $("clip").value = selected.clip;
  $("tags").replaceChildren(create("i", "", selected.split), family(selected), " · ", sample(selected));
  $("announcement").textContent = `Clip ${selected.clip}, ${family(selected)}, ${sample(selected)}`;
  $("prev").disabled = $("next").disabled = visible.length < 2;
  $("scores").classList.toggle("full", exact);
  $("scores").tBodies[0].replaceChildren(...Object.entries(methods).map(([id, name]) => {
    const tr = create("tr");
    tr.append(create("td", name));
    for (const metric of metrics) {
      const places = exact ? 9 : metric === "ssim" ? 5 : 3;
      const delta = difference(selected, metric, id, base);
      const td = create("td", fmt(score(selected, metric, id), places));
      td.append(create("span", base === id ? "—" : signed(delta, places), tone(delta)));
      tr.append(td);
    }
    return tr;
  }));
  const revisit = selected.real3_revisit_psnr;
  if (revisit == null) {
    $("revisit").replaceChildren("Revisit PSNR", "Real clips only");
  } else {
    const places = exact ? 9 : 3;
    const delta = revisit - selected[base + "_revisit_psnr"];
    const values = create("b", fmt(revisit, places) + " dB");
    if (base !== "real3") values.append(create("span", signed(delta, places), tone(delta)));
    $("revisit").replaceChildren("Parallax revisit", values);
  }
}

function choose(c, jump = true) {
  selected = c;
  if (jump) page = Math.floor(visible.indexOf(c) / pageSize);
  renderInspector();
  renderTable();
  highlight();
}
function step(offset) {
  choose(visible[(visible.indexOf(selected) + offset + visible.length) % visible.length]);
}

// Both axes use the same numeric domain. Hold the limits fixed while filtering.
function renderChart(metric) {
  const section = $(metric), box = section.querySelector(".plot");
  const width = box.clientWidth, height = box.clientHeight;
  if (!width || !height) return;
  const digits = metric === "ssim" ? 5 : 3;
  const total = visible.reduce((sum, c) => sum + score(c, metric), 0);
  const delta = visible.reduce((sum, c) => sum + difference(c, metric), 0) / visible.length;
  const wins = visible.filter(c => difference(c, metric) > 0).length;
  section.querySelector(".winCount").textContent = `${wins} / ${visible.length} wins`;
  section.querySelector("strong").textContent = fmt(total / visible.length, digits);
  const gain = section.querySelector(".readout span");
  gain.textContent = signed(delta, digits) + " vs Static";
  gain.classList.toggle("negative", delta < 0);

  const left = 46, right = width - 14, top = 13, bottom = height - 39;
  const low = metric === "ssim" ? 0 : 5, high = metric === "ssim" ? 1 : 30;
  const x = n => left + (right - left) * (n - low) / (high - low);
  const y = n => bottom - (bottom - top) * (n - low) / (high - low);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("tabindex", "0");
  svg.setAttribute("role", "group");
  svg.setAttribute("aria-label", `${metric.toUpperCase()} for ${visible.length} clips. Use arrow keys to select a clip.`);
  const elements = [];
  for (let i = 0; i <= 5; i++) {
    const n = low + i * (high - low) / 5, label = fmt(n, metric === "ssim" ? 1 : 0);
    elements.push(`<path class="grid" d="M${left} ${y(n)}H${right}M${x(n)} ${top}V${bottom}"/>
      <text x="${left - 7}" y="${y(n) + 3.5}" text-anchor="end">${label}</text>
      <text x="${x(n)}" y="${bottom + 16}" text-anchor="middle">${label}</text>`);
  }
  elements.push(`<path class="diagonal" d="M${left} ${bottom}L${right} ${top}"/>
    <text class="axis" x="${(left + right) / 2}" y="${height - 3}" text-anchor="middle">Static</text>
    <text class="axis" transform="translate(12 ${(top + bottom) / 2}) rotate(-90)" text-anchor="middle">Parallax</text>`);
  const points = new Map();
  for (const c of visible) {
    const px = x(score(c, metric, "frozen")), py = y(score(c, metric));
    points.set(c, [px, py]);
    elements.push(`<circle class="point${c.split === "synthetic" ? " sim" : ""}" cx="${px}" cy="${py}" r="${width < 315 ? 2.8 : 3.25}"/>`);
  }
  elements.push('<g class="selected"><circle class="marker under" r="7"/><circle class="marker" r="7"/></g><circle class="marker preview" r="8"/>');
  svg.innerHTML = elements.join("");
  const tooltip = create("div", undefined, "tip");
  tooltip.hidden = true;
  box.replaceChildren(svg, tooltip);
  charts.set(metric, {points, tooltip, selected:svg.querySelector(".selected"), preview:svg.querySelector(".preview")});
  function nearest(event) {
    const r = svg.getBoundingClientRect(), mx = event.clientX - r.left, my = event.clientY - r.top;
    let closest, distance = event.pointerType === "touch" ? 21 : 13;
    for (const [c, [px, py]] of points) {
      const d = Math.hypot(px - mx, py - my);
      if (d < distance) { distance = d; closest = c; }
    }
    return closest;
  }
  svg.onpointermove = e => {
    if (e.pointerType === "touch") return;
    const c = nearest(e);
    svg.style.cursor = c ? "pointer" : "default";
    highlight(c);
    if (!c) return;
    const [px, py] = points.get(c);
    tooltip.replaceChildren(create("strong", `${c.clip} · ${family(c)}`));
    for (const id of ["real3", "frozen"]) {
      const line = create("span", methods[id]);
      line.append(create("b", fmt(score(c, metric, id), digits)));
      tooltip.append(line);
    }
    tooltip.hidden = false;
    const tx = px + 13 + tooltip.offsetWidth > width ? px - tooltip.offsetWidth - 13 : px + 13;
    tooltip.style.left = Math.max(0, tx) + "px";
    tooltip.style.top = Math.max(0, Math.min(height - tooltip.offsetHeight, py - 39)) + "px";
  };
  svg.onpointerleave = () => highlight();
  svg.onclick = e => {
    const c = nearest(e);
    if (c) {
      choose(c);
      if (e.pointerType === "touch" && matchMedia("(max-width:620px)").matches) {
        $("inspector").scrollIntoView({block:"nearest"});
      }
    }
  };
  svg.onkeydown = e => {
    if (["ArrowUp", "ArrowLeft", "ArrowDown", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      step(["ArrowUp", "ArrowLeft"].includes(e.key) ? -1 : 1);
    }
  };
}
function highlight(hover) {
  for (const chart of charts.values()) {
    chart.tooltip.hidden = true;
    chart.selected.setAttribute("transform", `translate(${chart.points.get(selected)})`);
    chart.preview.setAttribute("visibility", hover && hover !== selected ? "visible" : "hidden");
    if (hover) chart.preview.setAttribute("transform", `translate(${chart.points.get(hover)})`);
  }
}
function draw() {
  if (!visible.length) return;
  charts.clear();
  metrics.forEach(renderChart);
  highlight();
}
function refresh() {
  suffix = $("frames").value;
  const query = $("search").value.trim().toLowerCase().replace(/\s+/g, "_");
  const kind = $("family").value, dev = $("development").value;
  visible = clips.filter(c =>
    c.clip.toLowerCase().includes(query) &&
    (kind === "all" || c.split === kind || scene(c) === kind) &&
    (dev === "all" || c.development === (dev === "yes")) &&
    matches(c, $("outcome").value)
  );
  $("count").textContent = `${visible.length} of ${clips.length} clips`;
  $("empty").hidden = !!visible.length;
  $("download").disabled = $("populated").hidden = !visible.length;
  if (!visible.length) return;
  const both = visible.filter(c => outcome(c) === "win").length;
  $("wins").textContent = `${both} ${both === 1 ? "win" : "wins"} on both metrics`;
  sortRows();
  if (!visible.includes(selected)) selected = visible[0];
  page = Math.floor(visible.indexOf(selected) / pageSize);
  renderTable();
  renderInspector();
  draw();
}

function download() {
  const base = $("base").value;
  const keys = ["clip", "split", "development", "frame_selection", "outcome_vs_static"];
  for (const method of Object.keys(methods)) {
    for (const metric of metrics) keys.push(`${method}_${metric}`, `${method}_${metric}_delta_vs_${base}`);
    keys.push(method + "_revisit_psnr");
  }
  const rows = visible.map(c => {
    const row = [c.clip, c.split, c.development, suffix.slice(1) || "all", outcome(c)];
    for (const method of Object.keys(methods)) {
      for (const metric of metrics) row.push(fmt(score(c, metric, method), 9), fmt(difference(c, metric, method, base), 9));
      row.push(c[method + "_revisit_psnr"] ?? "");
    }
    return row.join(",");
  });
  const url = URL.createObjectURL(new Blob([[keys.join(","), ...rows].join("\r\n")], {type:"text/csv;charset=utf-8"}));
  const a = create("a");
  a.href = url;
  a.download = `kinetic-memobench${suffix}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("download").onclick = download;
$("search").oninput = refresh;
for (const key of ["family", "development", "outcome", "frames"]) $(key).onchange = refresh;
$("reset").onclick = $("showAll").onclick = () => {
  $("search").value = "";
  for (const key of ["family", "development", "outcome", "frames"]) $(key).selectedIndex = 0;
  sortBy = "clip";
  direction = 1;
  selected = null;
  refresh();
};
$("base").onchange = $("exact").onchange = renderInspector;
$("clip").onchange = e => choose(visible.find(c => c.clip === e.target.value));
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("prevPage").onclick = () => { page--; renderTable(); };
$("nextPage").onclick = () => { page++; renderTable(); };
for (const button of $("chartSwitch").children) {
  button.onclick = () => {
    $("pair").dataset.visible = button.dataset.metric;
    for (const b of $("chartSwitch").children) b.setAttribute("aria-pressed", b === button);
    draw();
  };
}
const observer = new ResizeObserver(draw);
document.querySelectorAll(".plot").forEach(box => observer.observe(box));
async function load() {
  $("retry").hidden = true;
  $("waiting").querySelector("span").textContent = "Loading scores…";
  try {
    const response = await fetch("/api/v1/benchmarks");
    if (!response.ok) throw Error("Missing local data");
    const data = await response.json();
    clips = data.clips;
    if (!clips?.length) throw Error("Empty benchmark");
    $("films").hidden = !data.films;
    const scenes = create("optgroup");
    scenes.label = "Synthetic scenes";
    const names = new Set(clips.filter(c => c.split === "synthetic").map(scene));
    for (const name of [...names].sort()) scenes.append(new Option(name.replaceAll("_", " "), name));
    $("family").append(scenes);
    $("explorer").hidden = false;
    refresh();
    $("waiting").hidden = true;
  } catch {
    $("explorer").hidden = true;
    $("waiting").querySelector("span").textContent = "Couldn’t load scores from the local Kinetic server.";
    $("retry").hidden = false;
  }
}
$("retry").onclick = load;
load();

