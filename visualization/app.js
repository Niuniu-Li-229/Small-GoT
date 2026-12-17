"use strict";
/* Small-GoT (S3) visualization, Chinese / English. Data: data/*.js written by export_data.py and train_snapshots.py. */

const META = window.META.meta;
const NODES = ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9"];
const state = {
  lang: localStorage.getItem("smallgot-viz-lang") || "zh",
  S: window.SAMPLE_0, k: 0, tab: "overview", rawSel: null, showPrev: true, token: 0, layer: 0, head: 0, query: 0, key: 1,
  node: "q9", snap: null, playing: null, metric: "loss", seed: 0, yawBox: null, yawA: 179, yawB: -179,
};
const L = (zh, en) => (state.lang === "en" ? en : zh);
const TABS = () => [
  ["overview", L("总览", "Overview")], ["raw", L("0 原始数据", "0 Raw data")], ["token", L("1 变成 Token", "1 Tokens")], ["tf", L("2 Transformer", "2 Transformer")],
  ["heads", L("3 九个头 (GoT)", "3 Nine heads (GoT)")], ["loss", L("4 损失", "4 Losses")],
  ["train", L("5 训练与拟合", "5 Training & fitting")], ["test", L("6 测试", "6 Testing")],
];

/* ------------------------------------------------------------------ helpers */
const $ = (s, r = document) => r.querySelector(s);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const sum = (a) => a.reduce((s, v) => s + v, 0);
const mean = (a) => (a.length ? sum(a) / a.length : 0);
const absMax = (arr) => arr.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9);
const flat = (m) => [].concat(...m);
const deg = (r) => r * 180 / Math.PI, rad = (d) => d * Math.PI / 180;
const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) e.append(c.nodeType ? c : document.createTextNode(c));
  return e;
}
const SVGNS = "http://www.w3.org/2000/svg";
function S(tag, attrs = {}, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined) e.append(c.nodeType ? c : document.createTextNode(c));
  return e;
}
const tip = $("#tooltip");
function showTip(ev, html) {
  tip.innerHTML = html;
  tip.style.display = "block";
  const r = tip.getBoundingClientRect();
  tip.style.left = Math.min(ev.clientX + 14, window.innerWidth - r.width - 8) + "px";
  tip.style.top = Math.min(ev.clientY + 14, window.innerHeight - r.height - 8) + "px";
}
const hideTip = () => { tip.style.display = "none"; };

function rgb(hex) { const h = hex.replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); }
function mix(a, b, t) { const A = rgb(a), B = rgb(b); return `rgb(${A.map((v, i) => Math.round(v + (B[i] - v) * t)).join(",")})`; }
const PAL = {};
function readPalette() {
  for (const k of ["div-neg", "div-mid", "div-pos", "seq-lo", "seq-hi", "series-1", "series-2", "series-3", "series-7",
    "neutral", "text-primary", "text-secondary", "grid", "surface-1", "border"]) PAL[k] = css("--" + k);
}
const divColor = (v, m) => { const t = clamp(v / m, -1, 1); return t < 0 ? mix(PAL["div-mid"], PAL["div-neg"], -t) : mix(PAL["div-mid"], PAL["div-pos"], t); };
const seqColor = (t) => mix(PAL["seq-lo"], PAL["seq-hi"], clamp(t, 0, 1));

/* A row of coloured cells, one per number; hover shows the value. */
function strip(vec, { width = 640, max = null, title = "" } = {}) {
  const m = max || absMax(vec);
  const cw = Math.max(1, Math.floor(width / vec.length));
  const c = el("canvas", { class: "strip", width: cw * vec.length, height: 20 });
  c.style.width = cw * vec.length + "px";
  c.style.maxWidth = "100%";
  const g = c.getContext("2d");
  vec.forEach((v, i) => { g.fillStyle = divColor(v, m); g.fillRect(i * cw, 0, cw, 20); });
  c.addEventListener("mousemove", (ev) => {
    const i = Math.floor(ev.offsetX * (c.width / c.clientWidth) / cw);  // the canvas may be shrunk to fit
    if (i >= 0 && i < vec.length) showTip(ev, `${title}${L("第", "dim")} <b>${i}</b> ${L("维", "")} = <b>${fmt(vec[i], 3)}</b>`);
  });
  c.addEventListener("mouseleave", hideTip);
  return c;
}

/* Heatmap of a matrix (canvas) with clickable row labels. */
function heatmap(mat, { cw = 4, ch = 12, color, rowLabels = null, selRow = null, onRow = null, onCell = null, tipFn = null, rowValid = null }) {
  const R = mat.length, C = mat[0].length;
  const c = el("canvas", { class: "hm", width: C * cw, height: R * ch });
  const g = c.getContext("2d");
  for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) {
    g.fillStyle = rowValid && !rowValid[i] ? PAL.grid : color(mat[i][j], i, j);
    g.fillRect(j * cw, i * ch, cw, ch);
  }
  if (selRow !== null) { g.strokeStyle = PAL["text-primary"]; g.lineWidth = 2; g.strokeRect(1, selRow * ch + 1, C * cw - 2, ch - 2); }
  const cell = (ev) => [Math.floor(ev.offsetY / ch), Math.floor(ev.offsetX / cw)];
  c.addEventListener("mousemove", (ev) => { const [i, j] = cell(ev); if (i < R && j < C) showTip(ev, tipFn ? tipFn(i, j, mat[i][j]) : fmt(mat[i][j], 3)); });
  c.addEventListener("mouseleave", hideTip);
  if (onCell) c.addEventListener("click", (ev) => { const [i, j] = cell(ev); if (i < R && j < C) onCell(i, j); });
  const wrapEl = el("div", { class: "hm-wrap" });
  if (rowLabels) {
    const lab = el("div", { class: "hm-labels" });
    rowLabels.forEach((t, i) => lab.append(el("div", { class: i === selRow ? "sel" : null, style: `height:${ch}px;line-height:${ch}px`, onclick: onRow ? () => onRow(i) : null }, t)));
    wrapEl.append(lab);
  }
  wrapEl.append(c);
  return wrapEl;
}

const niceTicks = (a, b, n) => {
  const step = Math.pow(10, Math.floor(Math.log10((b - a) / n || 1)));
  const k = [1, 2, 5, 10].find((f) => (b - a) / (f * step) <= n) * step;
  const out = [];
  for (let v = Math.ceil(a / k) * k; v <= b + 1e-9; v += k) out.push(+v.toFixed(10));
  return out;
};

/* Line chart (SVG) with crosshair tooltip. series: [{name, color, pts:[[x,y]], dash}] */
function lineChart({ series, w = 640, h = 260, xLabel = "", yLabel = "", marker = null, vlines = [], yMin = null, yMax = null, onX = null }) {
  const m = { l: 52, r: 12, t: 10, b: 34 };
  const all = series.flatMap((s) => s.pts).filter((p) => p[1] !== null && Number.isFinite(p[1]));
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const y0 = yMin !== null ? yMin : Math.min(0, ...ys), y1 = yMax !== null ? yMax : Math.max(...ys) * 1.05;
  const X = (x) => m.l + (x - x0) / (x1 - x0 || 1) * (w - m.l - m.r);
  const Y = (y) => h - m.b - (clamp(y, y0, y1) - y0) / (y1 - y0 || 1) * (h - m.t - m.b);
  const svg = S("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, style: "max-width:100%" });
  for (const v of niceTicks(y0, y1, 5)) {
    svg.append(S("line", { x1: m.l, x2: w - m.r, y1: Y(v), y2: Y(v), stroke: PAL.grid, "stroke-width": v === 0 ? 1.5 : 1 }));
    svg.append(S("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, String(v)));
  }
  for (const v of niceTicks(x0, x1, 8)) svg.append(S("text", { x: X(v), y: h - m.b + 15, "text-anchor": "middle" }, String(v)));
  svg.append(S("text", { x: (m.l + w - m.r) / 2, y: h - 4, "text-anchor": "middle" }, xLabel));
  svg.append(S("text", { x: 12, y: (m.t + h - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + h - m.b) / 2})` }, yLabel));
  for (const v of vlines) {
    svg.append(S("line", { x1: X(v.x), x2: X(v.x), y1: m.t, y2: h - m.b, stroke: v.color || PAL.neutral, "stroke-dasharray": "4 3", "stroke-width": v.color ? 2 : 1 }));
    if (v.label) svg.append(S("text", { x: X(v.x) + 4, y: m.t + 10 }, v.label));
  }
  for (const s of series) {
    // split at null so jumps (e.g. the angle wrapping at ±180°) are not joined
    let segPts = [];
    const flush = () => { if (segPts.length > 1) svg.append(S("polyline", { points: segPts.map((p) => `${X(p[0])},${Y(p[1])}`).join(" "), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-dasharray": s.dash ? "5 4" : null, "stroke-linejoin": "round" })); segPts = []; };
    for (const p of s.pts) { if (p[1] === null || !Number.isFinite(p[1])) flush(); else segPts.push(p); }
    flush();
  }
  if (marker !== null) svg.append(S("line", { x1: X(marker), x2: X(marker), y1: m.t, y2: h - m.b, stroke: PAL["text-primary"], "stroke-width": 1.5 }));
  const cross = S("line", { y1: m.t, y2: h - m.b, stroke: PAL.neutral, visibility: "hidden" });
  svg.append(cross);
  const dots = series.map((s) => { const d = S("circle", { r: 4, fill: s.color, stroke: PAL["surface-1"], "stroke-width": 2, visibility: "hidden" }); svg.append(d); return d; });
  const hit = S("rect", { x: m.l, y: m.t, width: w - m.l - m.r, height: h - m.t - m.b, fill: "transparent" });
  svg.append(hit);
  const locate = (ev) => { const r = svg.getBoundingClientRect(); const px = (ev.clientX - r.left) * (w / r.width); return x0 + (px - m.l) / (w - m.l - m.r) * (x1 - x0); };
  hit.addEventListener("mousemove", (ev) => {
    const xv = locate(ev);
    let html = "", cx = null;
    series.forEach((s, i) => {
      const pts = s.pts.filter((p) => p[1] !== null && Number.isFinite(p[1]));
      if (!pts.length) return;
      const p = pts.reduce((a, b) => (Math.abs(b[0] - xv) < Math.abs(a[0] - xv) ? b : a));
      cx = cx === null ? p[0] : cx;
      dots[i].setAttribute("cx", X(p[0])); dots[i].setAttribute("cy", Y(p[1])); dots[i].setAttribute("visibility", "visible");
      html += `<div><span class="chip" style="background:${s.color}"></span>${s.name}: <b>${fmt(p[1], 3)}</b></div>`;
    });
    cross.setAttribute("x1", X(cx)); cross.setAttribute("x2", X(cx)); cross.setAttribute("visibility", "visible");
    showTip(ev, `<div>${xLabel} = <b>${fmt(cx, Number.isInteger(cx) ? 0 : 2)}</b></div>` + html);
  });
  hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); });
  if (onX) hit.addEventListener("click", (ev) => onX(locate(ev)));
  return svg;
}

/* Grouped bar chart. series: [{name, color, vals}]; colorFn(i, j) can override a bar's colour. */
function barChart({ cats, series, w = 640, h = 240, yLabel = "", catLabel = (c) => c, tipFn = null, colorFn = null }) {
  const m = { l: 52, r: 10, t: 10, b: 38 };
  const ymax = Math.max(...series.flatMap((s) => s.vals)) * 1.08 || 1;
  const Y = (v) => h - m.b - v / ymax * (h - m.t - m.b);
  const svg = S("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, style: "max-width:100%" });
  for (const v of niceTicks(0, ymax, 5)) {
    svg.append(S("line", { x1: m.l, x2: w - m.r, y1: Y(v), y2: Y(v), stroke: PAL.grid }));
    svg.append(S("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, String(v)));
  }
  const gw = (w - m.l - m.r) / cats.length;
  const bw = Math.max(2, Math.min(28, (gw - 6) / series.length - 2));
  cats.forEach((c, i) => {
    const gx = m.l + i * gw + (gw - series.length * (bw + 2)) / 2;
    series.forEach((s, j) => {
      const v = s.vals[i];
      const x = gx + j * (bw + 2), y = Y(v), hh = Math.max(0, h - m.b - y);
      const r = Math.min(4, bw / 2, hh);
      const path = `M${x},${h - m.b} V${y + r} Q${x},${y} ${x + r},${y} H${x + bw - r} Q${x + bw},${y} ${x + bw},${y + r} V${h - m.b} Z`;
      const bar = S("path", { d: path, fill: (colorFn && colorFn(i, j)) || s.color });
      bar.addEventListener("mousemove", (ev) => showTip(ev, tipFn ? tipFn(i, j) : `${catLabel(c)} · ${s.name}: <b>${fmt(v, 4)}</b>`));
      bar.addEventListener("mouseleave", hideTip);
      svg.append(bar);
    });
    const lab = catLabel(c);
    if (lab) svg.append(S("text", { x: m.l + i * gw + gw / 2, y: h - m.b + 14, "text-anchor": "middle" }, lab));
  });
  svg.append(S("text", { x: 12, y: (m.t + h - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + h - m.b) / 2})` }, yLabel));
  return svg;
}

function legend(items) {
  return el("div", { class: "legend" }, items.map(([label, color, kind]) => el("span", {},
    kind === "line" || kind === "dash" ? el("span", { class: "line" + (kind === "dash" ? " dash" : ""), style: `border-color:${color}` })
      : el("span", { class: "chip", style: `background:${color}` }), label)));
}
const seg = (n, cur, fn, lab) => el("span", { class: "seg" }, Array.from({ length: n }, (_, i) => el("button", { class: i === cur ? "on" : null, onclick: () => fn(i) }, lab(i))));
const probBars = (p, names, gt, width = 160) => el("table", {}, names.map((nm, i) => el("tr", { class: i === gt ? "sel" : null },
  el("td", { class: "l" }, nm + (i === gt ? L("（标签）", " (label)") : "")), el("td", {}, fmt(p[i], 3)),
  el("td", { class: "l" }, el("span", { class: "bar" + (i === gt ? " gt" : ""), style: `width:${p[i] * width}px` })))));

/* ------------------------------------------------------------------ geometry / BEV */
/* lecTag / newTag: section badges, switched off (return nothing); extra: foldable details box, closed by default. */
const lecTag = () => null;
const newTag = () => null;
function extra(title, ...kids) {
  return el("details", { class: "extra" }, el("summary", {}, L("更多细节：", "More detail: "), title), ...kids);
}
/* An equation with each term's shape underneath, items: [html, shape] or an operator string. */
function eq(items, note) {
  return el("div", { class: "eq" }, items.map((it) => (typeof it === "string" ? el("span", { class: "op", html: it })
    : el("span", { class: "t" }, el("span", { html: it[0] }), it[1] ? el("span", { class: "s" }, it[1]) : null))),
  note ? el("span", { class: "note", html: note }) : null);
}
const vz = (v, l) => `<b>${v}</b>${l !== undefined ? `<sup>[${l}]</sup>` : ""}`;   // bold vector with layer index
const mW = (v, l) => `<i>${v}</i>${l !== undefined ? `<sup>[${l}]</sup>` : ""}`;   // italic matrix with layer index
/* A column vector drawn with brackets; hi = index to highlight. */
const colVec = (vals, { d = 2, hi = -1, labels = null } = {}) => el("span", { class: "vec" }, vals.map((v, i) => el("div", { class: i === hi ? "hi" : null }, (labels ? labels[i] + "  " : "") + (typeof v === "number" ? fmt(v, d) : v))));

const tokIndex = (S_, frame, slot) => 2 + frame * S_.n + slot;
function tokPos(S_, ti) {
  if (ti === 0) return [0, 0];
  if (ti === 1) return S_.other_cav[1].slice(0, 2);
  const t = S_.tokens[ti];
  const d = S_.dets.find((d) => d.frame === t.frame && d.slot === t.slot);
  return d ? d.box.slice(0, 2) : null;
}
function corners(x, y, l, w, yaw) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  return [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([a, b]) => [x + a * c * l / 2 - b * s * w / 2, y + a * s * l / 2 + b * c * w / 2]);
}
const whoSaw = (d) => (d.by_asker ? L("提问车", "the asker") : L("另一辆 CAV", "the other CAV"));

/* Bird's-eye view: x forward = up, y right = right. */
function bev(S_, o = {}) {
  const W = 600, H = 470;
  const pts = [[0, 0], S_.other_cav[1].slice(0, 2), ...S_.own_plan, ...S_.labels.q9];
  S_.dets.forEach((d) => pts.push(d.box.slice(0, 2)));
  (o.trajs || []).forEach((t) => pts.push(...t.pts));
  const xmin = Math.min(...pts.map((p) => p[0])) - 6, xmax = Math.max(...pts.map((p) => p[0])) + 6;
  const ymin = Math.min(...pts.map((p) => p[1])) - 6, ymax = Math.max(...pts.map((p) => p[1])) + 6;
  const sc = Math.min(W / (ymax - ymin), H / (xmax - xmin));
  const xc = (xmin + xmax) / 2, yc = (ymin + ymax) / 2;
  const P = (x, y) => [W / 2 + (y - yc) * sc, H / 2 - (x - xc) * sc];
  const svg = S("svg", { class: "bev", viewBox: `0 0 ${W} ${H}` });
  const g = S("g", {});
  for (let v = Math.ceil(xmin / 10) * 10; v <= xmax; v += 10) { const [, py] = P(v, 0); g.append(S("line", { x1: 0, x2: W, y1: py, y2: py, stroke: PAL.grid, "stroke-width": v === 0 ? 1.5 : 0.7 })); g.append(S("text", { x: 3, y: py - 2 }, `x=${v}`)); }
  for (let v = Math.ceil(ymin / 10) * 10; v <= ymax; v += 10) { const [px] = P(0, v); g.append(S("line", { y1: 0, y2: H, x1: px, x2: px, stroke: PAL.grid, "stroke-width": v === 0 ? 1.5 : 0.7 })); if (v % 20 === 0) g.append(S("text", { x: px + 2, y: H - 3 }, `y=${v}`)); }
  svg.append(g);
  const poly = (cs, attrs) => S("polygon", { points: cs.map((c) => P(c[0], c[1]).join(",")).join(" "), ...attrs });
  if (o.attn) {
    const from = tokPos(S_, o.attn.from);
    o.attn.w.forEach((wt, j) => {
      if (j === o.attn.from || wt < 0.02) return;
      const to = tokPos(S_, j); if (!to) return;
      const [a, b] = P(...from), [c, d] = P(...to);
      svg.append(S("line", { x1: a, y1: b, x2: c, y2: d, stroke: PAL["series-7"], "stroke-width": 1 + 9 * wt, "stroke-opacity": 0.25 + 0.6 * Math.min(1, wt * 2), "stroke-linecap": "round" }));
    });
  }
  for (const d of [...S_.dets].sort((a, b) => a.frame - b.frame)) {
    if (d.frame === 0 && !o.showPrev) continue;
    const [x, y, , l, w, , yaw] = d.box;
    const ti = tokIndex(S_, d.frame, d.slot);
    const base = d.by_asker ? PAL["series-1"] : PAL["series-2"];
    let st = { fill: base, "fill-opacity": d.frame === 0 ? 0.08 : 0.35, stroke: base, "stroke-width": 1.2, "stroke-dasharray": d.frame === 0 ? "3 2" : null, opacity: d.frame === 0 ? 0.7 : 1 };
    if (o.boxStyle) st = { ...st, ...o.boxStyle(d, ti) };
    if (o.hl && o.hl.has(ti)) st = { ...st, stroke: PAL["text-primary"], "stroke-width": 3, opacity: 1 };
    const p = poly(corners(x, y, l, w, yaw), { ...st, class: "box" });
    const [hx, hy] = P(x + Math.cos(yaw) * l / 2, y + Math.sin(yaw) * l / 2), [cx, cy] = P(x, y);
    const gBox = S("g", {}, p, S("line", { x1: cx, y1: cy, x2: hx, y2: hy, stroke: st.stroke, "stroke-width": 1, opacity: st.opacity }));
    gBox.addEventListener("mousemove", (ev) => showTip(ev, `<b>${S_.tokens[ti].label}</b> (token ${ti})<br>${L("检测者", "seen by")}: ${whoSaw(d)} · score ${fmt(d.score)}<br>x=${fmt(x, 1)} m, y=${fmt(y, 1)} m, yaw ${fmt(yaw, 2)} rad<br>${L("长", "length")} ${fmt(l, 1)} × ${L("宽", "width")} ${fmt(w, 1)} m` + (o.boxTip ? o.boxTip(d, ti) : "")));
    gBox.addEventListener("mouseleave", hideTip);
    if (o.onBox) gBox.addEventListener("click", () => o.onBox(ti, d));
    svg.append(gBox);
  }
  for (const t of o.trajs || []) {
    svg.append(S("polyline", { points: [[0, 0], ...t.pts].map((p) => P(p[0], p[1]).join(",")).join(" "), fill: "none", stroke: t.color, "stroke-width": t.width || 2.2, "stroke-dasharray": t.dash ? "6 4" : null, opacity: t.opacity || 1 }));
    t.pts.forEach((p, i) => { const [a, b] = P(p[0], p[1]); const c = S("circle", { cx: a, cy: b, r: 3.5, fill: t.color, stroke: PAL["surface-1"], "stroke-width": 1.5, opacity: t.opacity || 1 }); c.addEventListener("mousemove", (ev) => showTip(ev, `${t.label} · ${(i + 1) * 0.5} s: (${fmt(p[0], 1)}, ${fmt(p[1], 1)})`)); c.addEventListener("mouseleave", hideTip); svg.append(c); });
  }
  for (const a of o.arrows || []) {
    const [x1, y1] = P(...a.from), [x2, y2] = P(...a.to);
    svg.append(S("line", { x1, y1, x2, y2, stroke: a.color, "stroke-width": 2, "stroke-dasharray": a.dash ? "4 3" : null }));
    svg.append(S("circle", { cx: x2, cy: y2, r: 4, fill: a.color, stroke: PAL["surface-1"], "stroke-width": 1.5 }));
  }
  const [ax, ay] = P(0, 0);
  svg.append(poly(corners(0, 0, 4.6, 2.0, 0), { fill: PAL["text-primary"], stroke: PAL["text-primary"] }), S("text", { x: ax + 8, y: ay + 16, style: `fill:${PAL["text-primary"]};font-weight:600` }, L("提问车", "Asker")));
  if (o.hl && o.hl.has(0)) svg.append(S("circle", { cx: ax, cy: ay, r: 14, fill: "none", stroke: PAL["series-7"], "stroke-width": 2.5 }));
  if (S_.other_cav_valid) {
    const [ox, oy, oyaw] = S_.other_cav[1];
    svg.append(poly(corners(ox, oy, 4.6, 2.0, oyaw), { fill: "none", stroke: PAL["text-primary"], "stroke-width": 2, "stroke-dasharray": "3 2" }));
    const [px, py] = P(ox, oy);
    svg.append(S("text", { x: px + 8, y: py - 8, style: `fill:${PAL["text-primary"]}` }, L("另一辆 CAV", "Other CAV")));
    if (o.hl && o.hl.has(1)) svg.append(S("circle", { cx: px, cy: py, r: 14, fill: "none", stroke: PAL["series-7"], "stroke-width": 2.5 }));
  }
  const [s0] = P(0, ymin + 2), [s1] = P(0, ymin + 12);
  svg.append(S("line", { x1: s0, x2: s1, y1: 14, y2: 14, stroke: PAL["text-primary"], "stroke-width": 2 }), S("text", { x: s0, y: 28 }, "10 m"));
  svg.append(S("text", { x: W - 8, y: 16, "text-anchor": "end" }, L("↑ x 朝前　→ y 朝右", "↑ x forward   → y right")));
  return svg;
}
const BEV_LEGEND = () => legend([[L("提问车检测到的框", "Box seen by the asker"), PAL["series-1"]], [L("另一辆 CAV 检测到的框", "Box seen by the other CAV"), PAL["series-2"]], [L("虚线框 = 上一帧 t−1", "Dashed box = previous frame t−1"), PAL.neutral, "dash"]]);

/* ------------------------------------------------------------------ overview: what the project does and how the model is built */
function renderOverview() {
  const S_ = state.S, root = $("#tab-overview");
  root.innerHTML = "";
  const nP = META.params.total.toLocaleString(), T = S_.tokens.length;
  const go = (tab) => el("button", { onclick: () => { state.tab = tab; render(); window.scrollTo(0, 0); } }, L("去看 →", "Open →"));
  root.append(el("div", { class: "card" },
    el("h2", {}, L("总览：Small-GoT 在做什么", "Overview: what Small-GoT does")),
    el("div", { class: "explain", html: L(
      `<b>任务</b>：两辆联网的车（CAV）一起开。其中一辆是“提问车”。模型只看两辆车检测到的物体框，按顺序回答 9 个问题（Q1–Q9）：哪些物体重要、被谁挡住、它们会怎么动、我该怎么开，最后给出提问车未来 3 秒的轨迹。
       <br><b>问题</b>：原论文 V2V-GoT 用一个多模态大语言模型按“思维图”（graph-of-thoughts）一步步回答这些问题。我们想知道：把大模型换成一个只有 0.86M 参数的小网络，这种“先回答中间问题、再规划”的结构还有没有用。
       <br><b>结论</b>：有用。和参数量相同（相差不到 0.01%）、但直接输出轨迹的基线 S1 相比，Small-GoT（S3）在测试集上的轨迹误差从 4.62 m 降到 1.66 m（低 64%），碰撞率从 5.68% 降到 0.14%，9 个测试场景全部更好。证据显示，好处主要来自给每个中间问题都加了监督。`,
      `<b>Task</b>: two connected cars (CAVs) drive together; one of them is the "asker". Looking only at the object boxes the two cars detected, the model answers 9 questions in order (Q1–Q9): which objects matter, which block the view, how they will move, how I should drive, and finally the asker's trajectory for the next 3 s.
       <br><b>The question</b>: the original V2V-GoT paper uses a large multimodal language model that answers these questions step by step along a graph of thoughts. We ask whether this "answer the intermediate questions first, then plan" structure still helps when the large model is replaced by a small network with only 0.86M parameters.
       <br><b>The answer</b>: yes. Compared with baseline S1, which has the same number of parameters (within 0.01%) but outputs the trajectory directly, Small-GoT (S3) lowers the test trajectory error from 4.62 m to 1.66 m (64% lower) and the collision rate from 5.68% to 0.14%, and is better in all 9 test scenes. The evidence suggests the gain comes mainly from supervising every intermediate question.`) })));

  root.append(el("div", { class: "card" }, el("h3", {}, L("本页用到的符号", "Notation used on this page")),
    eq([[vz("z", 1), "128×1"], "=", [mW("W", 1), "128×9"], [vz("x"), "9×1"], "+", [vz("b", 1), "128×1"]],
      L("向量用粗体、都是列向量；上标 [l] = 第 l 层；红色是每一项的形状（行×列）。", "Vectors are bold column vectors; superscript [l] = layer l; red = each term's shape (rows × columns).")),
    eq([[vz("a", 1), "128×1"], "=", [`<i>g</i><sub>1</sub>(${vz("z", 1)})`, "128×1"]],
      L("<i>g</i> = 激活函数（我们用 GELU，作用和 sigmoid / ReLU 一样：让网络能学非线性的关系）。", "<i>g</i> = activation function (we use GELU; it plays the same role as sigmoid / ReLU: it lets the network learn non-linear relationships).")),
    eq([["<b>ŷ</b>", ""], ",", ["<b>y</b>", ""]], L("<b>ŷ</b> = 模型的预测，<b>y</b> = 标签（标准答案）。", "<b>ŷ</b> = the model's prediction, <b>y</b> = the label (the correct answer).")),
    el("div", { class: "note" }, L("页面里的大表格（例如 24 × 128 的 token 表）就是把每个 token 的列向量横过来、一行一行叠在一起。",
      "The big tables on the page (e.g. the 24 × 128 token table) are just each token's column vector laid on its side, stacked row by row."))));

  const blocks = [
    ["raw", false, L("输入 x：把检测框变成数字", "Input x: turn the detected boxes into numbers"), lecTag(),
      L(`就像把一张图片的像素排成一个向量 x 一样，我们把每个检测框写成 9 个数（位置、尺寸、朝向、置信度），两辆车自己的位置也写成数字。所有坐标先换到“提问车 t 时刻”的坐标系。`,
        `Just as an image's pixels can be stacked into one vector x, we write each detected box as 9 numbers (position, size, heading, confidence), and the two cars' own poses as numbers too. All coordinates are first moved into the frame of "the asker at time t".`),
      eq([[vz("x"), "9×1"]], L("一个框", "one box"))],
    ["token", false, L("Token 网络：每个框 → 128 个数", "Token network: each box → 128 numbers"), lecTag(),
      L(`每个 x 进一个两层的小神经网络，得到 128 个数，叫一个 token。再加上几个“标签向量”（帧、类型），和词向量（word embedding）是同一个想法。这个样本一共 ${T} 个 token。`,
        `Each x goes through a small two-layer neural network and comes out as 128 numbers, called a token. A few "tag vectors" (frame, type) are added, the same idea as word embeddings. This sample has ${T} tokens.`),
      eq([[vz("z", 1), "128×1"], "=", [mW("W", 1), "128×9"], [vz("x"), "9×1"], "+", [vz("b", 1), "128×1"], ",", [vz("a", 1) + " = <i>g</i><sub>1</sub>(" + vz("z", 1) + ")", ""], ",", [vz("z", 2) + " = " + mW("W", 2) + vz("a", 1) + " + " + vz("b", 2), "128×1"]])],
    ["tf", true, L("Transformer：物体之间互相“看”", "Transformer: the objects \"look at\" each other"), newTag(),
      L("前一步每个框是单独处理的，彼此不知道对方。注意力让每个 token 给所有 token 打分，用 softmax 把分数变成权重，再按权重把别人的信息加进来。之后每个 token 再过一个两层小网络。重复 3 层。",
        "So far each box was processed alone, unaware of the others. Attention lets every token score all tokens, turn the scores into weights with softmax, and add in the others' information by those weights. Each token then goes through a small two-layer network. This repeats for 3 layers."),
      eq([["α<sub><i>ij</i></sub> = softmax<sub><i>j</i></sub>( " + vz("q") + "<sub><i>i</i></sub> · " + vz("k") + "<sub><i>j</i></sub> / √32 )", ""], ",", ["Σ<sub><i>j</i></sub> α<sub><i>ij</i></sub> " + vz("v") + "<sub><i>j</i></sub>", "32×1"]])],
    ["heads", false, L("九个头：每个问题一个小网络", "Nine heads: one small network per question"), lecTag(),
      L("每个问题一个两层小网络，最后一层的激活函数 g 按题型选：是/不是 → sigmoid（像垃圾邮件分类）；选一类 → softmax（像 MNIST 的 0–9）；坐标 → 不加 g（直接输出数）。后面的问题会读前面问题的答案（图里的箭头）。",
        "Each question has a small two-layer network, and the last layer's activation g depends on the kind of answer: yes/no → sigmoid (like spam detection); pick one class → softmax (like MNIST's 0–9); coordinates → no g (output the numbers directly). Later questions read earlier answers (the arrows in the graph)."),
      eq([["<b>ŷ</b> = <i>g</i>(" + vz("z", 2) + ")", ""]], L("<i>g</i> = sigmoid / softmax / 无", "<i>g</i> = sigmoid / softmax / none"))],
    ["loss", false, L("损失：比较 ŷ 和标签 y", "Loss: compare ŷ with the label y"), lecTag(),
      L("是/不是 → 二元交叉熵；选一类 → 交叉熵（标签写成 one-hot）；坐标 → L2 距离。九个问题的损失直接相加。",
        "Yes/no → binary cross-entropy; pick a class → cross-entropy (labels as one-hot); coordinates → L2 distance. The nine losses are simply added."),
      eq([["−<i>y</i> ln ŷ − (1−<i>y</i>) ln(1−ŷ)", ""], ",", ["−Σ<sub><i>i</i></sub> <i>y<sub>i</sub></i> ln ŷ<sub><i>i</i></sub>", ""], ",", ["‖<b>ŷ</b> − <b>y</b>‖", ""]])],
    ["train", false, L("训练：梯度下降 + 反向传播", "Training: gradient descent + back-propagation"), lecTag(),
      L(`训练一个神经网络需要三样东西：参数（全部 W 和 b，共 ${nP} 个）、损失函数（上一步）、训练方法（梯度下降，用反向传播求 ∂L/∂W）。`,
        `Training a neural network needs three things: the parameters (all the W and b, ${nP} in total), the loss function (previous step), and the training method (gradient descent, with back-propagation computing ∂L/∂W).`),
      eq([[mW("W") + " ← " + mW("W") + " − η ∂<i>L</i>/∂" + mW("W"), ""]])],
    ["test", false, L("测试：在没见过的场景上评估", "Testing: evaluate on unseen scenes"), null,
      L("在 3,446 个测试样本上看 Q9 轨迹的 L2 误差和 Q8 的准确率，并和直接规划的基线 S1 比较。", "Measure Q9's trajectory L2 error and Q8's accuracy on 3,446 test samples, and compare with the direct-planning baseline S1."), null],
  ];
  const flow = el("div", { class: "flow" });
  blocks.forEach(([tab, isNew, title, tag, text, formula], i) => {
    if (i) flow.append(el("div", { class: "down" }, "↓"));
    flow.append(el("div", { class: "blk" + (isNew ? " new" : "") }, el("div", { class: "num" }, String(i)),
      el("div", {}, el("h3", {}, title, tag), el("div", { class: "explain" }, text), formula), go(tab)));
  });
  root.append(el("div", { class: "card" }, el("h3", {}, L("整条流程（编号 = 上面的页码）", "The whole pipeline (numbers = the tabs above)")),
    el("div", { class: "explain" }, L("每一步都用上面同一套符号写成公式，并且用这个样本的真实数字算一遍。LayerNorm、残差连接、多头注意力等实现细节放在各页的“更多细节”里，点开才显示。",
      "Each step is written as an equation in the notation above and worked out with this sample's real numbers. Implementation details such as LayerNorm, residual connections and multi-head attention are in the \"More detail\" sections of each tab, shown on click.")),
    flow));

  const res = [
    [L("S0 匀速外推（不学习）", "S0 constant velocity (no learning)"), "—", "1.25", "0.65%"],
    [L("S1 直接规划（输入 → 轨迹）", "S1 direct planner (input → trajectory)"), "862,580", "4.62 ± 0.50", "5.68 ± 1.33%"],
    [L("S3 Small-GoT（本页的模型）", "S3 Small-GoT (the model on this page)"), "862,509", "1.66 ± 0.08", "0.14 ± 0.11%"],
  ];
  root.append(el("div", { class: "card" }, el("h3", {}, L("主要结果（测试集 3,446 个样本，3 个种子的均值 ± 标准差）", "Main results (3,446 test samples, mean ± std over 3 seeds)")),
    el("table", {}, el("tr", {}, el("th", { class: "l" }, L("模型", "model")), el("th", {}, L("参数量", "parameters")), el("th", {}, L("Q9 轨迹 L2（m，越低越好）", "Q9 trajectory L2 (m, lower is better)")), el("th", {}, L("碰撞率（越低越好）", "collision rate (lower is better)"))),
      res.map((r, i) => el("tr", { style: i === 2 ? "font-weight:600" : null }, el("td", { class: "l" }, r[0]), ...r.slice(1).map((v) => el("td", {}, v))))),
    el("div", { class: "note" }, L("L2 = 预测轨迹和真实轨迹在 1/2/3 秒处误差的平均（官方定义）。S0 只是按当前速度直线外推，L2 更低但碰撞更多；S1 和 S3 参数量几乎一样，区别只在 S3 先依次回答 Q1–Q8。单个样本的细节见各页，全测试集的数字见“6 测试”。",
      "L2 = the error between the predicted and real trajectory, averaged at 1/2/3 s (official definition). S0 just extends the current velocity in a straight line: lower L2 but more collisions. S1 and S3 have almost the same number of parameters; the only difference is that S3 answers Q1–Q8 first. The other tabs follow one sample; tab 6 has the numbers for the whole test split."))));
}

/* ------------------------------------------------------------------ tab 0: raw data */
function renderRaw() {
  const S_ = state.S, root = $("#tab-raw");
  root.innerHTML = "";
  const sel = state.rawSel, hl = new Set(sel !== null ? [sel] : []);
  const speed = S_.has_prev ? Math.hypot(S_.asker_prev[0], S_.asker_prev[1]) / 0.1 : null;
  const nT = S_.dets.filter((d) => d.frame === 1).length, nP = S_.dets.filter((d) => d.frame === 0).length;
  root.append(el("div", { class: "card" }, el("h2", {}, L("第 0 步：原始输入是什么", "Step 0: what the raw input is"), lecTag()),
    el("div", { class: "explain", html: L(
      `模型看不到点云，只看到两辆车各自的 3D 检测器（PointPillars，V2V4Real 官方模型）输出的<b>检测框</b>。每个框 = 中心 (x, y, z)、尺寸 (长, 宽, 高)、朝向角 yaw、置信度 score。
       框来自两帧：当前帧 t 和上一帧 t−1（相隔 0.1 秒），两辆车的框合在一起。另外还有提问车上一帧的位置、另一辆 CAV 两帧的位置，以及只给部分头使用的"本车计划"。
       就像把一张图片的像素排成一个向量 <b>x</b> 一样，我们把每个框写成 9 个数（x/50、y/50、z/5，长、宽、高各除以 5，sin yaw、cos yaw、置信度），作为下一步神经网络的输入。
       本样本：每帧最多 <b>${S_.n}</b> 个框，当前帧 ${nT} 个，上一帧 ${nP} 个。点击框或表格行可以高亮。`,
      `The model never sees the point cloud. It only sees the <b>detection boxes</b> output by each car's own 3D detector (PointPillars, the official V2V4Real model).
       Each box = centre (x, y, z), size (length, width, height), heading angle yaw and a confidence score. Boxes come from two frames, the current frame t and the previous frame t−1 (0.1 s earlier), with both cars' boxes pooled.
       There is also the asker's previous pose, the other CAV's poses at both frames, and the "own plan", which only some heads read.
       Just as an image's pixels can be stacked into one vector <b>x</b>, we write each box as 9 numbers (x/50, y/50, z/5, length, width and height each divided by 5, sin yaw, cos yaw, confidence), the input of the next step's neural network.
       This sample: at most <b>${S_.n}</b> boxes per frame; ${nT} at t, ${nP} at t−1. Click a box or a table row to highlight it.`) })));
  const tbl = el("table", {}, el("tr", {}, [L("帧", "frame"), L("谁检测到", "seen by"), "x", "y", "z", L("长", "l"), L("宽", "w"), L("高", "h"), "yaw", "score"].map((t, i) => el("th", { class: i < 2 ? "l" : null }, t))));
  for (const d of [...S_.dets].sort((a, b) => b.frame - a.frame || a.slot - b.slot)) {
    const ti = tokIndex(S_, d.frame, d.slot);
    tbl.append(el("tr", { class: "click" + (ti === sel ? " sel" : ""), onclick: () => { state.rawSel = ti === sel ? null : ti; renderRaw(); } },
      el("td", { class: "l" }, d.frame ? "t" : "t−1"),
      el("td", { class: "l" }, el("span", { class: "chip", style: `background:${d.by_asker ? PAL["series-1"] : PAL["series-2"]}` }), whoSaw(d)),
      ...d.box.map((v, i) => el("td", {}, fmt(v, i === 6 ? 3 : 2))), el("td", {}, fmt(d.score, 2))));
  }
  const toggle = el("label", { class: "controls" }, el("input", { type: "checkbox", checked: state.showPrev, onchange: (e) => { state.showPrev = e.target.checked; renderRaw(); } }), L("显示上一帧 t−1 的框", "Show the previous-frame (t−1) boxes"));
  root.append(el("div", { class: "grid2" },
    el("div", { class: "card" }, el("h3", {}, L("俯视图（真实位置）", "Top view (real positions)")), toggle,
      bev(S_, { showPrev: state.showPrev, hl, onBox: (ti) => { state.rawSel = ti; renderRaw(); }, trajs: [{ pts: S_.own_plan, color: PAL.neutral, dash: true, label: L("本车计划", "Own plan") }] }),
      BEV_LEGEND(), legend([[L("灰色虚线 = 本车计划（未来 3 秒）", "Grey dashed line = own plan (next 3 s)"), PAL.neutral, "dash"]])),
    el("div", { class: "card" }, el("h3", {}, L("全部检测框（米 / 弧度）", "All detection boxes (metres / radians)")), el("div", { class: "scroll" }, tbl),
      el("div", { class: "note" }, L("yaw 是怎么从检测器的 8 个角点算出来的、为什么后面要换成 sin/cos，见“1 变成 Token”页底部的“更多细节”（点开看）。", "How yaw is computed from the detector's 8 corners, and why it is turned into sin/cos later, is in \"More detail\" at the bottom of tab 1 (click to open).")))));
  const plan = (pts) => pts.map((p, i) => `${(i + 1) * 0.5}s (${fmt(p[0], 1)}, ${fmt(p[1], 1)})`).join("  ");
  const row = (a, b, c, mono) => el("tr", {}, el("td", { class: "l" }, a), el("td", { class: "l" + (mono ? " mono" : "") }, b), el("td", { class: "l" }, c));
  root.append(el("div", { class: "card" }, el("h3", {}, L("两辆车自己的信息", "The two cars' own information")),
    el("table", {},
      el("tr", {}, el("th", { class: "l" }, L("内容", "item")), el("th", { class: "l" }, L("数值", "value")), el("th", { class: "l" }, L("用到它的地方", "used by"))),
      row(L("提问车上一帧位置 (x, y, yaw)（相对它 t 时刻的位置）", "Asker's previous pose (x, y, yaw) (relative to itself at t)"), `(${S_.asker_prev.map((v) => fmt(v, 2)).join(", ")})` + (speed ? L(`  → 0.1 秒走了 ${fmt(speed / 10, 2)} m，约 ${fmt(speed, 1)} m/s`, `  → moved ${fmt(speed / 10, 2)} m in 0.1 s, about ${fmt(speed, 1)} m/s`) : ""), L("提问车 token（5 个数）", "asker token (5 numbers)")),
      row(L("另一辆 CAV：t−1 和 t 的 (x, y, yaw)", "Other CAV: (x, y, yaw) at t−1 and t"), S_.other_cav.map((p) => `(${p.map((v) => fmt(v, 2)).join(", ")})`).join("  "), L("另一辆 CAV token（8 个数）", "other-CAV token (8 numbers)")),
      row(L("本车计划（6 个航点）", "Own plan (6 waypoints)"), plan(S_.own_plan), L("只进入 Q1、Q3、Q4、Q5、Q7、Q8 的头，不进编码器", "only the Q1, Q3, Q4, Q5, Q7, Q8 heads; never the encoder"), true),
      row(L("另一辆 CAV 的计划", "Other CAV's plan"), plan(S_.other_cav_plan), L("只进入 Q6", "only Q6"), true),
      row(L("Q9 标准答案（未来真实轨迹）", "Q9 label (the real future path)"), plan(S_.labels.q9), L("训练目标 / 测试时的对照", "training target / test reference"), true)),
    el("div", { class: "note" }, L("表里所有位置都已换到“提问车在 t 时刻”的坐标系（原点 = 提问车 t 时刻的位置，x 朝它的车头，y 朝它的右边）。怎么换的见下面的折叠框。",
      "Every position in this table is already in the frame of \"the asker at time t\" (origin = the asker's position at t, x towards its front, y to its right). The box below shows how."))));
  const pc = poseCard(S_);
  if (pc) root.append(extra(L("坐标是怎么换到“提问车 t 时刻”坐标系的（4×4 位姿矩阵）", "how coordinates are moved into the frame of \"the asker at time t\" (4×4 pose matrices)"), pc));
}

/* World poses -> the asker's frame at time t, with the real 4x4 lidar poses of this sample. */
function poseCard(S_) {
  const P = S_.poses;
  if (!P) return null;
  const twoD = (M) => ({ X: M[0][3], Y: M[1][3], th: Math.atan2(M[1][0], M[0][0]) });
  const ref = twoD((P.asker === "ego" ? P.asker_cur : P.other_cur).pose);
  const c = Math.cos(ref.th), s = Math.sin(ref.th);
  const toLocal = (w) => { const dx = w.X - ref.X, dy = w.Y - ref.Y; return { dx, dy, x: c * dx + s * dy, y: -s * dx + c * dy, yaw: wrap(w.th - ref.th) }; };
  const askerName = P.asker === "ego" ? "CAV_EGO" : "CAV_1", otherName = P.other === "ego" ? "CAV_EGO" : "CAV_1";
  const items = [
    [L(`提问车 ${askerName}，t（${P.t}）`, `Asker ${askerName}, t (${P.t})`), P.asker_cur, PAL["series-1"], false],
    [L(`提问车 ${askerName}，t−1（${P.t_prev}）`, `Asker ${askerName}, t−1 (${P.t_prev})`), P.asker_prev, PAL["series-1"], true],
    [L(`另一辆 ${otherName}，t`, `Other ${otherName}, t`), P.other_cur, PAL["series-2"], false],
    [L(`另一辆 ${otherName}，t−1`, `Other ${otherName}, t−1`), P.other_prev, PAL["series-2"], true],
  ].map(([label, p, color, prev]) => { const w = twoD(p.pose); return { label, w, loc: toLocal(w), check: p.check, color, prev, pose: p.pose }; });

  // Two small maps: the same four poses in world coordinates and in the asker's frame.
  // Both use "first axis up, second axis right", so the right map is the left one turned and shifted.
  const poseMap = (pts, title, axisNames, showOrigin) => {
    const W = 300, H = 230, pad = 34;
    const us = pts.map((p) => p.u), rs = pts.map((p) => p.r);
    const uc = (Math.min(...us) + Math.max(...us)) / 2, rc = (Math.min(...rs) + Math.max(...rs)) / 2;
    const span = Math.max(Math.max(...us) - Math.min(...us), Math.max(...rs) - Math.min(...rs), 10);
    const sc = Math.min(W - 2 * pad, H - 2 * pad) / span;
    const Pt = (u, r) => [W / 2 + (r - rc) * sc, H / 2 - (u - uc) * sc];
    const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, style: "width:100%;max-width:330px;background:var(--surface-1);border:1px solid var(--grid);border-radius:8px" });
    if (showOrigin) {
      const [ox, oy] = Pt(0, 0);
      svg.append(S("line", { x1: ox, y1: oy, x2: ox, y2: oy - 40, stroke: PAL["text-secondary"], "stroke-width": 1 }), S("text", { x: ox + 3, y: oy - 42 }, "x"),
        S("line", { x1: ox, y1: oy, x2: ox + 40, y2: oy, stroke: PAL["text-secondary"], "stroke-width": 1 }), S("text", { x: ox + 42, y: oy + 4 }, "y"));
    }
    for (const p of pts) {
      const [x, y] = Pt(p.u, p.r), len = 22;
      const x2 = x + Math.sin(p.h) * len, y2 = y - Math.cos(p.h) * len;  // heading measured from the "up" axis towards the "right" axis
      svg.append(S("line", { x1: x, y1: y, x2, y2, stroke: p.color, "stroke-width": 2.5, "stroke-dasharray": p.prev ? "4 3" : null }),
        S("circle", { cx: x, cy: y, r: 5, fill: p.prev ? PAL["surface-1"] : p.color, stroke: p.color, "stroke-width": 2 }));
    }
    svg.append(S("text", { x: 6, y: 14, style: "font-weight:600" }, title), S("text", { x: 6, y: H - 6 }, axisNames));
    return svg;
  };
  const worldMap = poseMap(items.map((p) => ({ u: p.w.X, r: p.w.Y, h: p.w.th, color: p.color, prev: p.prev })), L("① 世界坐标（地图）", "① World coordinates (map)"), L("↑ 世界 X，→ 世界 Y（米）", "↑ world X, → world Y (m)"), false);
  const localMap = poseMap(items.map((p) => ({ u: p.loc.x, r: p.loc.y, h: p.loc.yaw, color: p.color, prev: p.prev })), L("② 提问车 t 时刻的坐标系", "② The asker's frame at time t"), L("↑ x 朝提问车车头，→ y 朝右（米）", "↑ x = asker's front, → y = right (m)"), true);

  const a = items[1], A = a.loc;
  const M = (m) => m.slice(0, 3).map((r) => "  [" + r.map((v) => (v >= 0 ? " " : "") + v.toFixed(3)).join(", ") + "]").join("\n") + "\n  [ 0,      0,      0,      1    ]";
  const tbl = el("table", {}, el("tr", {}, ...[L("位姿", "pose"), L("世界 X", "world X"), L("世界 Y", "world Y"), L("世界朝向 θ", "world heading θ"), "x", "y", "yaw", L("4×4 精确结果 (x, y, yaw)", "exact 4×4 result (x, y, yaw)")].map((t, i) => el("th", { class: i === 0 || i === 7 ? "l" : null }, t))),
    items.map((p) => el("tr", {}, el("td", { class: "l" }, el("span", { class: "chip", style: `background:${p.color}` }), p.label),
      el("td", {}, fmt(p.w.X, 3)), el("td", {}, fmt(p.w.Y, 3)), el("td", {}, `${fmt(deg(p.w.th), 2)}°`),
      el("td", {}, fmt(p.loc.x, 3)), el("td", {}, fmt(p.loc.y, 3)), el("td", {}, fmt(p.loc.yaw, 4)),
      el("td", { class: "l mono" }, `(${p.check.map((v, i) => fmt(v, i === 2 ? 4 : 3)).join(", ")})`))));

  return el("div", { class: "card" },
    el("h3", {}, L("位置是怎么换到“提问车 t 时刻”坐标系的", "How positions are moved into the frame of \"the asker at time t\"")),
    el("div", { class: "explain", html: L(
      `数据集给每辆车每一帧一个 <b>4×4 位姿矩阵</b>（文件 <code>${P.t}_lidar_pose.npy</code>），意思是“把这辆车在这一帧的坐标变成世界（地图）坐标”。左上 3×3 是旋转，最右一列前两个数是车在世界里的位置 (X, Y)，朝向 θ = atan2(第 2 行第 1 个, 第 1 行第 1 个)。
       世界坐标的数很大（几百米），而且不同场景原点不同，网络没法直接用。所以把所有位置都换成<b>相对提问车 t 时刻</b>的坐标：先平移（减去提问车的位置），再旋转（转掉提问车的朝向）。
       换完以后，提问车 t 时刻自己就在原点 (0, 0, 0)，所以它上一帧的位置 (${fmt(A.x, 2)}, ${fmt(A.y, 2)}, ${fmt(A.yaw, 2)}) 的意思是：<b>0.1 秒前它在自己现在位置的后方 ${fmt(-A.x, 2)} 米</b>，几乎没有侧移和转向，也就是它在以约 ${fmt(Math.hypot(A.x, A.y) / 0.1, 1)} m/s 向前开。`,
      `The dataset gives every car at every frame a <b>4×4 pose matrix</b> (file <code>${P.t}_lidar_pose.npy</code>) that "turns this car's coordinates at this frame into world (map) coordinates". The top-left 3×3 is the rotation; the first two numbers of the last column are the car's world position (X, Y); its heading is θ = atan2(row 2 col 1, row 1 col 1).
       World numbers are large (hundreds of metres) and each scene has a different origin, so the network cannot use them directly. Every position is therefore expressed <b>relative to the asker at time t</b>: first shift (subtract the asker's position), then rotate (undo the asker's heading).
       After that the asker at time t sits at the origin (0, 0, 0), so its previous pose (${fmt(A.x, 2)}, ${fmt(A.y, 2)}, ${fmt(A.yaw, 2)}) means: <b>0.1 s ago it was ${fmt(-A.x, 2)} m behind where it is now</b>, with almost no sideways shift or turn, i.e. it is driving forward at about ${fmt(Math.hypot(A.x, A.y) / 0.1, 1)} m/s.`) }),
    el("div", { class: "grid2" },
      el("div", {}, el("div", { style: "display:flex;gap:10px;flex-wrap:wrap" }, worldMap, localMap),
        legend([[L("提问车", "Asker"), PAL["series-1"]], [L("另一辆 CAV", "Other CAV"), PAL["series-2"]], [L("实心 = t，空心虚线 = t−1；短线 = 车头方向", "filled = t, hollow dashed = t−1; short line = heading"), PAL.neutral, "dash"]]),
        el("div", { class: "note" }, L("右图就是把左图平移、再转一个角度：两辆车的相对位置和朝向都没变，只是换了观察的原点和方向。", "The right map is the left one shifted and turned: the cars' relative positions and headings are unchanged; only the origin and the viewing direction change."))),
      el("div", {}, el("div", { class: "formula" },
        L(`以“提问车 t−1”为例（真实数字）：\n\n提问车 t 时刻的位姿矩阵（参考）：\n${M(P.asker === "ego" ? P.asker_cur.pose : P.other_cur.pose)}\n→ 位置 (${fmt(ref.X, 3)}, ${fmt(ref.Y, 3)})，朝向 θ = ${fmt(ref.th, 4)} rad = ${fmt(deg(ref.th), 2)}°\n\n提问车 t−1 的位姿矩阵：\n${M(a.pose)}\n→ 位置 (${fmt(a.w.X, 3)}, ${fmt(a.w.Y, 3)})，朝向 ${fmt(a.w.th, 4)} rad\n\n① 平移：d = (${fmt(a.w.X, 3)} − (${fmt(ref.X, 3)}), ${fmt(a.w.Y, 3)} − ${fmt(ref.Y, 3)}) = (${fmt(A.dx, 3)}, ${fmt(A.dy, 3)})\n② 旋转 −θ（cos θ = ${fmt(c, 4)}，sin θ = ${fmt(s, 4)}）：\n   x =  cos θ·dx + sin θ·dy = ${fmt(c, 4)}×${fmt(A.dx, 3)} + ${fmt(s, 4)}×${fmt(A.dy, 3)} = ${fmt(A.x, 3)}\n   y = −sin θ·dx + cos θ·dy = ${fmt(-s, 4)}×${fmt(A.dx, 3)} + ${fmt(c, 4)}×${fmt(A.dy, 3)} = ${fmt(A.y, 3)}\n③ 朝向相减：yaw = ${fmt(a.w.th, 4)} − ${fmt(ref.th, 4)} = ${fmt(A.yaw, 4)} rad\n\n代码里用的是 4×4 矩阵一步完成：T = inv(P_提问车,t) · P_车,t′，取 (T[0,3], T[1,3], atan2(T[1,0], T[0,0]))\n= (${a.check.map((v, i) => fmt(v, i === 2 ? 4 : 3)).join(", ")})。和上面的二维算法只差几毫米：4×4 版本还考虑了路面轻微的坡度。`,
          `Example "asker at t−1" (real numbers):\n\nThe asker's pose matrix at t (the reference):\n${M(P.asker === "ego" ? P.asker_cur.pose : P.other_cur.pose)}\n→ position (${fmt(ref.X, 3)}, ${fmt(ref.Y, 3)}), heading θ = ${fmt(ref.th, 4)} rad = ${fmt(deg(ref.th), 2)}°\n\nThe asker's pose matrix at t−1:\n${M(a.pose)}\n→ position (${fmt(a.w.X, 3)}, ${fmt(a.w.Y, 3)}), heading ${fmt(a.w.th, 4)} rad\n\n① shift: d = (${fmt(a.w.X, 3)} − (${fmt(ref.X, 3)}), ${fmt(a.w.Y, 3)} − ${fmt(ref.Y, 3)}) = (${fmt(A.dx, 3)}, ${fmt(A.dy, 3)})\n② rotate by −θ (cos θ = ${fmt(c, 4)}, sin θ = ${fmt(s, 4)}):\n   x =  cos θ·dx + sin θ·dy = ${fmt(c, 4)}×${fmt(A.dx, 3)} + ${fmt(s, 4)}×${fmt(A.dy, 3)} = ${fmt(A.x, 3)}\n   y = −sin θ·dx + cos θ·dy = ${fmt(-s, 4)}×${fmt(A.dx, 3)} + ${fmt(c, 4)}×${fmt(A.dy, 3)} = ${fmt(A.y, 3)}\n③ subtract headings: yaw = ${fmt(a.w.th, 4)} − ${fmt(ref.th, 4)} = ${fmt(A.yaw, 4)} rad\n\nThe code does this in one step with 4×4 matrices: T = inv(P_asker,t) · P_car,t′, then (T[0,3], T[1,3], atan2(T[1,0], T[0,0]))\n= (${a.check.map((v, i) => fmt(v, i === 2 ? 4 : 3)).join(", ")}). It differs from the 2D version above by a few millimetres because the 4×4 version also accounts for the slight slope of the road.`)))),
    el("h3", {}, L("四个位姿的结果", "Results for all four poses")), el("div", { class: "scroll" }, tbl),
    el("div", { class: "note" }, P.asker === "ego"
      ? L("代码分两步：数据集先换到 CAV_EGO 在 t 时刻的坐标系（smallgot/data/dataset.py 的 _state），adapter 再换到提问车的坐标系（smallgot/models/adapter.py 的 AskerFrame）。本样本的提问车就是 CAV_EGO，所以第二步什么也不变。如果提问车是 CAV_1，第二步会用同样的“平移 + 旋转”再换到 CAV_1 的坐标系。检测框的中心和 yaw 也是这样换的。",
        "The code does this in two steps: the dataset first moves everything into CAV_EGO's frame at t (_state in smallgot/data/dataset.py), then the adapter moves it into the asker's frame (AskerFrame in smallgot/models/adapter.py). In this sample the asker is CAV_EGO, so the second step changes nothing. If the asker were CAV_1, the second step would apply the same \"shift + rotate\" again into CAV_1's frame. Box centres and yaws are moved the same way.")
      : L("代码分两步：数据集先换到 CAV_EGO 在 t 时刻的坐标系，adapter 再用同样的“平移 + 旋转”换到提问车的坐标系。检测框的中心和 yaw 也是这样换的。",
        "The code does this in two steps: the dataset first moves everything into CAV_EGO's frame at t, then the adapter applies the same \"shift + rotate\" into the asker's frame. Box centres and yaws are moved the same way.")));
}

/* ------------------------------------------------------------------ tab 1: tokens (+ heading angle) */
function renderToken() {
  const S_ = state.S, root = $("#tab-token");
  root.innerHTML = "";
  const T = S_.tokens.length, ti = clamp(state.token, 0, T - 1), tk = S_.tokens[ti];
  root.append(el("div", { class: "card" }, el("h2", {}, L("第 1 步：每个东西变成一个 token（128 个数）", "Step 1: everything becomes a token (128 numbers)"), lecTag()),
    el("div", { class: "explain", html: L(
      `每个框的 9 个数 <b>x</b> 进一个<b>两层的小神经网络</b>（输入 → 128 个隐藏单元 → 128 个输出），输出的 128 个数叫一个 <b>token</b>。提问车（5 个数）和另一辆 CAV（8 个数）也各有一个这样的网络，三个网络的权重各不相同。
       然后再加上几个可学习的“标签向量”（帧、类型等），这和词向量（word embedding）是同一个想法，见下面的“标签向量”卡片。
       本样本共 <b>${T}</b> 个 token = 1 提问车 + 1 另一辆 CAV + ${S_.n} 个 t−1 位置 + ${S_.n} 个 t 位置（框不够的位置是空位，会被屏蔽）。把 ${T} 个 token 的列向量横过来叠在一起，就是 <b>${T} × 128</b> 的 token 表。
       颜色：<span style="color:${PAL["div-neg"]}">蓝 = 负</span>，灰 = 0，<span style="color:${PAL["div-pos"]}">红 = 正</span>；鼠标悬停看数值。`,
      `Each box's 9 numbers <b>x</b> go through a <b>small two-layer neural network</b> (input → 128 hidden units → 128 outputs); the 128 outputs are called a <b>token</b>. The asker (5 numbers) and the other CAV (8 numbers) each have their own network of the same kind, with different weights.
       A few learned "tag vectors" (frame, type, …) are then added; this is the same idea as word embeddings (see the "tag vectors" card below).
       This sample has <b>${T}</b> tokens = 1 asker + 1 other CAV + ${S_.n} slots at t−1 + ${S_.n} slots at t (slots without a box are padding and are masked). Laying the ${T} column vectors on their side and stacking them gives the <b>${T} × 128</b> token table.
       Colours: <span style="color:${PAL["div-neg"]}">blue = negative</span>, grey = 0, <span style="color:${PAL["div-pos"]}">red = positive</span>; hover for values.`) })));

  const kind = { asker: L("提问车", "asker"), cav: L("另一辆 CAV", "other CAV"), det: L("检测框", "box") };
  const list = el("table", {}, el("tr", {}, el("th", {}, "#"), el("th", { class: "l" }, "token"), el("th", { class: "l" }, L("类型", "kind")), el("th", { class: "l" }, L("状态", "status"))));
  S_.tokens.forEach((t, i) => list.append(el("tr", { class: "click" + (i === ti ? " sel" : ""), onclick: () => { state.token = i; if (t.kind === "det" && t.frame === 1) state.yawBox = t.slot; renderToken(); } },
    el("td", {}, i), el("td", { class: "l" }, t.label), el("td", { class: "l" }, kind[t.kind]),
    el("td", { class: "l" }, t.valid ? (t.kind === "det" ? (t.by_asker ? L("提问车看到", "seen by asker") : L("另一辆 CAV 看到", "seen by other CAV")) : L("有效", "valid")) : L("空位（屏蔽）", "padding (masked)")))));

  const pipe = el("div", { class: "pipeline" });
  const k = tk.input.length, m = absMax([...tk.hidden, ...tk.mlp_out, ...tk.token]);
  const stage = (name, sub, node) => el("div", { class: "stage" }, el("div", { class: "name" }, name, sub ? el("small", {}, sub) : null), node);
  pipe.append(stage(L(`输入：${k} 个数`, `Input: ${k} numbers`), { asker: L("提问车特征", "asker features"), cav: L("另一辆 CAV 特征", "other-CAV features"), det: L("检测框特征（已缩放）", "box features (scaled)") }[tk.kind],
    el("div", { class: "nums" }, tk.input.map((v, i) => el("div", { class: "num" }, fmt(v, 3), el("small", {}, tk.names[i]))))));
  pipe.append(el("div", { class: "arrow", html: L(`↓ ${vz("z", 1)} = ${mW("W", 1)}${vz("x")} + ${vz("b", 1)}（${mW("W", 1)} 是 128 × ${k}），再 ${vz("a", 1)} = <i>g</i><sub>1</sub>(${vz("z", 1)})，<i>g</i><sub>1</sub> = GELU`, `↓ ${vz("z", 1)} = ${mW("W", 1)}${vz("x")} + ${vz("b", 1)} (${mW("W", 1)} is 128 × ${k}), then ${vz("a", 1)} = <i>g</i><sub>1</sub>(${vz("z", 1)}), <i>g</i><sub>1</sub> = GELU`) }));
  pipe.append(stage(el("span", { html: L(`隐藏层 ${vz("a", 1)}：128 个数`, `Hidden layer ${vz("a", 1)}: 128 numbers`) }), L("128 个隐藏单元", "128 hidden units"), strip(tk.hidden, { max: m })));
  pipe.append(el("div", { class: "arrow", html: L(`↓ ${vz("z", 2)} = ${mW("W", 2)}${vz("a", 1)} + ${vz("b", 2)}（${mW("W", 2)} 是 128 × 128；这一层不加激活函数）`, `↓ ${vz("z", 2)} = ${mW("W", 2)}${vz("a", 1)} + ${vz("b", 2)} (${mW("W", 2)} is 128 × 128; no activation on this layer)`) }));
  pipe.append(stage(el("span", { html: L(`网络输出 ${vz("z", 2)}：128 个数`, `Network output ${vz("z", 2)}: 128 numbers`) }), "", strip(tk.mlp_out, { max: m })));
  let acc = [...tk.mlp_out];
  for (const [name, key] of tk.adds) {
    const v = META.embeddings[key];
    acc = acc.map((a, i) => a + v[i]);
    pipe.append(el("div", { class: "arrow" }, L("＋ 逐位相加", "+ add element-wise")));
    pipe.append(stage(name, L("标签向量：查表得到的 128 个可学习数", "tag vector: 128 learned numbers from a lookup table"), strip(v, { max: m })));
  }
  pipe.append(el("div", { class: "arrow" }, "="));
  pipe.append(stage(L(`最终 token ${ti}`, `Final token ${ti}`), L("进入 Transformer 的那一行", "the row that enters the Transformer"), strip(tk.token, { max: m })));
  const diff = Math.max(...acc.map((a, i) => Math.abs(a - tk.token[i])));
  pipe.append(el("div", { class: "note" }, L(`核对：MLP 输出 + 标签向量逐位相加，与模型实际算出的 token 最大差 ${fmt(diff, 3)}（只是四舍五入误差）。`, `Check: MLP output + tag vectors, added element-wise, differs from the model's own token by at most ${fmt(diff, 3)} (rounding only).`)
    + (tk.valid ? "" : L("这个位置是空位：它也被算出来了，但在 Transformer 里会被屏蔽，不参与注意力。", " This slot is padding: it is computed, but the Transformer masks it out of attention."))));

  root.append(el("div", { class: "grid2" },
    el("div", { class: "card" }, el("h3", {}, L("选一个 token", "Pick a token")), el("div", { class: "scroll", style: "max-height:300px" }, list),
      bev(S_, { showPrev: true, hl: new Set([ti]), onBox: (i, d) => { state.token = i; if (d.frame === 1) state.yawBox = d.slot; renderToken(); } }), BEV_LEGEND()),
    el("div", { class: "card" }, el("h3", {}, L(`token ${ti}：${tk.label} 的计算过程`, `How token ${ti} (${tk.label}) is computed`)), pipe)));

  root.append(mlpCard(S_, tk, ti));
  root.append(embedCard(S_, tk, ti));
  root.append(extra(L("朝向角 yaw 怎么从检测器的 8 个角点算出来，为什么要换成 sin / cos", "how the heading angle yaw is computed from the detector's 8 corners, and why it becomes sin / cos"), yawCard(S_)));

  const rowLabels = S_.tokens.map((t, i) => `${i} ${t.label}`);
  const tm = S_.tokens.map((t) => t.token), mm = absMax(flat(tm));
  root.append(el("div", { class: "card" }, el("h3", {}, L(`完整的 token 表：${T} 行 × 128 列（每行一个 token，每列一个维度）`, `The full token table: ${T} rows × 128 columns (one token per row, one dimension per column)`)),
    el("div", { class: "explain" }, L("灰色整行 = 空位（屏蔽）。点击行名选择 token。", "Grey rows = padding (masked). Click a row name to select that token.")),
    heatmap(tm, { cw: 5, ch: 12, color: (v) => divColor(v, mm), rowLabels, selRow: ti, rowValid: S_.valid, onRow: (i) => { state.token = i; renderToken(); }, tipFn: (i, j, v) => `${rowLabels[i]} · dim ${j} = <b>${fmt(v, 3)}</b>` })));
}

/* GELU as PyTorch computes it: 0.5·z·(1 + erf(z/√2)). erf by Abramowitz–Stegun 7.1.26 (error < 2e-7). */
function erf(x) {
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a));
}
const gelu = (z) => 0.5 * z * (1 + erf(z / Math.SQRT2));

/* The small MLP of the selected token, written out with its real weights. */
function mlpCard(S_, tk, ti) {
  const Wt = META.mlps && META.mlps[tk.kind];
  if (!Wt) return el("div");
  const k = tk.input.length, x = tk.input;
  const z = Wt.W1.map((row, j) => sum(row.map((w, i) => w * x[i])) + Wt.b1[j]);
  const h = z.map(gelu);
  const contrib = (j) => Wt.W2.map((row) => row[j] * h[j]);           // what neuron j writes into the 128 outputs
  const strength = h.map((_, j) => Math.hypot(...contrib(j)));
  const ranked = strength.map((v, j) => [v, j]).sort((a, b) => b[0] - a[0]);
  if (state.neuronTok !== ti) { state.neuron = ranked[0][1]; state.neuronTok = ti; }
  const j = state.neuron;
  const kindName = { asker: L("提问车", "asker"), cav: L("另一辆 CAV", "other CAV"), det: L("检测框", "box") }[tk.kind];
  const nW = k * 128 + 128 + 128 * 128 + 128;
  const pick = (n) => { state.neuron = n; renderToken(); };

  // network diagram: k inputs -> 128 hidden neurons -> 128 outputs
  const W = 560, H = 600, top = 30, X0 = 120, X1 = 330, X2 = 520, dy = (H - top - 20) / 128;
  const yIn = (i) => top + (i + 0.5) * (H - top - 20) / k, yH = (n) => top + (n + 0.5) * dy;
  const m1 = absMax(flat(Wt.W1)), m2 = absMax(Wt.W2.map((r) => r[j])), mh = absMax(h), mo = absMax(tk.mlp_out);
  const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, style: "width:100%;max-width:560px" });
  const edges = S("g", {});
  for (let n = 0; n < 128; n++) for (let i = 0; i < k; i++) {
    const w = Wt.W1[n][i];
    edges.append(S("line", { x1: X0, y1: yIn(i), x2: X1, y2: yH(n), stroke: w > 0 ? PAL["div-pos"] : PAL["div-neg"], "stroke-opacity": 0.18 * Math.abs(w) / m1, "stroke-width": 1 }));
  }
  svg.append(edges);
  for (let i = 0; i < k; i++) {
    const w = Wt.W1[j][i];
    svg.append(S("line", { x1: X0, y1: yIn(i), x2: X1, y2: yH(j), stroke: w > 0 ? PAL["div-pos"] : PAL["div-neg"], "stroke-width": 0.8 + 4 * Math.abs(w) / absMax(Wt.W1[j]) }));
  }
  for (let o = 0; o < 128; o++) {
    const w = Wt.W2[o][j];
    svg.append(S("line", { x1: X1, y1: yH(j), x2: X2, y2: yH(o), stroke: w > 0 ? PAL["div-pos"] : PAL["div-neg"], "stroke-opacity": 0.15 + 0.85 * Math.abs(w) / m2, "stroke-width": 0.6 + 1.6 * Math.abs(w) / m2 }));
  }
  for (let i = 0; i < k; i++) {
    svg.append(S("circle", { cx: X0, cy: yIn(i), r: 7, fill: divColor(x[i], absMax(x)), stroke: PAL["text-secondary"] }),
      S("text", { x: X0 - 12, y: yIn(i) + 4, "text-anchor": "end" }, `${tk.names[i]} = ${fmt(x[i], 2)}`));
  }
  for (let n = 0; n < 128; n++) {
    svg.append(S("rect", { x: X1 - 6, y: yH(n) - dy / 2 + 0.3, width: 12, height: Math.max(1, dy - 0.6), fill: divColor(h[n], mh), stroke: n === j ? PAL["text-primary"] : "none", "stroke-width": 1.5 }));
    svg.append(S("rect", { x: X1 - 40, y: yH(n) - dy / 2, width: 80, height: dy, fill: "transparent", style: "cursor:pointer",
      onmousemove: (ev) => showTip(ev, L(`隐藏单元 ${n}<br>z = ${fmt(z[n], 3)}，a = GELU(z) = <b>${fmt(h[n], 3)}</b><br>点击查看计算`, `hidden unit ${n}<br>z = ${fmt(z[n], 3)}, a = GELU(z) = <b>${fmt(h[n], 3)}</b><br>click to see the computation`)),
      onmouseleave: hideTip, onclick: () => pick(n) }));
    svg.append(S("rect", { x: X2 - 6, y: yH(n) - dy / 2 + 0.3, width: 12, height: Math.max(1, dy - 0.6), fill: divColor(tk.mlp_out[n], mo) }));
  }
  svg.append(S("text", { x: X0, y: 16, "text-anchor": "middle", style: "font-weight:600" }, L(`输入 x（${k} 个）`, `input x (${k})`)),
    S("text", { x: X1, y: 16, "text-anchor": "middle", style: "font-weight:600" }, L("隐藏层 a[1]（128 个单元）", "hidden a[1] (128 units)")),
    S("text", { x: X2, y: 16, "text-anchor": "middle", style: "font-weight:600" }, L("输出 z[2]（128）", "output z[2] (128)")),
    S("text", { x: X1 + 12, y: yH(j) + 4, style: `fill:${PAL["text-primary"]};font-weight:700` }, `#${j}`));

  // the computation of neuron j, with numbers
  const prods = x.map((v, i) => Wt.W1[j][i] * v);
  const ctab = el("table", {}, el("tr", {}, el("th", { class: "l" }, L("输入", "input")), el("th", {}, "x_i"), el("th", {}, `W[1]_${j},i`), el("th", {}, `W[1]_${j},i × x_i`)),
    x.map((v, i) => el("tr", {}, el("td", { class: "l" }, tk.names[i]), el("td", {}, fmt(v, 3)),
      el("td", { style: `color:${Wt.W1[j][i] > 0 ? PAL["div-pos"] : PAL["div-neg"]}` }, fmt(Wt.W1[j][i], 3)), el("td", {}, fmt(prods[i], 3)))));
  // GELU curve with this neuron's point
  const gw = 260, gh = 150, gx = (v) => 20 + (v + 4) / 8 * (gw - 30), gy = (v) => gh - 22 - (v + 0.5) / 4.5 * (gh - 32);
  const g = S("svg", { viewBox: `0 0 ${gw} ${gh}`, style: "width:100%;max-width:280px" });
  g.append(S("line", { x1: gx(-4), x2: gx(4), y1: gy(0), y2: gy(0), stroke: PAL.grid }), S("line", { x1: gx(0), x2: gx(0), y1: gy(-0.5), y2: gy(4), stroke: PAL.grid }));
  let d = "";
  for (let v = -4; v <= 4.001; v += 0.1) d += `${d ? "L" : "M"}${gx(v).toFixed(1)},${gy(gelu(v)).toFixed(1)}`;
  const curve = (f) => { let p = ""; for (let v = -4; v <= 4.001; v += 0.1) p += `${p ? "L" : "M"}${gx(v).toFixed(1)},${gy(f(v)).toFixed(1)}`; return p; };
  g.append(S("path", { d: curve((v) => Math.max(0, v)), fill: "none", stroke: PAL.neutral, "stroke-width": 1.5, "stroke-dasharray": "4 3" }),
    S("path", { d: curve((v) => 1 / (1 + Math.exp(-v))), fill: "none", stroke: PAL["series-2"], "stroke-width": 1.5 }));
  g.append(S("path", { d, fill: "none", stroke: PAL["series-1"], "stroke-width": 2 }));
  const zc = clamp(z[j], -4, 4);
  g.append(S("line", { x1: gx(zc), x2: gx(zc), y1: gy(0), y2: gy(gelu(zc)), stroke: PAL["series-7"], "stroke-dasharray": "3 3" }),
    S("circle", { cx: gx(zc), cy: gy(gelu(zc)), r: 5, fill: PAL["series-7"] }),
    S("text", { x: gx(-4), y: 12 }, "GELU(z)"), S("text", { x: gx(4), y: gy(0) + 14, "text-anchor": "end" }, "z"),
    S("text", { x: gx(zc) + 7, y: gy(gelu(zc)) - 6, style: `fill:${PAL["text-primary"]};font-weight:700` }, `z = ${fmt(z[j], 2)}`));
  const topList = el("div", { class: "controls" }, L("写入最多的隐藏单元：", "Hidden units writing the most: "),
    ...ranked.slice(0, 8).map(([v, n]) => el("button", { class: n === j ? "on" : null, onclick: () => pick(n) }, `#${n}`)));

  return el("div", { class: "card" },
    el("h2", {}, L(`这个两层神经网络（${kindName}用的那个，真实权重）`, `The two-layer neural network (the ${kindName} one, real weights)`), lecTag()),
    el("div", { class: "grid2" },
      el("div", {},
        eq([[vz("z", 1), "128×1"], "=", [mW("W", 1), `128×${k}`], [vz("x"), `${k}×1`], "+", [vz("b", 1), "128×1"]]),
        eq([[vz("a", 1), "128×1"], "=", [`<i>g</i><sub>1</sub>(${vz("z", 1)})`, "128×1"]], L("<i>g</i><sub>1</sub> = GELU", "<i>g</i><sub>1</sub> = GELU")),
        eq([[vz("z", 2), "128×1"], "=", [mW("W", 2), "128×128"], [vz("a", 1), "128×1"], "+", [vz("b", 2), "128×1"]], L("= token 的主体", "= the body of the token")),
        el("div", { class: "note", html: L(`参数：${mW("W", 1)}、${vz("b", 1)}、${mW("W", 2)}、${vz("b", 2)}，共 ${k}×128 + 128 + 128×128 + 128 = <b>${nW.toLocaleString()}</b> 个数。结构是 ${k} 个输入 → 128 个隐藏单元 → 128 个输出。`,
          `Parameters: ${mW("W", 1)}, ${vz("b", 1)}, ${mW("W", 2)}, ${vz("b", 2)}, ${k}×128 + 128 + 128×128 + 128 = <b>${nW.toLocaleString()}</b> numbers. The shape is ${k} inputs → 128 hidden units → 128 outputs.`) })),
      el("div", { class: "explain", html: L(
        `<b>${mW("W", 1)}</b>（128 × ${k}）：第 j 行是隐藏单元 j 给 ${k} 个输入的权重。<span style="color:${PAL["div-pos"]}">正</span> = 这个输入越大，单元 j 越被激活；<span style="color:${PAL["div-neg"]}">负</span> = 越小越激活。
         <br><b>${vz("b", 1)}</b>：每个隐藏单元的偏置，即输入全为 0 时它的起点。
         <br><b><i>g</i><sub>1</sub> = GELU</b>：激活函数，作用和 sigmoid / ReLU 一样。z 为负时输出接近 0，为正时差不多原样通过（右下角有三条曲线的对比）。没有它，两层合起来还是一个线性函数，学不到非线性的关系。
         <br><b>${mW("W", 2)}</b>（128 × 128）：第 j 列是隐藏单元 j 往 128 个输出里“写”的图案；${vz("z", 2)} = Σ<sub>j</sub> a<sub>j</sub> × 第 j 列 + ${vz("b", 2)}。
         <br>这些数都是训练（梯度下降）学出来的。全部列出看不出意思，所以下面<b>只跟踪一个隐藏单元</b>：点网络图中间那一列的任意一格。`,
        `<b>${mW("W", 1)}</b> (128 × ${k}): row j holds hidden unit j's weights for the ${k} inputs. <span style="color:${PAL["div-pos"]}">Positive</span> = the larger this input, the more unit j fires; <span style="color:${PAL["div-neg"]}">negative</span> = the smaller, the more it fires.
         <br><b>${vz("b", 1)}</b>: each hidden unit's bias, i.e. its starting point when every input is 0.
         <br><b><i>g</i><sub>1</sub> = GELU</b>: the activation function, playing the same role as sigmoid / ReLU. A negative z gives nearly 0, a positive z passes almost unchanged (the three curves are compared at the bottom right). Without it, the two layers together would still be one linear function and could not fit non-linear data.
         <br><b>${mW("W", 2)}</b> (128 × 128): column j is the pattern hidden unit j "writes" into the 128 outputs; ${vz("z", 2)} = Σ<sub>j</sub> a<sub>j</sub> × column j + ${vz("b", 2)}.
         <br>All of these are learned by training (gradient descent). Listing them all would show nothing, so below we <b>follow one hidden unit</b>: click any cell in the middle column of the network diagram.`) })),
    el("div", { class: "grid2" },
      el("div", {}, svg, legend([[L("正权重", "positive weight"), PAL["div-pos"], "line"], [L("负权重", "negative weight"), PAL["div-neg"], "line"]]),
        el("div", { class: "note", html: L(`网络图：淡色细线 = ${mW("W", 1)} 的全部 ${128 * k} 个权重（每个输入连到每个隐藏单元）；粗线 = 选中的隐藏单元 #${j} 的 ${k} 个输入权重和 128 个输出权重（${mW("W", 2)} 第 ${j} 列）。格子颜色 = 这个 token 的实际数值。`,
          `Network diagram: faint lines = all ${128 * k} weights of ${mW("W", 1)} (every input connects to every hidden unit); bold lines = the ${k} input weights and 128 output weights (column ${j} of ${mW("W", 2)}) of the selected hidden unit #${j}. Cell colours = this token's actual values.`) })),
      el("div", {}, topList,
        el("h3", {}, L(`隐藏单元 #${j} 的计算`, `Hidden unit #${j}, computed`)), ctab,
        el("div", { class: "formula" }, L(
          `z[1]_${j} = Σ_i W[1]_${j},i · x_i + b[1]_${j} = ${fmt(sum(prods), 3)} + (${fmt(Wt.b1[j], 3)}) = ${fmt(z[j], 3)}\na[1]_${j} = g1(z) = GELU(${fmt(z[j], 3)}) = ${fmt(h[j], 3)}　　模型实际算出的值：${fmt(tk.hidden[j], 3)}`,
          `z[1]_${j} = Σ_i W[1]_${j},i · x_i + b[1]_${j} = ${fmt(sum(prods), 3)} + (${fmt(Wt.b1[j], 3)}) = ${fmt(z[j], 3)}\na[1]_${j} = g1(z) = GELU(${fmt(z[j], 3)}) = ${fmt(h[j], 3)}    the model's own value: ${fmt(tk.hidden[j], 3)}`)),
        g, legend([["GELU (" + L("我们用的", "ours") + ")", PAL["series-1"], "line"], ["sigmoid", PAL["series-2"], "line"], ["ReLU", PAL.neutral, "dash"]]),
        el("div", { class: "stage" }, el("div", { class: "name" }, L(`a${j} × W[2] 第 ${j} 列`, `a${j} × column ${j} of W[2]`), el("small", {}, L("这个隐藏单元对输出的贡献", "this hidden unit's share of the output"))), strip(contrib(j), { max: mo, width: 384 })),
        el("div", { class: "stage" }, el("div", { class: "name" }, L("128 个单元的贡献之和 + b[2]", "sum over the 128 units + b[2]"), el("small", {}, L("= 输出 z[2]", "= output z[2]"))), strip(tk.mlp_out, { max: mo, width: 384 })),
        el("div", { class: "note" }, L("权重只保留 3 位小数，所以手算结果和模型的值可能差 0.01 左右。", "Weights are stored to 3 decimals, so the hand computation can differ from the model by about 0.01.")))),
    el("h3", { html: L(`${mW("W", 1)} 的全部数值（转置显示）：${k} 行（输入）× 128 列（隐藏单元）`, `All of ${mW("W", 1)} (shown transposed): ${k} rows (inputs) × 128 columns (hidden units)`) }),
    el("div", { class: "explain" }, L("每一列就是一个隐藏单元“在找什么”。点击任一列选中那个单元。", "Each column is what one hidden unit \"looks for\". Click a column to select that unit.")),
    heatmap(x.map((_, i) => Wt.W1.map((r) => r[i])), { cw: 4, ch: 16, color: (v) => divColor(v, m1), rowLabels: tk.names, onCell: (_, n) => pick(n),
      tipFn: (i, n, v) => `W[1]<sub>${n}, ${tk.names[i]}</sub> = <b>${fmt(v, 3)}</b>` }));
}

/* Tag vectors = one-hot × a learned matrix, the word-embedding idea. */
function embedCard(S_, tk, ti) {
  const E = META.embeddings;
  const GROUP = {
    type: [L("类型", "type"), [L("提问车", "asker"), L("另一辆 CAV", "other CAV"), L("检测框", "box")]],
    frame: [L("帧", "frame"), ["t−1", "t"]],
    by_asker: [L("谁看到的", "seen by"), [L("另一辆 CAV", "other CAV"), L("提问车", "asker")]],
    asker_id: [L("提问车是哪辆", "which car asks"), ["CAV_EGO", "CAV_1"]],
  };
  const blocks = tk.adds.map(([, key]) => {
    const [g, idx] = key.split(":"), id = +idx, [gname, opts] = GROUP[g] || [g, []];
    const mat = opts.map((_, r) => E[`${g}:${r}`]).filter(Boolean);
    const m = absMax(flat(mat));
    const oneHot = opts.map((_, r) => (r === id ? 1 : 0));
    return el("div", { style: "margin:10px 0" },
      el("div", { style: "font-weight:600;margin-bottom:4px" }, `${gname} = ${opts[id] || id}`),
      el("div", { class: "vecs" },
        el("div", {}, colVec(oneHot, { d: 0, hi: id, labels: opts }), el("div", { class: "cap" }, L(`one-hot（${opts.length}×1）`, `one-hot (${opts.length}×1)`))),
        el("div", { style: "font-size:20px" }, "→"),
        el("div", {}, heatmap(mat, { cw: 3, ch: 16, color: (v) => divColor(v, m), rowLabels: opts, selRow: id, tipFn: (r, c, v) => `${opts[r]} · dim ${c} = <b>${fmt(v, 3)}</b>` }),
          el("div", { class: "cap", html: L(`学到的矩阵 ${mW("E")}（每行 128 个数）：one-hot 只“选出”第 ${id + 1} 行`, `learned matrix ${mW("E")} (128 numbers per row): the one-hot just "picks" row ${id + 1}`) }))));
  });
  const ti0 = S_.tokens.findIndex((t) => t.kind === "det" && t.valid);
  return el("div", { class: "card" },
    el("h3", {}, L("标签向量 = one-hot × 学到的矩阵（和词向量一样）", "Tag vectors = one-hot × a learned matrix (just like word vectors)"), lecTag()),
    el("div", { class: "explain", html: L(
      `一个词可以写成 one-hot 向量，但 one-hot 又长又稀疏，而且看不出哪些词相似，所以改用一个<b>学出来的稠密向量</b>。我们对“类别型”的信息也这么做：类型（提问车 / 另一辆 CAV / 检测框）、帧（t−1 / t）、谁看到的，各写成 one-hot，再乘一个学到的矩阵 ${mW("E")}，结果就是矩阵的某一行（128 个数）。
       这些行和第一步网络的输出<b>逐位相加</b>，得到最终的 token。所以同一个框在 t−1 和 t 两帧的 token 不一样，模型能分清它们。
       这也是为什么把这些 128 维向量叫 <b>token</b>：一个检测框就像句子里的一个词，一个场景就是 ${S_.tokens.length} 个词的“句子”。`,
      `A word can be written as a one-hot vector, but one-hot vectors are long, sparse and say nothing about which words are similar, so a <b>learned dense vector</b> is used instead. We do the same for categorical information: the type (asker / other CAV / box), the frame (t−1 / t) and who saw it are each written as a one-hot vector and multiplied by a learned matrix ${mW("E")}; the result is one row of the matrix (128 numbers).
       These rows are <b>added element-wise</b> to the output of the step-1 network to give the final token, so the same box gets different tokens at t−1 and t and the model can tell them apart.
       This is also why these 128-number vectors are called <b>tokens</b>: a detected box is like a word in a sentence, and a scene is a "sentence" of ${S_.tokens.length} words.`) }),
    el("div", { class: "note" }, L(`当前 token ${ti}（${tk.label}）用到的标签向量：`, `Tag vectors used by the current token ${ti} (${tk.label}):`) + (ti0 >= 0 && tk.kind !== "det" ? L(`（检测框的 token 会多一些，例如 token ${ti0}）`, ` (box tokens use more, e.g. token ${ti0})`) : "")),
    blocks);
}

/* The heading angle: from the detector's 8 corners to yaw, and why the model gets sin/cos. */
function yawCard(S_) {
  const card = el("div", { class: "card" });
  const Y = META.yaw_stats;
  card.append(el("h2", {}, L("朝向角 yaw：从 8 个角点到 sin / cos", "Heading angle yaw: from 8 corners to sin / cos")),
    el("div", { class: "explain", html: L(
      `检测器输出的不是 (x, y, z, l, w, h, yaw)，而是每个框的 <b>8 个角点</b>（底面 0–3，顶面 4–7）。按 V2V4Real/opencood 的约定，角点 0、1 在车头一侧，2、3 在车尾一侧，所以 2→1、3→0（以及顶面的 6→5、7→4）这 4 条边沿着车身长度方向、从车尾指向车头。
       <b>yaw = 车头方向与 x 轴（提问车正前方）的夹角</b>：0 = 朝正前方，+90°（+1.571 rad）= 朝右，±180° = 朝后（因为我们的 y 轴朝右）。`,
      `The detector does not output (x, y, z, l, w, h, yaw) but the <b>8 corners</b> of each box (bottom 0–3, top 4–7). By the V2V4Real/opencood convention, corners 0 and 1 are on the front side and 2 and 3 on the rear side, so the edges 2→1 and 3→0 (and 6→5, 7→4 on top) run along the car's length, from rear to front.
       <b>yaw = the angle between the car's heading and the x axis (straight ahead of the asker)</b>: 0 = straight ahead, +90° (+1.571 rad) = to the right, ±180° = backwards (our y axis points right).`) }));

  // (a) worked example with the real corners of this sample's boxes
  const C = S_.corners;
  if (C && Object.keys(C).length) {
    const slots = Object.keys(C).map(Number).sort((a, b) => a - b);
    if (state.yawBox === null || !C[state.yawBox]) state.yawBox = slots[0];
    const c = C[state.yawBox];
    const d = S_.dets.find((x) => x.frame === 1 && x.slot === state.yawBox);
    const edges = [[1, 2], [0, 3], [5, 6], [4, 7]].map(([a, b]) => { const dx = c[a][0] - c[b][0], dy = c[a][1] - c[b][1]; return { a, b, dx, dy, ang: Math.atan2(dy, dx) }; });
    const sx = sum(edges.map((e) => e.dx)), sy = sum(edges.map((e) => e.dy));
    const ours = Math.atan2(sy, sx), oc = mean(edges.map((e) => e.ang));
    const boxSel = el("select", { onchange: (e) => { state.yawBox = +e.target.value; renderToken(); } },
      slots.map((s) => { const dd = S_.dets.find((x) => x.frame === 1 && x.slot === s); return el("option", { value: s, selected: s === state.yawBox ? true : null }, `t box ${s} (${whoSaw(dd)}, yaw ${fmt(dd.box[6], 3)})`); }));
    const W = 300, H = 230, bc = c.slice(0, 4);
    const cx = mean(bc.map((p) => p[0])), cy = mean(bc.map((p) => p[1]));
    const span = Math.max(...bc.map((p) => Math.max(Math.abs(p[0] - cx), Math.abs(p[1] - cy)))) * 1.5;
    const sc = Math.min(W, H) / (2 * span);
    const P = (x, y) => [W / 2 + (y - cy) * sc, H / 2 - (x - cx) * sc];
    const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, style: "width:100%;max-width:340px;background:var(--surface-1);border:1px solid var(--grid);border-radius:8px" });
    svg.append(S("defs", {}, S("marker", { id: "yarr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, S("path", { d: "M0,0 L10,5 L0,10 z", fill: PAL["series-7"] }))));
    svg.append(S("polygon", { points: bc.map((p) => P(p[0], p[1]).join(",")).join(" "), fill: d.by_asker ? PAL["series-1"] : PAL["series-2"], "fill-opacity": 0.2, stroke: PAL.neutral }));
    for (const [a, b] of [[2, 1], [3, 0]]) { const [x1, y1] = P(bc[a][0], bc[a][1]), [x2, y2] = P(bc[b][0], bc[b][1]); svg.append(S("line", { x1, y1, x2, y2, stroke: PAL["series-7"], "stroke-width": 2.5, "marker-end": "url(#yarr)" })); }
    bc.forEach((p, i) => { const [x, y] = P(p[0], p[1]); svg.append(S("circle", { cx: x, cy: y, r: 4, fill: PAL["text-primary"] }), S("text", { x: x + 6, y: y - 6, style: `fill:${PAL["text-primary"]};font-weight:700` }, String(i))); });
    svg.append(S("text", { x: 6, y: 14 }, L("俯视：↑ x 朝前，→ y 朝右", "top view: ↑ x forward, → y right")), S("text", { x: 6, y: H - 6 }, L("紫色箭头 = 车尾→车头的长边", "purple arrows = long edges, rear → front")));
    const ctab = el("table", { style: "max-width:420px" }, el("tr", {}, el("th", {}, L("角点", "corner")), el("th", {}, "x"), el("th", {}, "y"), el("th", {}, "z")),
      c.map((p, i) => el("tr", {}, el("td", {}, `${i}${i < 4 ? L("（底）", " (bottom)") : L("（顶）", " (top)")}`), ...p.map((v) => el("td", {}, fmt(v, 3))))));
    card.append(el("h3", {}, L("① 真实例子：从检测器文件里的 8 个角点算 yaw", "① Real example: yaw from the 8 corners in the detector file")),
      el("div", { class: "controls" }, L("选一个当前帧的框：", "Pick a current-frame box: "), boxSel),
      el("div", { class: "grid2" }, el("div", {}, svg, ctab),
        el("div", {},
          el("div", { class: "formula" }, L("4 条长边的方向向量（车头角点 − 车尾角点）：\n", "Direction vectors of the 4 long edges (front corner − rear corner):\n") +
            edges.map((e) => `  ${L("角点", "corner ")}${e.a} − ${L("角点", "corner ")}${e.b} = (${fmt(e.dx, 3)}, ${fmt(e.dy, 3)})   ${L("单独的角度", "own angle")} atan2(${fmt(e.dy, 3)}, ${fmt(e.dx, 3)}) = ${fmt(e.ang, 4)} rad`).join("\n") +
            L(`\n\n我们的做法：先把 4 个向量相加，再求一次角度\n  和向量 = (${fmt(sx, 3)}, ${fmt(sy, 3)})\n  yaw = atan2(${fmt(sy, 3)}, ${fmt(sx, 3)}) = ${fmt(ours, 4)} rad = ${fmt(deg(ours), 2)}°`,
              `\n\nOur way: add the 4 vectors first, then take one angle\n  sum vector = (${fmt(sx, 3)}, ${fmt(sy, 3)})\n  yaw = atan2(${fmt(sy, 3)}, ${fmt(sx, 3)}) = ${fmt(ours, 4)} rad = ${fmt(deg(ours), 2)}°`) +
            L(`\nopencood 的做法：4 个角度直接取平均 = ${fmt(oc, 4)} rad`, `\nopencood's way: average the 4 angles = ${fmt(oc, 4)} rad`) +
            L(`\n数据里存的 yaw = ${fmt(d.box[6], 4)} rad`, `\nyaw stored in our data = ${fmt(d.box[6], 4)} rad`) +
            `\n\n→ sin(yaw) = ${fmt(Math.sin(ours), 4)}, cos(yaw) = ${fmt(Math.cos(ours), 4)}` + L("：这两个数就是 9 个输入里的 “sin yaw” 和 “cos yaw”。", ": these are the \"sin yaw\" and \"cos yaw\" among the 9 inputs.")),
          el("div", { class: "note" }, L("长度 = 4 条长边的平均长度，宽度 = 4 条短边的平均长度，中心 = 4 个对角点的平均，高 = 顶面和底面 z 之差。实现见 smallgot/data/geometry.py 的 corners_to_boxes。",
            "Length = mean of the 4 long edges, width = mean of the 4 short edges, centre = mean of 4 opposite corners, height = top z − bottom z. Code: corners_to_boxes in smallgot/data/geometry.py.")))));
  }

  // (b) interactive: why sin/cos, and why average vectors instead of angles.
  // The sliders are built once; dragging redraws only `out`, so the drag is not interrupted.
  const out = el("div", { class: "grid2" });
  const valA = el("span", {}), valB = el("span", {});
  const sl = (key, valEl) => el("input", { type: "range", min: -180, max: 180, step: 1, value: state[key], style: "width:240px",
    oninput: (e) => { state[key] = +e.target.value; drawDemo(); } });
  const sliders = el("div", {},
    el("div", { class: "controls" }, el("span", { class: "chip", style: `background:${PAL["series-1"]}` }), L("方向 A：", "Direction A: "), sl("yawA"), valA),
    el("div", { class: "controls" }, el("span", { class: "chip", style: `background:${PAL["series-2"]}` }), L("方向 B：", "Direction B: "), sl("yawB"), valB));
  function drawDemo() {
    valA.textContent = `${state.yawA}°`; valB.textContent = `${state.yawB}°`;
    const a = rad(state.yawA), b = rad(state.yawB);
    const rawDiff = Math.abs(a - b), scDist = Math.hypot(Math.sin(a) - Math.sin(b), Math.cos(a) - Math.cos(b));
    const trueDiff = Math.abs(wrap(a - b));
    const angAvg = (a + b) / 2, vecAvg = Math.atan2(Math.sin(a) + Math.sin(b), Math.cos(a) + Math.cos(b));
    const opposite = trueDiff > rad(179.5);
    const W2 = 260, R = 92;
    const dial = S("svg", { viewBox: `0 0 ${W2} ${W2}`, style: "width:100%;max-width:280px" });
    const O = W2 / 2, dir = (t, r) => [O + Math.sin(t) * r, O - Math.cos(t) * r];  // yaw 0 = up (x forward), +90° = right (y)
    dial.append(S("circle", { cx: O, cy: O, r: R, fill: "none", stroke: PAL.grid, "stroke-width": 1.5 }));
    [[0, L("0° 前", "0° fwd")], [90, L("+90° 右", "+90° right")], [-90, L("−90° 左", "−90° left")], [180, "±180°"]].forEach(([dg, t]) => { const [x, y] = dir(rad(dg), R + 18); dial.append(S("text", { x, y: y + 4, "text-anchor": "middle" }, t)); });
    const arrow = (t, color, width, dash) => { const [x, y] = dir(t, R - 6); dial.append(S("line", { x1: O, y1: O, x2: x, y2: y, stroke: color, "stroke-width": width, "stroke-dasharray": dash ? "5 4" : null, "stroke-linecap": "round" }), S("circle", { cx: x, cy: y, r: width + 1.5, fill: color })); };
    arrow(a, PAL["series-1"], 3); arrow(b, PAL["series-2"], 3);
    if (!opposite) { arrow(angAvg, PAL["div-pos"], 2, true); arrow(vecAvg, PAL["series-3"], 2); }
    const curve = [];
    for (let dgr = -180; dgr <= 180; dgr += 2) curve.push(dgr);
    const chart = lineChart({
      series: [{ name: L("原始角度 yaw (rad)", "raw angle yaw (rad)"), color: PAL.neutral, pts: curve.map((dg) => [dg, dg === -180 ? null : rad(dg)]) }, { name: "sin(yaw)", color: PAL["series-1"], pts: curve.map((dg) => [dg, Math.sin(rad(dg))]) }, { name: "cos(yaw)", color: PAL["series-2"], pts: curve.map((dg) => [dg, Math.cos(rad(dg))]) }],
      w: 560, h: 230, xLabel: L("朝向（度）", "heading (degrees)"), yLabel: L("给模型的数", "number given to the model"), yMin: -3.3, yMax: 3.3,
      vlines: [{ x: state.yawA, color: PAL["series-1"] }, { x: state.yawB, color: PAL["series-2"] }],
    });
    out.replaceChildren(
      el("div", {}, dial, legend([["A", PAL["series-1"]], ["B", PAL["series-2"]], [L("角度直接平均", "average of the angles"), PAL["div-pos"], "dash"], [L("向量平均（我们的做法）", "average of the vectors (ours)"), PAL["series-3"], "line"]])),
      el("div", {},
        el("table", {}, el("tr", {}, el("th", { class: "l" }, ""), el("th", {}, "A"), el("th", {}, "B"), el("th", { class: "l" }, L("A 与 B 的差距", "gap between A and B"))),
          el("tr", {}, el("td", { class: "l" }, L("真实方向差", "real difference in direction")), el("td", {}, `${state.yawA}°`), el("td", {}, `${state.yawB}°`), el("td", { class: "l" }, `${fmt(deg(trueDiff), 0)}°`)),
          el("tr", {}, el("td", { class: "l" }, L("只用 yaw（1 个数）", "yaw only (1 number)")), el("td", {}, fmt(a, 3)), el("td", {}, fmt(b, 3)), el("td", { class: "l" }, `|Δ| = ${fmt(rawDiff, 3)}`)),
          el("tr", {}, el("td", { class: "l" }, L("用 (sin, cos)（2 个数）", "(sin, cos) (2 numbers)")), el("td", {}, `(${fmt(Math.sin(a), 3)}, ${fmt(Math.cos(a), 3)})`), el("td", {}, `(${fmt(Math.sin(b), 3)}, ${fmt(Math.cos(b), 3)})`), el("td", { class: "l" }, `${L("距离", "distance")} = ${fmt(scDist, 3)}`)),
          el("tr", {}, el("td", { class: "l" }, L("角度直接平均", "average of the angles")), el("td", { colspan: 2 }, opposite ? "–" : `${fmt(deg(angAvg), 1)}°`), el("td", { class: "l" }, opposite ? L("两个方向正好相反，平均没有意义", "opposite directions: no meaningful average") : Math.abs(wrap(angAvg - vecAvg)) > 0.5 ? el("span", { class: "bad" }, L("方向反了！", "points the wrong way!")) : L("没问题", "fine"))),
          el("tr", {}, el("td", { class: "l" }, L("向量平均", "average of the vectors")), el("td", { colspan: 2 }, opposite ? "–" : `${fmt(deg(vecAvg), 1)}°`), el("td", { class: "l" }, opposite ? "–" : el("span", { class: "ok" }, L("正确", "correct"))))),
        chart,
        legend([[L("原始角度：在 ±180° 处从 +3.14 跳到 −3.14", "raw angle: jumps from +3.14 to −3.14 at ±180°"), PAL.neutral, "line"], ["sin(yaw)", PAL["series-1"], "line"], ["cos(yaw)", PAL["series-2"], "line"]])));
  }
  drawDemo();
  card.append(el("h3", {}, L("② 为什么不直接用 yaw，而用 sin 和 cos？（拖动两个滑块）", "② Why sin and cos instead of yaw itself? (drag the two sliders)")), sliders, out,
    el("div", { class: "explain", html: L(
      `默认的 A = 179°、B = −179° 几乎是同一个方向（只差 2°），但：
       <br>• <b>只用 yaw</b>：两个数是 +3.124 和 −3.124，差 6.25，网络会以为它们差别极大；而 0° 和 2° 只差 0.035。同样 2° 的差距，数值上差了 180 倍。这叫“环绕”（wrap-around）问题。
       <br>• <b>用 (sin, cos)</b>：方向在圆上连续变化，两个数也连续变化，179° 和 −179° 的 (sin, cos) 只相距 0.035，和 0° 与 2° 一样。每个方向恰好对应一对 (sin, cos)，需要时可以用 atan2(sin, cos) 还原 yaw。
       <br>• 而且 sin、cos 本来就在 −1 到 1 之间，和 x/50、y/50 这些缩放后的特征尺度一致，不需要再缩放。
       <br>• <b>为什么要“先平均向量、再求角度”</b>：同样的环绕问题也出现在求平均时。179° 和 −179° 直接平均得 0°，方向完全反了；把两个方向当成单位向量相加再求角度，得到 180°，是对的。从角点算 yaw 时要平均 4 条边，所以我们用向量平均。
       <br>在全部测试集 ${Y.boxes.toLocaleString()} 个检测框上，两种算法只有 <b>${Y.differ_01}</b> 个框相差超过 0.1 rad（有 ${Y.near_pi} 个框朝向在 ±172° 以外，但大部分 4 条边角度在 ±180° 的同一侧，不会出问题），所以这只是修掉一个罕见的边界 bug，对结果几乎没有影响。`,
      `The default A = 179° and B = −179° are almost the same direction (only 2° apart), but:
       <br>• <b>yaw alone</b>: the two numbers are +3.124 and −3.124, 6.25 apart, so the network sees them as very different, while 0° and 2° are only 0.035 apart. The same 2° gap gives numbers 180 times further apart. This is the wrap-around problem.
       <br>• <b>(sin, cos)</b>: as the direction moves round the circle, both numbers change smoothly. 179° and −179° are only 0.035 apart in (sin, cos), the same as 0° and 2°. Each direction has exactly one (sin, cos) pair, and yaw can be recovered with atan2(sin, cos).
       <br>• sin and cos are already between −1 and 1, on the same scale as the scaled features x/50, y/50, so they need no further scaling.
       <br>• <b>Why "average the vectors, then take the angle"</b>: the same wrap-around problem appears when averaging. Averaging 179° and −179° directly gives 0°, the opposite direction; adding the two directions as unit vectors and then taking the angle gives 180°, which is correct. Computing yaw from the corners averages 4 edges, so we average vectors.
       <br>Over all ${Y.boxes.toLocaleString()} detection boxes in the test split, the two formulas differ by more than 0.1 rad on only <b>${Y.differ_01}</b> boxes (${Y.near_pi} boxes face beyond ±172°, but for most of them all 4 edges fall on the same side of ±180°, so nothing goes wrong). So this only fixes a rare edge case and barely changes the results.`) }));
  return card;
}

/* ------------------------------------------------------------------ tab 2: Transformer */
function softmaxRow(scores, valid) {
  const mx = Math.max(...scores.filter((_, j) => valid[j]));
  const e = scores.map((s, j) => (valid[j] ? Math.exp(s - mx) : 0));
  const z = sum(e);
  return { e, w: e.map((v) => v / z), mx };
}
/* Small matrix picture for the step-through: real heatmap, or a grey box for a weight matrix we only show the shape of. */
function matBlock(label, mat, shape, opts = {}) {
  let body;
  if (mat) {
    const C = mat[0].length, R = mat.length;
    const cw = opts.cw || (C >= 256 ? 1 : C >= 128 ? 2 : C >= 32 ? 6 : 7), ch = opts.ch || 7;
    const m = absMax(flat(mat).filter((v) => v !== null));
    body = heatmap(mat, { cw, ch, rowValid: opts.rowValid, color: opts.color || ((v) => (v === null ? PAL.grid : divColor(v, m))), tipFn: opts.tipFn || ((i, j, v) => `${label} [${i}, ${j}] = <b>${v === null ? "−∞" : fmt(v, 3)}</b>`) });
    void R;
  } else {
    const [r, c] = opts.box;
    body = el("div", { style: `width:${c}px;height:${r}px;border:1.5px dashed ${PAL["text-secondary"]};border-radius:4px;display:flex;align-items:center;justify-content:center;font-size:11px;color:${PAL["text-secondary"]};text-align:center;padding:2px` }, L("学到的权重", "learned weights"));
  }
  return el("div", { style: "display:flex;flex-direction:column;align-items:center;gap:3px" },
    el("div", { style: "font-size:12.5px;font-weight:600" }, label), body, el("div", { class: "mono", style: "font-size:11.5px;color:var(--text-secondary)" }, shape));
}
const opSym = (t) => el("div", { style: "font-size:22px;color:var(--text-secondary);align-self:center;padding:0 4px" }, t);

let tfTimer = null;
function tfStepCard(S_, xin, Ly, hd, labels) {
  const T = S_.tokens.length, valid = S_.valid, R = T * 7;
  const Q = Ly.q[hd], K = Ly.k[hd], V = Ly.v[hd];
  const scores = Q.map((q) => K.map((k, j) => (valid[j] ? sum(q.map((v, d) => v * k[d])) / Math.sqrt(32) : null)));
  const headOut = Ly.attn[hd].map((w) => Array.from({ length: 32 }, (_, d) => sum(V.map((v, j) => w[j] * v[d]))));
  const concat = Ly.attn[0].map((_, i) => [0, 1, 2, 3].flatMap((hh) => Array.from({ length: 32 }, (_, d) => sum(Ly.v[hh].map((v, j) => Ly.attn[hh][i][j] * v[d])))));
  const attnColor = (v) => seqColor(Math.sqrt(v));
  const lt = (i, j, v, name) => `${name}: query ${labels[i]}<br>key ${labels[j]}<br><b>${v === null ? "−∞" : fmt(v, 3)}</b>`;
  const h = hd + 1, Tn = `${T}`;
  const steps = [
    [L("本层输入 X", "Layer input X"), L(`每行是一个 token（${T} 行），每列是一个维度（128 列）。灰色行是空位。`, `One row per token (${T} rows), one column per dimension (128). Grey rows are padding.`),
      [matBlock("X", xin, `${Tn} × 128`, { rowValid: valid })]],
    [L("① LayerNorm", "① LayerNorm"), L("每一行单独标准化：减去这一行的平均值、除以标准差，再乘 γ 加 β。只改数值大小，不在 token 之间交换信息。", "Each row is standardised on its own: subtract its mean, divide by its std, then scale by γ and add β. It only rescales; no information moves between tokens."),
      [matBlock("X", xin, `${Tn} × 128`, { rowValid: valid }), opSym("→"), matBlock("LN(X)", Ly.ln1, `${Tn} × 128`, { rowValid: valid })]],
    [L(`② 算出 Q、K、V（头 ${h}）`, `② Compute Q, K, V (head ${h})`), L("同一张表乘三个不同的权重矩阵。可以这样理解：Q = 每个 token 提出的“问题”（我想找什么），K = 每个 token 的“标签”（我是什么），V = 每个 token 准备交出去的“内容”。每个头只用 32 维。", "The same table is multiplied by three different weight matrices. Think of Q as each token's \"question\" (what am I looking for), K as its \"label\" (what am I), V as the \"content\" it hands over. Each head uses only 32 dims."),
      [matBlock("LN(X)", Ly.ln1, `${Tn} × 128`, { rowValid: valid }), opSym("×"), matBlock("W_Q / W_K / W_V", null, "128 × 32", { box: [128, 32] }), opSym("="),
        matBlock(`Q${h}`, Q, `${Tn} × 32`, { rowValid: valid }), matBlock(`K${h}`, K, `${Tn} × 32`, { rowValid: valid }), matBlock(`V${h}`, V, `${Tn} × 32`, { rowValid: valid })]],
    [L("③ 打分：Q × Kᵀ / √32", "③ Scores: Q × Kᵀ / √32"), L(`第 i 行第 j 列 = token i 的问题和 token j 的标签有多匹配（点积越大越匹配）。空位那几列设为 −∞（灰色）。`, `Row i, column j = how well token i's question matches token j's label (larger dot product = better match). Padding columns are −∞ (grey).`),
      [matBlock(`Q${h}`, Q, `${Tn} × 32`, { rowValid: valid }), opSym("×"), matBlock(`K${h}ᵀ`, K[0].map((_, d) => K.map((r) => r[d])), `32 × ${Tn}`, { cw: 7, ch: 6 }), opSym("÷ √32 ="),
        matBlock(L("分数", "scores"), scores, `${Tn} × ${Tn}`, { rowValid: valid, tipFn: (i, j, v) => lt(i, j, v, L("分数", "score")) })]],
    [L("④ softmax：分数变成权重", "④ softmax: scores become weights"), L("每一行单独做 softmax：全部变成正数，并且一行加起来等于 1。分数高的拿到大部分权重。", "softmax on each row: every value becomes positive and each row sums to 1. High scores take most of the weight."),
      [matBlock(L("分数", "scores"), scores, `${Tn} × ${Tn}`, { rowValid: valid, tipFn: (i, j, v) => lt(i, j, v, L("分数", "score")) }), opSym("→"),
        matBlock(L("权重 A", "weights A"), Ly.attn[hd], `${Tn} × ${Tn}`, { rowValid: valid, color: attnColor, tipFn: (i, j, v) => lt(i, j, v, L("权重", "weight")) })]],
    [L("⑤ 按权重混合内容：A × V", "⑤ Mix the contents by weight: A × V"), L("token i 的新内容 = 所有 token 的 V 按第 i 行权重加起来。4 个头各做一遍，拼回 128 维。", "Token i's new content = every token's V added up with row i's weights. All 4 heads do this and are joined back into 128 dims."),
      [matBlock(L("权重 A", "weights A"), Ly.attn[hd], `${Tn} × ${Tn}`, { rowValid: valid, color: attnColor, tipFn: (i, j, v) => lt(i, j, v, L("权重", "weight")) }), opSym("×"), matBlock(`V${h}`, V, `${Tn} × 32`, { rowValid: valid }), opSym("="),
        matBlock(L(`头 ${h} 输出`, `head ${h} out`), headOut, `${Tn} × 32`, { rowValid: valid }), opSym("⇒"), matBlock(L("4 头拼接", "4 heads joined"), concat, `${Tn} × 128`, { rowValid: valid })]],
    [L("⑥ 乘 W_O，再加回输入（残差）", "⑥ Multiply by W_O, add the input back (residual)"), L("W_O 把 4 个头的结果混在一起。然后加上本层输入 X：注意力只负责算“要改多少”。", "W_O mixes the 4 heads' results. Then the layer input X is added: attention only computes \"how much to change\"."),
      [matBlock(L("4 头拼接", "4 heads joined"), concat, `${Tn} × 128`, { rowValid: valid }), opSym("×"), matBlock("W_O", null, "128 × 128", { box: [128, 128] }), opSym("="),
        matBlock(L("注意力输出", "attention out"), Ly.attn_out, `${Tn} × 128`, { rowValid: valid }), opSym("+"), matBlock("X", xin, `${Tn} × 128`, { rowValid: valid }), opSym("="), matBlock("X′", Ly.after_attn, `${Tn} × 128`, { rowValid: valid })]],
    [L("⑦⑧ LayerNorm + 前馈网络", "⑦⑧ LayerNorm + feed-forward"), L("每个 token 单独过一个两层小网络 128 → 256（GELU）→ 128，和第 1 步的小 MLP 是同一种结构。这里 token 之间不交流，只是各自“消化”刚收到的信息。", "Each token alone goes through a two-layer network 128 → 256 (GELU) → 128, the same kind of small MLP as in step 1. Tokens do not talk here; each one \"digests\" what it just received."),
      [matBlock("LN(X′)", Ly.ln2, `${Tn} × 128`, { rowValid: valid }), opSym("×"), matBlock("W_ff1", null, "128 × 256", { box: [128, 128] }), opSym("GELU →"),
        matBlock(L("隐藏层", "hidden"), Ly.ff_hidden, `${Tn} × 256`, { rowValid: valid }), opSym("×"), matBlock("W_ff2", null, "256 × 128", { box: [128, 64] }), opSym("="), matBlock(L("前馈输出", "FF out"), Ly.ff_out, `${Tn} × 128`, { rowValid: valid })]],
    [L("⑨ 再加残差 = 本层输出", "⑨ Add the residual again = layer output"), L(`形状还是 ${T} × 128，和输入一样，所以可以直接送进下一层。3 层重复同样的计算。`, `Still ${T} × 128, the same shape as the input, so it goes straight into the next layer. The 3 layers repeat the same computation.`),
      [matBlock("X′", Ly.after_attn, `${Tn} × 128`, { rowValid: valid }), opSym("+"), matBlock(L("前馈输出", "FF out"), Ly.ff_out, `${Tn} × 128`, { rowValid: valid }), opSym("="), matBlock(L("本层输出", "layer output"), Ly.out, `${Tn} × 128`, { rowValid: valid })]],
  ];
  void R;
  if (state.tfStep === undefined) state.tfStep = 0;
  const title = el("h3", {}), text = el("div", { class: "explain" }), stage = el("div", { style: "display:flex;flex-wrap:wrap;gap:8px;align-items:flex-start;overflow-x:auto;padding:6px 0" });
  const dots = el("span", { class: "seg" });
  const playBtn = el("button", {}, "");
  const stop = () => { if (tfTimer) { clearInterval(tfTimer); tfTimer = null; } playBtn.textContent = L("▶ 自动播放", "▶ Play"); };
  const draw = () => {
    const [t, x, kids] = steps[state.tfStep];
    title.textContent = `${L("第", "Step")} ${state.tfStep + 1} / ${steps.length}${L(" 步：", ": ")}${t}`;
    text.textContent = x;
    stage.replaceChildren(...kids);
    dots.replaceChildren(...steps.map((_, i) => el("button", { class: i === state.tfStep ? "on" : null, onclick: () => { stop(); state.tfStep = i; draw(); } }, String(i + 1))));
  };
  const go = (d) => { state.tfStep = (state.tfStep + d + steps.length) % steps.length; draw(); };
  playBtn.addEventListener("click", () => { if (tfTimer) stop(); else { tfTimer = setInterval(() => { if (!document.body.contains(playBtn)) return stop(); go(1); }, 2600); playBtn.textContent = L("⏸ 暂停", "⏸ Pause"); } });
  stop();
  draw();
  return el("div", { class: "card" },
    el("h2", {}, L(`一层 Transformer 逐步演示（第 ${state.layer + 1} 层，头 ${h}，真实数据）`, `One Transformer layer, step by step (layer ${state.layer + 1}, head ${h}, real data)`)),
    el("div", { class: "controls" }, el("button", { onclick: () => { stop(); go(-1); } }, L("◀ 上一步", "◀ Back")), dots, el("button", { onclick: () => { stop(); go(1); } }, L("下一步 ▶", "Next ▶")), playBtn,
      el("span", { class: "explain" }, L("　每个色块都是真实矩阵（悬停看数值）；虚线框只画出权重矩阵的形状。", "   Every coloured block is a real matrix (hover for values); dashed boxes only show a weight matrix's shape."))),
    title, text, stage);
}

/* One query: score -> weight -> what it collects. */
function tfQueryCard(S_, Ly, hd, qi, labels) {
  const valid = S_.valid, Q = Ly.q[hd], K = Ly.k[hd], V = Ly.v[hd];
  const scores = K.map((k, j) => (valid[j] ? sum(Q[qi].map((v, d) => v * k[d])) / Math.sqrt(32) : null));
  const w = Ly.attn[hd][qi];
  const order = scores.map((s, j) => j).filter((j) => valid[j]).sort((a, b) => w[b] - w[a]);
  const sMax = absMax(scores.filter((s) => s !== null));
  const headOut = Array.from({ length: 32 }, (_, d) => sum(V.map((v, j) => w[j] * v[d])));
  const mv = absMax(flat(order.slice(0, 4).map((j) => V[j].map((v) => v * w[j]))).concat(headOut));
  const bar = (v, m, color, width = 130) => el("span", { style: "display:inline-flex;align-items:center;gap:4px" },
    el("span", { style: `display:inline-block;width:${width}px;height:10px;position:relative;background:var(--surface-2);border-radius:2px` },
      el("span", { style: `position:absolute;top:0;height:10px;border-radius:2px;background:${color};${v >= 0 ? `left:${width / 2}px;width:${v / m * width / 2}px` : `left:${width / 2 + v / m * width / 2}px;width:${-v / m * width / 2}px`}` })));
  const wbar = (v) => el("span", { style: `display:inline-block;height:10px;border-radius:2px;width:${Math.max(1, v * 160)}px;background:${PAL["series-7"]}` });
  const tbl = el("table", {}, el("tr", {}, el("th", { class: "l" }, L("被问的 token（key）", "token asked (key)")), el("th", {}, L("③ 分数", "③ score")), el("th", { class: "l" }, ""), el("th", {}, L("④ 权重", "④ weight")), el("th", { class: "l" }, "")),
    order.map((j) => el("tr", { class: "click" + (j === state.key ? " sel" : ""), onclick: () => { state.key = j; renderTF(); } },
      el("td", { class: "l" }, labels[j]), el("td", {}, fmt(scores[j], 2)), el("td", { class: "l" }, bar(scores[j], sMax, scores[j] >= 0 ? PAL["div-pos"] : PAL["div-neg"])),
      el("td", {}, fmt(w[j], 3)), el("td", { class: "l" }, wbar(w[j])))));
  const rest = order.slice(4), restW = sum(rest.map((j) => w[j]));
  const restVec = Array.from({ length: 32 }, (_, d) => sum(rest.map((j) => w[j] * V[j][d])));
  const mixRows = [
    ...order.slice(0, 4).map((j) => [`${fmt(w[j], 3)} × V(${labels[j]})`, V[j].map((v) => v * w[j])]),
    [L(`其余 ${rest.length} 个 token（权重和 ${fmt(restW, 3)}）`, `the other ${rest.length} tokens (weights sum to ${fmt(restW, 3)})`), restVec],
    [L(`= token ${qi} 在头 ${hd + 1} 收到的内容`, `= what token ${qi} receives in head ${hd + 1}`), headOut],
  ];
  return el("div", { class: "card" },
    el("h3", {}, L(`只看一个 token：token ${qi}（${S_.tokens[qi].label}）在第 ${state.layer + 1} 层、头 ${hd + 1} 里“问了谁、拿到了什么”`, `One token only: whom token ${qi} (${S_.tokens[qi].label}) asks in layer ${state.layer + 1}, head ${hd + 1}, and what it gets`)),
    el("div", { class: "explain" }, L("比喻：token 拿着自己的问题 q 去和每个 token 的标签 k 对一对（③ 分数），把分数换成“注意力份额”（④ 权重，加起来 = 1），再按份额把各个 token 的内容 v 收集起来（⑤）。在下面的注意力热图或俯视图里点击可以换一个 token。",
      "Analogy: the token takes its question q and compares it with every token's label k (③ score), turns the scores into shares of attention (④ weights, summing to 1), then collects each token's content v according to its share (⑤). Click in the attention heatmap or the top view below to pick another token.")),
    el("div", { class: "grid2" },
      el("div", { class: "scroll", style: "max-height:420px" }, tbl),
      el("div", {}, el("h3", {}, L("⑤ 按权重收集内容（每行 32 维）", "⑤ Collect the contents by weight (32 dims per row)")),
        el("div", { class: "pipeline" }, mixRows.map(([name, vec]) => el("div", { class: "stage" }, el("div", { class: "name" }, name), strip(vec, { max: mv, width: 384 })))),
        el("div", { class: "note" }, L("所有行用同一个颜色刻度：权重大的 token 颜色深，对结果影响大；权重接近 0 的几乎不留痕迹。", "All rows share one colour scale: tokens with large weights are strongly coloured and shape the result; tokens with weights near 0 leave almost no trace.")))));
}

/* For the current query, the top tokens it attends to in every layer x head. */
function tfSummaryCard(S_, qi, labels) {
  const valid = S_.valid;
  const grid = el("div", { style: "display:grid;grid-template-columns:70px repeat(4, minmax(0,1fr));gap:6px;font-size:12px" });
  grid.append(el("div"), ...[0, 1, 2, 3].map((hh) => el("div", { style: "font-weight:600;text-align:center" }, L(`头 ${hh + 1}`, `head ${hh + 1}`))));
  for (let l = 0; l < 3; l++) {
    grid.append(el("div", { style: "font-weight:600;align-self:center" }, L(`第 ${l + 1} 层`, `layer ${l + 1}`)));
    for (let hh = 0; hh < 4; hh++) {
      const w = S_.layers[l].attn[hh][qi];
      const top = w.map((v, j) => [v, j]).filter(([, j]) => valid[j]).sort((a, b) => b[0] - a[0]).slice(0, 3);
      const on = l === state.layer && hh === state.head;
      grid.append(el("div", { class: "click", style: `border:1.5px solid ${on ? PAL["series-1"] : PAL.grid};border-radius:6px;padding:4px 6px;cursor:pointer`, onclick: () => { state.layer = l; state.head = hh; renderTF(); } },
        top.map(([v, j]) => el("div", { style: "display:flex;align-items:center;gap:4px;white-space:nowrap;overflow:hidden" },
          el("span", { style: `display:inline-block;width:${Math.max(2, v * 50)}px;height:8px;border-radius:2px;background:${PAL["series-7"]};flex:none` }),
          el("span", { class: "mono" }, fmt(v, 2)), el("span", {}, labels[j])))));
    }
  }
  return el("div", { class: "card" },
    el("h3", {}, L(`token ${qi}（${S_.tokens[qi].label}）在 3 层 × 4 个头里最关注的 3 个 token`, `The 3 tokens that token ${qi} (${S_.tokens[qi].label}) attends to most, in each of the 3 layers × 4 heads`)),
    el("div", { class: "explain" }, L("不同的头会学着关注不同的东西（例如自己、同一个框的上一帧、附近的车）。点击一个格子切换到那一层、那个头。", "Different heads learn to attend to different things (for example the token itself, the same box at the previous frame, nearby cars). Click a cell to switch to that layer and head.")),
    grid);
}

/* Softmax with real numbers, next to the absolute-value normalisation. */
function tfSoftmaxCard(S_, Ly, hd, qi, labels) {
  const valid = S_.valid, Q = Ly.q[hd], K = Ly.k[hd];
  const js = S_.tokens.map((_, j) => j).filter((j) => valid[j]);
  const s = js.map((j) => sum(Q[qi].map((v, d) => v * K[j][d])) / Math.sqrt(32));
  const e = s.map(Math.exp), Z = sum(e), a = e.map((v) => v / Z);
  const absv = s.map(Math.abs), absZ = sum(absv);
  const best = a.indexOf(Math.max(...a)), neg = s.indexOf(Math.min(...s));
  const tbl = el("table", { style: "max-width:760px" },
    el("tr", {}, el("th", { class: "l" }, L("token j", "token j")), el("th", { html: L("分数 <i>s<sub>ij</sub></i>", "score <i>s<sub>ij</sub></i>") }), el("th", { html: "e<sup><i>s</i></sup>" }), el("th", { html: L("softmax：e<sup><i>s</i></sup> / Σ", "softmax: e<sup><i>s</i></sup> / Σ") }), el("th", { html: L("对比：|<i>s</i>| / Σ|<i>s</i>|", "compare: |<i>s</i>| / Σ|<i>s</i>|") })),
    js.map((j, r) => el("tr", { class: r === best ? "sel" : null }, el("td", { class: "l" }, labels[j]), el("td", {}, fmt(s[r], 3)), el("td", {}, fmt(e[r], 3)), el("td", {}, el("b", {}, fmt(a[r], 3))), el("td", { style: r === neg ? `color:${PAL["div-pos"]}` : null }, fmt(absv[r] / absZ, 3)))),
    el("tr", {}, el("td", { class: "l" }, L("合计", "sum")), el("td", {}, ""), el("td", {}, `Σ = ${fmt(Z, 3)}`), el("td", {}, fmt(sum(a), 3)), el("td", {}, "1.000")));
  return el("div", { class: "card" },
    el("h3", {}, L(`用真实数字算一次 softmax（token ${qi} 作为“提问者”，第 ${state.layer + 1} 层，头 ${hd + 1}）`, `Softmax with real numbers (token ${qi} asking, layer ${state.layer + 1}, head ${hd + 1})`), lecTag()),
    el("div", { class: "explain", html: L(
      `softmax 之前是一列任意的实数（这里是 token ${qi} 给每个有效 token 打的分数 <i>s<sub>ij</sub></i>，有正有负）。要把它变成概率 / 权重，一个直接的想法是 |<i>v<sub>i</sub></i>| / Σ|<i>v</i>|，问题是<b>绝对值很大的负数反而得到很大的概率</b>；改用 e<sup><i>v</i></sup> 就都是正数，而且分数越大权重越大。
       表格最右列是用绝对值的错误做法：标红的那行分数最低（${fmt(s[neg], 2)}），却分到了 ${fmt(absv[neg] / absZ, 3)}；softmax 只给它 ${fmt(a[neg], 3)}。
       在分类题里 softmax 的输出是“属于每一类的概率”；在这里它的输出是“token ${qi} 应该从每个 token 那里拿多少信息”。同一个函数，两种用法。`,
      `Before softmax there is a column of arbitrary real numbers (here, the scores <i>s<sub>ij</sub></i> that token ${qi} gives every valid token, positive and negative). To turn them into probabilities / weights, an obvious first try is |<i>v<sub>i</sub></i>| / Σ|<i>v</i>|, which has a problem: <b>a negative number with a large magnitude gets a large probability</b>. Using e<sup><i>v</i></sup> instead makes every value positive, and a larger score always gets a larger weight.
       The right-most column is the absolute-value approach: the red row has the lowest score (${fmt(s[neg], 2)}) yet gets ${fmt(absv[neg] / absZ, 3)}; softmax gives it only ${fmt(a[neg], 3)}.
       In a classification question the softmax output is "the probability of each class"; here it is "how much information token ${qi} should take from each token". Same function, two uses.`) }),
    el("div", { class: "scroll", style: "max-height:380px" }, tbl),
    el("div", { class: "note" }, L(`加粗高亮的行 = 权重最大的 token（${labels[js[best]]}）。在下面的注意力热图里点别的行可以换一个提问的 token。`, `Highlighted row = the token with the largest weight (${labels[js[best]]}). Click another row in the attention heatmap below to change the asking token.`)));
}

function renderTF() {
  const S_ = state.S, root = $("#tab-tf");
  root.innerHTML = "";
  if (tfTimer) { clearInterval(tfTimer); tfTimer = null; }
  const T = S_.tokens.length, Ly = S_.layers[state.layer], hd = state.head;
  const qi = clamp(state.query, 0, T - 1), kj = clamp(state.key, 0, T - 1), valid = S_.valid;
  const xin = state.layer === 0 ? S_.tokens.map((t) => t.token) : S_.layers[state.layer - 1].out;
  const labels = S_.tokens.map((t, i) => `${i} ${t.label}`);
  const nPar = META.params.encoder["Transformer layer 1"].toLocaleString();
  const sub = (v, i_) => `<b>${v}</b><sub><i>${i_}</i></sub>`;
  root.append(el("div", { class: "card" }, el("h2", {}, L("第 2 步：Transformer——让 token 之间互相交换信息", "Step 2: the Transformer, which lets the tokens exchange information"), newTag()),
    el("div", { class: "explain", html: L(
      `到第 1 步为止，每个 token 只知道它自己那个框，不知道周围还有谁。Transformer 每一层做两件事，重复 3 层，形状一直是 ${T} × 128（每个 token 一个 128×1 的列向量）：
       <br><b>(A) 注意力</b>：每个 token 提一个“问题” <b>q</b>，每个 token 也有一个“标签” <b>k</b> 和一份“内容” <b>v</b>。拿问题和所有标签比一比打分，用 softmax 把分数变成权重，再按权重把大家的内容收集过来。
       <br><b>(B) 前馈网络</b>：每个 token 单独过一个两层小网络（128 → 256 → 128），“消化”刚收到的信息。`,
      `After step 1 each token knows only its own box, not who else is around. Each Transformer layer does two things, repeated for 3 layers; the shape stays ${T} × 128 (a 128×1 column vector per token):
       <br><b>(A) Attention</b>: each token asks a "question" <b>q</b>, and each token also has a "label" <b>k</b> and some "content" <b>v</b>. The question is compared with every label to get scores, softmax turns the scores into weights, and everyone's content is collected by those weights.
       <br><b>(B) Feed-forward network</b>: each token alone goes through a two-layer network (128 → 256 → 128) to "digest" what it just received.`) }),
    el("h3", {}, L("(A) 注意力：对第 i 个 token", "(A) Attention, for token i"), newTag()),
    eq([[sub("q", "i"), "32×1"], "=", [mW("W") + "<sub>Q</sub>", "32×128"], [sub("x", "i"), "128×1"], "+", [vz("b") + "<sub>Q</sub>", "32×1"]], L("“问题”。<b>k</b>、<b>v</b> 也一样算，只是换成 <i>W</i><sub>K</sub>、<i>W</i><sub>V</sub>。就是 z = Wx + b，只是没有激活函数。", "the \"question\". <b>k</b> and <b>v</b> are computed the same way with <i>W</i><sub>K</sub>, <i>W</i><sub>V</sub>. This is z = Wx + b, just without an activation.")),
    eq([["<i>s<sub>ij</sub></i>", "1×1"], "=", [sub("q", "i") + "<sup>T</sup> " + sub("k", "j") + " / √32", "(1×32)(32×1)"]], L("打分：问题 <b>q</b><sub><i>i</i></sub> 和标签 <b>k</b><sub><i>j</i></sub> 有多匹配（点积越大越匹配）。", "score: how well question <b>q</b><sub><i>i</i></sub> matches label <b>k</b><sub><i>j</i></sub> (larger dot product = better match).")),
    eq([["α<sub><i>ij</i></sub>", "1×1"], "=", ["e<sup><i>s<sub>ij</sub></i></sup> / Σ<sub><i>m</i></sub> e<sup><i>s<sub>im</sub></i></sup>", ""]], L("就是 <b>softmax</b>：分数变成正数、加起来等于 1 的权重。下面有用真实数字算的例子。", "exactly a <b>softmax</b>: the scores become positive weights that add up to 1. A worked example with real numbers is below.")),
    eq([[sub("o", "i"), "32×1"], "=", ["Σ<sub><i>j</i></sub> α<sub><i>ij</i></sub> " + sub("v", "j"), "32×1"]], L("按权重收集所有 token 的内容，这就是 token <i>i</i> 收到的新信息。", "collect every token's content by weight: this is the new information token <i>i</i> receives.")),
    el("h3", {}, L("(B) 前馈网络：每个 token 单独算", "(B) Feed-forward network, for each token alone"), lecTag()),
    eq([[vz("a"), "256×1"], "=", ["<i>g</i>(", ""], [mW("W") + "<sub>1</sub>", "256×128"], [sub("x", "i"), "128×1"], "+", [vz("b") + "<sub>1</sub>)", "256×1"]], L("<i>g</i> = GELU，和第 1 步的网络完全同一种结构。", "<i>g</i> = GELU; the same kind of network as in step 1.")),
    eq([[sub("y", "i"), "128×1"], "=", [mW("W") + "<sub>2</sub>", "128×256"], [vz("a"), "256×1"], "+", [vz("b") + "<sub>2</sub>", "128×1"]]),
    extra(L("完整的计算顺序（LayerNorm、残差连接、4 个头、W_O）", "the full order of computation (LayerNorm, residual connections, 4 heads, W_O)"),
      el("div", { class: "explain", html: L(`每层输入 <b>${T} × 128</b>，输出也是 <b>${T} × 128</b>（形状不变，内容更新）。我们用的是 pre-norm 写法（PyTorch <code>norm_first=True</code>）：
      <br>① <b>LayerNorm</b>：把每个 token 的 128 个数标准化（减均值、除标准差，再乘/加可学习的 γ、β）。
      <br>② <b>Q、K、V</b>：每个 token 乘三个 128×128 矩阵得到 Query、Key、Value，再各切成 4 份（4 个头），每头 32 维。
      <br>③ <b>注意力分数</b> = q<sub>i</sub>·k<sub>j</sub> / √32：token i 对 token j "有多相关"；空位的分数设为 −∞。
      <br>④ <b>softmax</b>：每行分数变成和为 1 的权重。⑤ 每头输出 = Σ<sub>j</sub> 权重<sub>ij</sub> × v<sub>j</sub>（32 维）；4 头拼回 128 维，再乘 W<sub>O</sub>（128×128）。
      <br>⑥ <b>残差</b>：加回本层输入。⑦ 再 LayerNorm，⑧ <b>前馈网络</b>：每个 token 单独过 128→256（GELU）→128。⑨ 再加残差，得到本层输出。
      <br>每层参数 ${nPar} 个；三层结构相同、权重不同。第 3 层之后还有一个 LayerNorm，得到编码器输出。
      <br>下方所有数字都是用 checkpoint 权重<b>手算</b>的，并与 PyTorch 自己的输出核对过（最大差 ${S_.check_err.toExponential(1)}）。`,
        `Each layer takes <b>${T} × 128</b> in and gives <b>${T} × 128</b> out (same shape, updated content). We use the pre-norm form (PyTorch <code>norm_first=True</code>):
      <br>① <b>LayerNorm</b>: standardise each token's 128 numbers (subtract the mean, divide by the std, then scale/shift by learned γ, β).
      <br>② <b>Q, K, V</b>: each token is multiplied by three 128×128 matrices to get Query, Key, Value; each is cut into 4 parts (4 heads) of 32 dims.
      <br>③ <b>Attention score</b> = q<sub>i</sub>·k<sub>j</sub> / √32: how relevant token j is to token i; padding gets −∞.
      <br>④ <b>softmax</b>: each row of scores becomes weights that sum to 1. ⑤ Head output = Σ<sub>j</sub> weight<sub>ij</sub> × v<sub>j</sub> (32 dims); the 4 heads are joined back to 128 dims and multiplied by W<sub>O</sub> (128×128).
      <br>⑥ <b>Residual</b>: add the layer input back. ⑦ LayerNorm again. ⑧ <b>Feed-forward</b>: each token alone goes 128→256 (GELU)→128. ⑨ Add the residual again → layer output.
      <br>${nPar} parameters per layer; the three layers have the same structure but different weights. A final LayerNorm after layer 3 gives the encoder output.
      <br>Every number below was <b>recomputed by hand</b> from the checkpoint weights and checked against PyTorch's own output (max difference ${S_.check_err.toExponential(1)}).`) }),
      el("div", { class: "explain", html: L("<b>为什么要这些？</b>LayerNorm 把每个 token 的数值缩放到差不多的大小，训练更稳定；残差连接（加回输入）让每层只需要学“改多少”，深一点的网络也好训练；4 个头 = 同时做 4 套独立的 (A)，每套 32 维，各自可以关注不同的东西，最后拼回 128 维再乘 <i>W</i><sub>O</sub>。",
        "<b>Why these?</b> LayerNorm rescales each token's numbers to a similar size, which makes training more stable; residual connections (adding the input back) mean each layer only learns \"how much to change\", so deeper networks train well; 4 heads = 4 independent copies of (A) running side by side, 32 dims each, each free to attend to different things; they are joined back into 128 dims and multiplied by <i>W</i><sub>O</sub>.") })),
    el("div", { class: "controls" }, L("层：", "Layer: "), seg(3, state.layer, (i) => { state.layer = i; renderTF(); }, (i) => L(`第 ${i + 1} 层`, `Layer ${i + 1}`)),
      L("　注意力头：", "   Head: "), seg(4, hd, (i) => { state.head = i; renderTF(); }, (i) => L(`头 ${i + 1}`, `Head ${i + 1}`)),
      el("span", { class: "explain" }, L(`　当前 query：token ${qi}（${S_.tokens[qi].label}），key：token ${kj}（${S_.tokens[kj].label}）`, `   query: token ${qi} (${S_.tokens[qi].label}), key: token ${kj} (${S_.tokens[kj].label})`)))));

  root.append(tfSoftmaxCard(S_, Ly, hd, qi, labels));
  root.append(tfStepCard(S_, xin, Ly, hd, labels));
  root.append(tfQueryCard(S_, Ly, hd, qi, labels));
  root.append(tfSummaryCard(S_, qi, labels));

  const A = Ly.attn[hd], row = A[qi];
  const cell = Math.max(9, Math.min(16, Math.floor(560 / T)));
  const top = row.map((w, j) => [w, j]).filter(([, j]) => valid[j]).sort((a, b) => b[0] - a[0]).slice(0, 8);
  root.append(el("div", { class: "grid2" },
    el("div", { class: "card" }, el("h3", {}, L(`第 ${state.layer + 1} 层 · 头 ${hd + 1} 的注意力权重（${T} × ${T}）`, `Layer ${state.layer + 1} · head ${hd + 1} attention weights (${T} × ${T})`)),
      el("div", { class: "explain" }, L("第 i 行 = token i 去“看”各个 token 的权重（每行和为 1）。颜色越深权重越大。点击格子选 query（行）和 key（列）；灰色行是空位。", "Row i = how much token i \"looks at\" each token (each row sums to 1). Darker = larger. Click a cell to pick the query (row) and key (column); grey rows are padding.")),
      heatmap(A, { cw: cell, ch: cell, color: (v) => seqColor(Math.sqrt(v)), rowLabels: labels, selRow: qi, rowValid: valid, onRow: (i) => { state.query = i; renderTF(); }, onCell: (i, j) => { state.query = i; state.key = j; renderTF(); }, tipFn: (i, j, v) => `query ${labels[i]}<br>key ${labels[j]}<br>${L("权重", "weight")} <b>${fmt(v, 4)}</b>` })),
    el("div", { class: "card" }, el("h3", {}, L(`token ${qi} 在看谁（紫线越粗权重越大）`, `Who token ${qi} looks at (thicker purple line = larger weight)`)),
      bev(S_, { showPrev: true, hl: new Set([qi]), attn: { from: qi, w: row }, onBox: (i) => { state.query = i; renderTF(); } }),
      el("table", {}, el("tr", {}, el("th", { class: "l" }, L("被看的 token", "token looked at")), el("th", {}, L("权重", "weight")), el("th", { class: "l" }, "")),
        top.map(([w, j]) => el("tr", { class: "click", onclick: () => { state.key = j; renderTF(); } }, el("td", { class: "l" }, labels[j]), el("td", {}, fmt(w, 3)), el("td", { class: "l" }, el("span", { class: "bar", style: `width:${w * 160}px;background:${PAL["series-7"]}` }))))))));

  const q = Ly.q[hd][qi], kv = Ly.k[hd][kj], prods = q.map((v, i) => v * kv[i]), dot = sum(prods);
  const scores = Ly.k[hd].map((kk) => sum(q.map((v, i) => v * kk[i])) / Math.sqrt(32));
  const sm = softmaxRow(scores, valid);
  const headOut = Array.from({ length: 32 }, (_, d) => sum(Ly.v[hd].map((vv, j) => sm.w[j] * vv[d])));
  const mq = absMax([...q, ...kv]);
  const tops = scores.map((s, j) => [s, j]).filter(([, j]) => valid[j]).sort((a, b) => b[0] - a[0]).slice(0, 6);
  const stg = (name, node, sub) => el("div", { class: "stage" }, el("div", { class: "name" }, name, sub ? el("small", {}, sub) : null), node);
  root.append(el("div", { class: "card" }, el("h3", {}, L(`手算一个注意力权重：query = token ${qi}，key = token ${kj}，头 ${hd + 1}`, `One attention weight by hand: query = token ${qi}, key = token ${kj}, head ${hd + 1}`)),
    stg(L(`q（token ${qi}，32 维）`, `q (token ${qi}, 32 dims)`), strip(q, { max: mq, width: 512, title: "q " })),
    stg(L(`k（token ${kj}，32 维）`, `k (token ${kj}, 32 dims)`), strip(kv, { max: mq, width: 512, title: "k " })),
    stg(L("逐位相乘 q×k", "element-wise q×k"), strip(prods, { width: 512, title: "q×k " })),
    el("div", { class: "formula" }, L(
      `点积 q·k = ${prods.slice(0, 3).map((v) => fmt(v, 3)).join(" + ")} + … （共 32 项）= ${fmt(dot, 3)}\n分数 = ${fmt(dot, 3)} / √32 = ${fmt(dot, 3)} / 5.657 = ${fmt(dot / Math.sqrt(32), 3)}\nsoftmax：权重 = exp(分数 − 最大分数) / Σ exp(…)　（这一行最大分数 ${fmt(sm.mx, 3)}，Σ = ${fmt(sum(sm.e), 3)}）\n       = exp(${fmt(scores[kj] - sm.mx, 3)}) / ${fmt(sum(sm.e), 3)} = ${fmt(sm.w[kj], 4)}　　模型实际权重：${fmt(A[qi][kj], 4)}`,
      `dot product q·k = ${prods.slice(0, 3).map((v) => fmt(v, 3)).join(" + ")} + … (32 terms) = ${fmt(dot, 3)}\nscore = ${fmt(dot, 3)} / √32 = ${fmt(dot, 3)} / 5.657 = ${fmt(dot / Math.sqrt(32), 3)}\nsoftmax: weight = exp(score − max score) / Σ exp(…)   (row max ${fmt(sm.mx, 3)}, Σ = ${fmt(sum(sm.e), 3)})\n       = exp(${fmt(scores[kj] - sm.mx, 3)}) / ${fmt(sum(sm.e), 3)} = ${fmt(sm.w[kj], 4)}    the model's own weight: ${fmt(A[qi][kj], 4)}`)),
    el("table", { style: "margin-top:8px;max-width:640px" }, el("tr", {}, el("th", { class: "l" }, L("分数最高的 key", "keys with the highest score")), el("th", {}, L("分数 q·k/√32", "score q·k/√32")), el("th", {}, L("exp(分数−最大)", "exp(score−max)")), el("th", {}, L("softmax 权重", "softmax weight"))),
      tops.map(([s, j]) => el("tr", { class: j === kj ? "sel" : null }, el("td", { class: "l" }, labels[j]), el("td", {}, fmt(s, 3)), el("td", {}, fmt(sm.e[j], 3)), el("td", {}, fmt(sm.w[j], 4))))),
    el("div", { style: "margin-top:8px" }, stg(L(`头 ${hd + 1} 的输出 = Σ 权重 × v`, `Head ${hd + 1} output = Σ weight × v`), strip(headOut, { width: 512 }), L("32 维；4 个头拼成 128 维", "32 dims; 4 heads joined into 128")))));

  const stages = [
    [L("本层输入", "Layer input"), xin[qi], 128], ["① LayerNorm", Ly.ln1[qi], 128], [L("②–⑤ 多头注意力输出（乘 W_O 后）", "②–⑤ multi-head attention output (after W_O)"), Ly.attn_out[qi], 128],
    [L("⑥ 加残差：x + 注意力输出", "⑥ residual: x + attention output"), Ly.after_attn[qi], 128], ["⑦ LayerNorm", Ly.ln2[qi], 128],
    [L("⑧a 前馈隐藏层 128→256（GELU 后）", "⑧a feed-forward hidden 128→256 (after GELU)"), Ly.ff_hidden[qi], 256], [L("⑧b 前馈输出 256→128", "⑧b feed-forward output 256→128"), Ly.ff_out[qi], 128],
    [L(`⑨ 加残差 = 第 ${state.layer + 1} 层输出`, `⑨ residual = layer ${state.layer + 1} output`), Ly.out[qi], 128],
  ];
  if (state.layer === 2) stages.push([L("最后的 LayerNorm = 编码器输出", "Final LayerNorm = encoder output"), S_.final[qi], 128]);
  root.append(el("div", { class: "card" }, extra(L(`token ${qi} 在第 ${state.layer + 1} 层里依次变成什么（含 LayerNorm、残差）`, `what token ${qi} becomes, step by step, in layer ${state.layer + 1} (with LayerNorm and residuals)`), el("h3", {}, L(`token ${qi}（${S_.tokens[qi].label}）在第 ${state.layer + 1} 层里依次变成什么`, `What token ${qi} (${S_.tokens[qi].label}) becomes, step by step, in layer ${state.layer + 1}`)),
    el("div", { class: "pipeline" }, stages.map(([name, v, d]) => stg(name, strip(v, { width: d === 256 ? 768 : 640 }), L(`${d} 个数`, `${d} numbers`)))),
    el("div", { class: "note" }, L("每一行单独上色（蓝负红正）。注意 ⑥ 和 ⑨ 是“输入 + 变化量”：残差连接让每层只需学习在原 token 上做多少修改。", "Each row is coloured on its own scale (blue negative, red positive). ⑥ and ⑨ are \"input + change\": the residual connection means each layer only learns how much to modify the token.")))));

  const outM = state.layer === 2 ? S_.final : Ly.out, mo = absMax(flat(outM));
  root.append(el("div", { class: "card" }, el("h3", {}, state.layer === 2 ? L(`编码器最终输出（${T} × 128）`, `Final encoder output (${T} × 128)`) : L(`第 ${state.layer + 1} 层输出（${T} × 128）`, `Layer ${state.layer + 1} output (${T} × 128)`)),
    el("div", { class: "explain" }, state.layer === 2 ? L("第 0 行（提问车）作为 scene 场景摘要交给 Q6、Q8、Q9；t 帧的框那几行交给每个框都要判断的头（Q1–Q5、Q7）；另一辆 CAV 那行交给 Q6。", "Row 0 (asker) is the scene summary used by Q6, Q8, Q9; the frame-t box rows go to the per-box heads (Q1–Q5, Q7); the other-CAV row goes to Q6.") : L("这张表就是下一层的输入。", "This table is the next layer's input.")),
    heatmap(outM, { cw: 5, ch: 12, color: (v) => divColor(v, mo), rowLabels: labels, selRow: qi, rowValid: valid, onRow: (i) => { state.query = i; renderTF(); }, tipFn: (i, j, v) => `${labels[i]} · dim ${j} = <b>${fmt(v, 3)}</b>` })));
}

/* ------------------------------------------------------------------ tab 3: heads */
const NODE_INFO = () => ({
  q1: [L("可见的重要物体", "visible notable"), L("提问车自己看得见、并会影响本车计划的物体（每个框打一个 0–1 分）", "objects the asker can see that matter for its plan (a 0–1 score per box)"), L("框 token + 本车计划", "box tokens + own plan")],
  q2: [L("遮挡物", "occluders"), L("挡住提问车视线的物体", "objects blocking the asker's view"), L("框 token", "box tokens")],
  q3: [L("看不见的重要物体", "invisible notable"), L("被遮挡、只有另一辆 CAV 看得见的重要物体", "notable objects hidden from the asker, seen only by the other CAV"), L("框 token + 本车计划 + Q2 的答案", "box tokens + own plan + Q2's answer")],
  q4: [L("全部重要物体", "all notable"), "Q1 ∪ Q3", L("框 token + 本车计划 + Q1、Q3 的答案", "box tokens + own plan + Q1, Q3 answers")],
  q5: [L("预测", "prediction"), L("Q4 每个物体的运动类别（4 类）和 3 秒后位置", "motion class (4 classes) and 3 s position of each Q4 object"), L("框 token + 本车计划 + Q4 的答案", "box tokens + own plan + Q4's answer")],
  q6: [L("另一辆 CAV", "other CAV"), L("它是否重要，以及它的运动类别和 3 秒后位置", "whether it is notable, its motion class and 3 s position"), L("CAV token + scene + Q4 汇总 + 另一辆 CAV 的计划", "CAV token + scene + Q4 summary + other CAV's plan")],
  q7: [L("合并预测", "merged pred."), L("把 Q5 和 Q6 合成最终预测", "merge Q5 and Q6 into the final prediction"), L("框 token + 本车计划 + Q5、Q6 的答案 + 到 CAV 的距离", "box tokens + own plan + Q5, Q6 answers + offset to the CAV")],
  q8: [L("建议动作", "action"), L("速度（5 类）+ 转向（5 类）", "speed (5 classes) + steering (5 classes)"), L("scene + 本车计划 + Q7 的答案", "scene + own plan + Q7's answer")],
  q9: [L("规划轨迹", "trajectory"), L("未来 3 秒 6 个航点（每 0.5 秒一个）", "6 waypoints over the next 3 s (every 0.5 s)"), L("scene + Q8 的类别（不读本车计划）", "scene + Q8's classes (does not read the own plan)")],
});
const EDGES = [["q2", "q3"], ["q1", "q4"], ["q3", "q4"], ["q4", "q5"], ["q4", "q6"], ["q5", "q7"], ["q6", "q7"], ["q7", "q8"], ["q8", "q9"]];
const PLAN_HEADS = new Set(["q1", "q3", "q4", "q5", "q7", "q8"]);
const NODE_POS = { q1: [0, 0], q2: [0, 1], q3: [1, 1], q4: [2, 0.5], q5: [3, 0], q6: [3, 1], q7: [4, 0.5], q8: [5, 0.5], q9: [6, 0.5] };

function gotGraph(verdicts) {
  const info = NODE_INFO(), W = 780, H = 170, X = (c) => 52 + c * 112, Y = (r) => 45 + r * 80;
  const svg = S("svg", { viewBox: `0 0 ${W} ${H}`, style: "width:100%;max-width:840px" });
  svg.append(S("defs", {}, S("marker", { id: "arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, S("path", { d: "M0,0 L10,5 L0,10 z", fill: PAL.neutral }))));
  svg.append(S("defs", {}, S("marker", { id: "arrOn", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, S("path", { d: "M0,0 L10,5 L0,10 z", fill: PAL["series-7"] }))));
  const cur = NODES.indexOf(state.node), verdict = verdicts || {};
  for (const [a, b] of EDGES) {
    const [ca, ra] = NODE_POS[a], [cb, rb] = NODE_POS[b], into = b === state.node;
    svg.append(S("line", { x1: X(ca) + 40, y1: Y(ra), x2: X(cb) - 42, y2: Y(rb), stroke: into ? PAL["series-7"] : PAL.neutral, "stroke-width": into ? 3 : 1.5, "marker-end": into ? "url(#arrOn)" : "url(#arr)" }));
  }
  for (const q of NODES) {
    const [c, r] = NODE_POS[q], on = state.node === q, later = NODES.indexOf(q) > cur;
    const g = S("g", { class: "got-node", onclick: () => { state.node = q; renderHeads(); } },
      S("rect", { x: X(c) - 40, y: Y(r) - 22, width: 80, height: 44, rx: 8, fill: on ? PAL["series-1"] : PAL["surface-1"], stroke: on ? PAL["series-1"] : PAL.border, "stroke-width": 1.5 }),
      S("text", { x: X(c), y: Y(r) - 3, "text-anchor": "middle", style: `fill:${on ? "#fff" : PAL["text-primary"]};font-weight:700;font-size:13px` }, q.toUpperCase()),
      S("text", { x: X(c), y: Y(r) + 12, "text-anchor": "middle", style: `fill:${on ? "#fff" : PAL["text-secondary"]};font-size:10px` }, info[q][0]));
    if (PLAN_HEADS.has(q)) g.append(S("circle", { cx: X(c) + 36, cy: Y(r) - 19, r: 5, fill: PAL.neutral }));
    if (later) g.setAttribute("opacity", 0.45);
    else if (verdict[q] === true || verdict[q] === false) g.append(S("text", { x: X(c) - 28, y: Y(r) - 2, "text-anchor": "middle", style: `fill:${verdict[q] ? PAL["series-3"] : PAL["div-pos"]};font-weight:700;font-size:13px` }, verdict[q] ? "✔" : "✘"));
    svg.append(g);
  }
  return svg;
}

/* Each head as a question, the model's answer and the label's answer, in plain words. */
function headAnswers(S_) {
  const H = S_.heads, Lb = S_.labels, M = META.motion, n = S_.n;
  const tIdx = Array.from({ length: n }, (_, j) => j).filter((j) => S_.det_valid_t[j]);
  const lab = (j) => S_.tokens[tokIndex(S_, 1, j)].label;
  const names = (js) => (js.length ? js.map(lab).join("、") : L("没有", "none"));
  const same = (a, b) => a.length === b.length && a.every((j) => b.includes(j));
  const out = {};
  for (const q of ["q1", "q2", "q3", "q4"]) {
    const chosen = tIdx.filter((j) => H["ctx_" + q][j] > 0.5), gt = tIdx.filter((j) => Lb["det_" + q][j] > 0);
    const best = tIdx.reduce((b, j) => (H[q][j] > H[q][b] ? j : b), tIdx[0]);
    out[q] = {
      model: chosen.length ? L(`选了 ${chosen.length} 个框：${names(chosen)}`, `chose ${chosen.length} box(es): ${names(chosen)}`)
        : L(`没有（${tIdx.length} 个框里概率最高的是 ${lab(best)}，只有 ${fmt(H[q][best], 3)}，不到 0.5）`, `none (the highest of the ${tIdx.length} boxes is ${lab(best)} at only ${fmt(H[q][best], 3)}, below 0.5)`),
      label: gt.length ? L(`${gt.length} 个框：${names(gt)}`, `${gt.length} box(es): ${names(gt)}`) : L("没有", "none"),
      ok: same(chosen, gt), boxesModel: chosen, boxesLabel: gt,
    };
  }
  for (const q of ["q5", "q7"]) {
    const chosen = tIdx.filter((j) => H.ctx_q4[j] > 0.5), gt = tIdx.filter((j) => Lb["det_" + q][j] > 0);
    const desc = (j) => { const pm = H[q + "_motion"][j], am = pm.indexOf(Math.max(...pm)), f = H[q + "_future"][j]; return `${lab(j)}: ${M[am]}, 3 s → (${fmt(f[0], 1)}, ${fmt(f[1], 1)})`; };
    out[q] = {
      model: chosen.length ? chosen.map(desc).join("；") : L("Q4 没有选中物体，所以这里没有要预测的东西", "Q4 chose no object, so there is nothing to predict"),
      label: gt.length ? gt.map((j) => `${lab(j)}: ${M[Lb[`det_${q}_motion`][j]]}, 3 s → (${fmt(Lb[`det_${q}_future`][j][0], 1)}, ${fmt(Lb[`det_${q}_future`][j][1], 1)})`).join("；") : L("没有", "none"),
      ok: !chosen.length && !gt.length ? true : null, boxesModel: chosen, boxesLabel: gt,
    };
  }
  {
    const am = H.q6_motion.indexOf(Math.max(...H.q6_motion)), yes = H.q6_notable > 0.5;
    out.q6 = {
      model: L(`${yes ? "重要" : "不重要"}（概率 ${fmt(H.q6_notable, 3)}）；运动：${M[am]}；3 秒后在 (${fmt(H.q6_future[0], 1)}, ${fmt(H.q6_future[1], 1)})`, `${yes ? "notable" : "not notable"} (prob. ${fmt(H.q6_notable, 3)}); motion: ${M[am]}; 3 s position (${fmt(H.q6_future[0], 1)}, ${fmt(H.q6_future[1], 1)})`),
      label: L(`${Lb.q6_notable ? "重要" : "不重要"}；运动：${Lb.q6_motion >= 0 ? M[Lb.q6_motion] : "–"}；3 秒后在 (${fmt(Lb.q6_future[0], 1)}, ${fmt(Lb.q6_future[1], 1)})`, `${Lb.q6_notable ? "notable" : "not notable"}; motion: ${Lb.q6_motion >= 0 ? M[Lb.q6_motion] : "–"}; 3 s position (${fmt(Lb.q6_future[0], 1)}, ${fmt(Lb.q6_future[1], 1)})`),
      ok: yes === !!Lb.q6_notable, cav: true,
    };
  }
  {
    const sp = H.q8_speed.indexOf(Math.max(...H.q8_speed)), st = H.q8_steer.indexOf(Math.max(...H.q8_steer));
    out.q8 = {
      model: L(`速度：${META.speed[sp]}（${fmt(H.q8_speed[sp], 2)}）；转向：${META.steer[st]}（${fmt(H.q8_steer[st], 2)}）`, `speed: ${META.speed[sp]} (${fmt(H.q8_speed[sp], 2)}); steering: ${META.steer[st]} (${fmt(H.q8_steer[st], 2)})`),
      label: L(`速度：${META.speed[Lb.q8_speed]}；转向：${META.steer[Lb.q8_steer]}`, `speed: ${META.speed[Lb.q8_speed]}; steering: ${META.steer[Lb.q8_steer]}`),
      ok: sp === Lb.q8_speed && st === Lb.q8_steer,
    };
  }
  {
    const e = H.q9[5], g = Lb.q9[5];
    out.q9 = {
      model: L(`6 个航点，3 秒后到 (${fmt(e[0], 1)}, ${fmt(e[1], 1)})`, `6 waypoints; at 3 s it reaches (${fmt(e[0], 1)}, ${fmt(e[1], 1)})`),
      label: L(`3 秒后真实在 (${fmt(g[0], 1)}, ${fmt(g[1], 1)})；官方 L2 误差 = ${fmt(S_.l2, 2)} m`, `at 3 s it really was at (${fmt(g[0], 1)}, ${fmt(g[1], 1)}); official L2 error = ${fmt(S_.l2, 2)} m`),
      ok: null, traj: true,
    };
  }
  return out;
}
const HEAD_Q = () => ({
  q1: L("哪些我自己看得见的物体会影响我的计划？", "Which objects that I can see matter for my plan?"),
  q2: L("哪些物体挡住了我的视线？", "Which objects block my view?"),
  q3: L("有哪些重要物体我看不见、只有另一辆车看得见？", "Which notable objects are hidden from me and seen only by the other car?"),
  q4: L("全部重要物体有哪些？（Q1 和 Q3 合起来）", "Which are all the notable objects? (Q1 and Q3 together)"),
  q5: L("这些重要物体接下来怎么动？3 秒后在哪？", "How will these notable objects move? Where will they be in 3 s?"),
  q6: L("另一辆 CAV 重要吗？它会怎么动？", "Is the other CAV notable? How will it move?"),
  q7: L("把两种预测合起来，每个物体最终怎么动？", "Merging both predictions, how does each object finally move?"),
  q8: L("我应该用什么速度、怎么转向？", "What speed and steering should I use?"),
  q9: L("我未来 3 秒的轨迹是什么？", "What is my trajectory for the next 3 s?"),
});
/* What each head reads (the pieces of its input vector) and what it outputs. Sizes are checked against the checkpoint. */
const HEAD_PARTS = () => {
  const box = [L("框 token", "box token"), 128, "series-1"], plan = [L("本车计划", "own plan"), 128, "neutral"], scene = ["scene", 128, "series-2"];
  const ans = (t, d) => [t, d, "series-7"];
  const perBox = L("每个框各算一次（权重共享）", "computed once per box (shared weights)");
  return {
    q1: [[box, plan], L("1 个数 → sigmoid → 这个框的概率", "1 number → sigmoid → this box's probability"), perBox],
    q2: [[box], L("1 个数 → sigmoid → 这个框的概率", "1 number → sigmoid → this box's probability"), perBox],
    q3: [[box, plan, ans(L("Q2：本框被选中？", "Q2: this box chosen?"), 1), ans(L("Q2 选中框的汇总", "Q2 chosen boxes, pooled"), 129)], L("1 个数 → sigmoid → 概率", "1 number → sigmoid → probability"), perBox],
    q4: [[box, plan, ans(L("Q1 的答案", "Q1 answer"), 130), ans(L("Q3 的答案", "Q3 answer"), 130)], L("1 个数 → sigmoid → 概率", "1 number → sigmoid → probability"), perBox],
    q5: [[box, plan, ans(L("Q4 的答案", "Q4 answer"), 130)], L("6 个数 = 4 个运动类别 + 3 秒后 (x, y)", "6 numbers = 4 motion classes + 3 s (x, y)"), perBox],
    q6: [[[L("CAV token", "CAV token"), 128, "series-1"], scene, ans(L("Q4 汇总", "Q4 pooled"), 129), [L("CAV 的计划", "CAV's plan"), 128, "neutral"]], L("7 个数 = 是否重要 + 4 个运动类别 + 3 秒后 (x, y)", "7 numbers = notable? + 4 motion classes + 3 s (x, y)"), L("只算一次", "computed once")],
    q7: [[box, plan, ans(L("Q5 答案", "Q5 ans."), 7), ans(L("Q6 答案", "Q6 ans."), 7), [L("到 CAV 的偏移", "offset to CAV"), 2, "neutral"]], L("6 个数 = 4 个运动类别 + 3 秒后 (x, y)", "6 numbers = 4 motion classes + 3 s (x, y)"), perBox],
    q8: [[scene, plan, ans(L("Q7 答案（最大值汇总）", "Q7 answers (max-pooled)"), 128), ans(L("Q7 答案（平均汇总）", "Q7 answers (mean-pooled)"), 128), ans(L("有无物体", "any?"), 1)], L("10 个数 = 5 个速度类别 + 5 个转向类别", "10 numbers = 5 speed classes + 5 steering classes"), L("只算一次", "computed once")],
    q9: [[scene, ans(L("Q8 速度（独热）", "Q8 speed (one-hot)"), 5), ans(L("Q8 转向（独热）", "Q8 steering (one-hot)"), 5)], L("12 个数 = 6 个航点 × (x, y)", "12 numbers = 6 waypoints × (x, y)"), L("只算一次", "computed once")],
  };
};

/* The last activation g2 of each head. */
const HEAD_G = () => {
  const sig = L("<i>g</i><sub>2</sub> = sigmoid：每个框一个“是”的概率（像判断垃圾邮件 / 不是）", "<i>g</i><sub>2</sub> = sigmoid: one \"yes\" probability per box (like spam / not spam)");
  const obj = L("<i>g</i><sub>2</sub>：前 4 个数用 softmax（4 个运动类别的概率），后 2 个不加（3 秒后的 x, y）", "<i>g</i><sub>2</sub>: softmax on the first 4 numbers (probabilities of the 4 motion classes), none on the last 2 (the 3 s x, y)");
  return { q1: sig, q2: sig, q3: sig, q4: sig, q5: obj, q7: obj,
    q6: L("<i>g</i><sub>2</sub>：第 1 个数 sigmoid（重要吗），接着 4 个 softmax（运动类别），最后 2 个不加（位置）", "<i>g</i><sub>2</sub>: sigmoid on number 1 (notable?), softmax on the next 4 (motion class), none on the last 2 (position)"),
    q8: L("<i>g</i><sub>2</sub>：前 5 个数一个 softmax（速度），后 5 个一个 softmax（转向），像 MNIST 手写数字的 10 类", "<i>g</i><sub>2</sub>: one softmax on the first 5 numbers (speed), another on the last 5 (steering), like the 10 classes of MNIST digits"),
    q9: L("<i>g</i><sub>2</sub> = 无：直接输出 12 个坐标（回归）", "<i>g</i><sub>2</sub> = none: output the 12 coordinates directly (regression)") };
};
/* ŷ next to y as column vectors. */
function yhatVsY(S_, q) {
  const H = S_.heads, Lb = S_.labels, M = META.motion;
  const tIdx = Array.from({ length: S_.n }, (_, j) => j).filter((j) => S_.det_valid_t[j]);
  const lab = (j) => S_.tokens[tokIndex(S_, 1, j)].label.replace("t box ", "box ");
  const pair = (yh, y, labels, capY, capL, d = 3) => el("div", { class: "vecs" },
    el("div", {}, colVec(yh, { d, labels, hi: y.findIndex((v) => v === 1) }), el("div", { class: "cap", html: capY })),
    el("div", {}, colVec(y, { d: d === 3 ? 0 : d }), el("div", { class: "cap", html: capL })));
  const oneHot = (n, k) => Array.from({ length: n }, (_, i) => (i === k ? 1 : 0));
  if (["q1", "q2", "q3", "q4"].includes(q)) {
    return el("div", {}, pair(tIdx.map((j) => H[q][j]), tIdx.map((j) => Lb["det_" + q][j]), tIdx.map(lab), L("<b>ŷ</b>：每个框的 sigmoid 概率", "<b>ŷ</b>: sigmoid probability per box"), L("<b>y</b>：标签（1 = 是）", "<b>y</b>: label (1 = yes)")),
      el("div", { class: "note" }, L("每个框是一道独立的“是 / 不是”题，所以用 sigmoid，各个概率加起来不必等于 1。", "Each box is its own yes/no question, so sigmoid is used and the probabilities need not add up to 1.")));
  }
  if (q === "q5" || q === "q7") {
    const js = tIdx.filter((j) => H.ctx_q4[j] > 0.5);
    if (!js.length) return el("div", { class: "note" }, L("本样本 Q4 没选中任何框，所以这个头没有要回答的框（训练时有的样本会有）。", "In this sample Q4 chose no box, so this head has nothing to answer (other samples do)."));
    const j = js[0], lm = Lb[`det_${q}_motion`][j];
    return pair(H[q + "_motion"][j], lm >= 0 ? oneHot(4, lm) : [0, 0, 0, 0], M, L(`<b>ŷ</b>：${lab(j)} 的运动类别（softmax）`, `<b>ŷ</b>: motion class of ${lab(j)} (softmax)`), L("<b>y</b>：one-hot 标签", "<b>y</b>: one-hot label"));
  }
  if (q === "q6") {
    return el("div", { class: "vecs" },
      pair([H.q6_notable], [Lb.q6_notable], [L("重要", "notable")], L("<b>ŷ</b>：sigmoid", "<b>ŷ</b>: sigmoid"), "<b>y</b>"),
      pair(H.q6_motion, Lb.q6_motion >= 0 ? oneHot(4, Lb.q6_motion) : [0, 0, 0, 0], M, L("<b>ŷ</b>：运动类别（softmax）", "<b>ŷ</b>: motion class (softmax)"), L("<b>y</b>：one-hot", "<b>y</b>: one-hot")));
  }
  if (q === "q8") {
    return el("div", {}, el("div", { class: "vecs" },
      pair(H.q8_speed, oneHot(5, Lb.q8_speed), META.speed, L("<b>ŷ</b>：速度（softmax）", "<b>ŷ</b>: speed (softmax)"), L("<b>y</b>：one-hot", "<b>y</b>: one-hot")),
      pair(H.q8_steer, oneHot(5, Lb.q8_steer), META.steer, L("<b>ŷ</b>：转向（softmax）", "<b>ŷ</b>: steering (softmax)"), L("<b>y</b>：one-hot", "<b>y</b>: one-hot"))),
      el("div", { class: "note" }, L("标签是 one-hot（正确的那一类是 1，其余是 0）；模型做得好时，ŷ 在正确那一类上接近 1。紫色 = 标签那一类。", "The label is one-hot (1 for the correct class, 0 elsewhere); when the model does well, ŷ is close to 1 on the correct class. Purple = the label's class.")));
  }
  const names = H.q9.flatMap((_, i) => [`${(i + 1) * 0.5}s x`, `${(i + 1) * 0.5}s y`]);
  return el("div", {}, pair(H.q9.flat(), Lb.q9.flat(), names, L("<b>ŷ</b>：12 个坐标（不加 g）", "<b>ŷ</b>: 12 coordinates (no g)"), L("<b>y</b>：真实轨迹", "<b>y</b>: the real path"), 1),
    el("div", { class: "note" }, L("坐标不是概率，所以最后一层不加激活函数，损失用 L2 距离。", "Coordinates are not probabilities, so the last layer has no activation and the loss is the L2 distance.")));
}

let headsTimer = null;
function headsStoryCard(S_) {
  const ans = headAnswers(S_), Qs = HEAD_Q(), parts = HEAD_PARTS(), q = state.node, i = NODES.indexOf(q), a = ans[q];
  const verdicts = Object.fromEntries(NODES.map((k) => [k, ans[k].ok]));
  const go = (k) => { state.node = NODES[(k + NODES.length) % NODES.length]; renderHeads(); };
  const playing = !!headsTimer;
  const playBtn = el("button", { onclick: () => {
    if (headsTimer) { clearInterval(headsTimer); headsTimer = null; renderHeads(); return; }
    if (state.node === "q9") state.node = "q1";
    headsTimer = setInterval(() => { if (state.tab !== "heads") { clearInterval(headsTimer); headsTimer = null; return; } if (state.node === "q9") { clearInterval(headsTimer); headsTimer = null; renderHeads(); return; } go(NODES.indexOf(state.node) + 1); }, 3500);
    renderHeads();
  } }, playing ? L("⏸ 暂停", "⏸ Pause") : L("▶ 从 Q1 自动播放", "▶ Play from Q1"));
  const stop = () => { if (headsTimer) { clearInterval(headsTimer); headsTimer = null; } };

  // the head as a block diagram: input pieces -> MLP -> output
  const [pp, outTxt, howOften] = parts[q], dims = META.head_dims[q], total = sum(pp.map((p) => p[1]));
  const diagram = el("div", {},
    el("div", { class: "parts" }, pp.map(([t, d, c]) => el("div", { title: `${t}: ${d}`, style: `flex:${Math.max(d, 40)} 1 0;background:${PAL[c]}` }, `${t} ${d}`))),
    eq([[vz("a", 0), `${dims[0]}×1`], "=", [L("上面这些拼起来", "the pieces above, joined"), ""]], total === dims[0] ? "" : `checkpoint: ${dims[0]}`),
    eq([[vz("z", 1), `${dims[1]}×1`], "=", [mW("W", 1), `${dims[1]}×${dims[0]}`], [vz("a", 0), `${dims[0]}×1`], "+", [vz("b", 1), `${dims[1]}×1`], ",", [vz("a", 1) + " = <i>g</i><sub>1</sub>(" + vz("z", 1) + ")", `${dims[1]}×1`]], L("<i>g</i><sub>1</sub> = GELU", "<i>g</i><sub>1</sub> = GELU")),
    eq([[vz("z", 2), `${dims[2]}×1`], "=", [mW("W", 2), `${dims[2]}×${dims[1]}`], [vz("a", 1), `${dims[1]}×1`], "+", [vz("b", 2), `${dims[2]}×1`], ",", ["<b>ŷ</b> = <i>g</i><sub>2</sub>(" + vz("z", 2) + ")", ""]], HEAD_G()[q]),
    el("div", { class: "note" }, `${L("输出", "Output")}: ${outTxt}. ${howOften}.`),
    legend([[L("token（编码器输出）", "token (encoder output)"), PAL["series-1"]], ["scene = " + L("编码器输出第 0 行（提问车）", "encoder output row 0 (asker)"), PAL["series-2"]], [L("父节点的答案（图里的箭头）", "a parent's answer (an arrow in the graph)"), PAL["series-7"]], [L("计划 / 几何量", "plan / geometry"), PAL.neutral]]));

  // the answer on the top view
  const mset = new Set(a.boxesModel || []), gset = new Set(a.boxesLabel || []);
  const trajs = a.traj ? [{ pts: S_.labels.q9, color: PAL["series-3"], label: L("Q9 标签", "Q9 label") }, { pts: S_.heads.q9, color: PAL["series-7"], label: L("Q9 预测", "Q9 prediction") }] : [];
  const view = bev(S_, { showPrev: false, trajs, hl: a.cav ? new Set([1]) : null,
    boxStyle: (d) => {
      if (d.frame !== 1 || (!mset.size && !gset.size)) return { opacity: a.traj || a.cav ? 0.35 : 0.6 };
      if (mset.has(d.slot)) return { "stroke-width": 3, stroke: PAL["series-7"], "fill-opacity": 0.6 };
      if (gset.has(d.slot)) return { "stroke-width": 3.5, stroke: PAL["series-3"], fill: PAL["series-3"], "fill-opacity": 0.35, "stroke-dasharray": "4 2" };
      return { opacity: 0.35 };
    } });
  const viewNote = a.traj ? L("紫色 = 模型规划的轨迹，绿色 = 真实轨迹。", "Purple = the model's planned path, green = the real path.")
    : a.cav ? L("圈出的是另一辆 CAV。", "The circled car is the other CAV.")
      : L("紫色粗边框 = 模型选中的框；绿色虚线边框 = 标签里有、模型没选的框。", "Thick purple outline = boxes the model chose; green dashed outline = boxes in the label that the model missed.");

  const verdictEl = a.ok === true ? el("span", { class: "ok" }, L("✔ 和标签一致", "✔ matches the label")) : a.ok === false ? el("span", { class: "bad" }, L("✘ 和标签不一致", "✘ differs from the label")) : el("span", { class: "explain" }, L("（连续数值，看误差）", "(continuous values; see the error)"));
  const past = el("div", { class: "qa-past" }, NODES.slice(0, i + 1).flatMap((k) => [
    el("div", { class: k === q ? "cur" : null }, k.toUpperCase()), el("div", { class: k === q ? "cur" : null }, ans[k].model),
    el("div", {}, ans[k].ok === true ? el("span", { class: "ok" }, "✔") : ans[k].ok === false ? el("span", { class: "bad" }, "✘") : "")]));
  const svgGraph = gotGraph(verdicts);
  svgGraph.querySelectorAll(".got-node").forEach((g) => g.addEventListener("click", stop));

  return el("div", { class: "card" },
    el("h2", {}, L("按顺序一问一答（真实样本，测试模式）", "One question at a time (real sample, test mode)")),
    el("div", { class: "controls" }, el("button", { onclick: () => { stop(); go(i - 1); } }, L("◀ 上一个", "◀ Back")),
      seg(9, i, (k) => { stop(); go(k); }, (k) => `Q${k + 1}`), el("button", { onclick: () => { stop(); go(i + 1); } }, L("下一个 ▶", "Next ▶")), playBtn),
    svgGraph,
    el("div", { class: "grid2" },
      el("div", {},
        el("div", { class: "qa" },
          el("div", { class: "row" }, el("div", { class: "who" }, q.toUpperCase()), el("div", { class: "bubble q" }, el("b", {}, L("问：", "Q: ")), Qs[q])),
          el("div", { class: "row" }, el("div", { class: "who" }, L("模型", "model")), el("div", { class: "bubble m" }, a.model)),
          el("div", { class: "row" }, el("div", { class: "who" }, L("标签", "label")), el("div", { class: "bubble l" }, a.label)),
          el("div", { class: "row" }, el("div"), el("div", {}, verdictEl))),
        el("h3", {}, L(`${q.toUpperCase()} 这个头：读什么、输出什么`, `The ${q.toUpperCase()} head: what it reads and outputs`), lecTag()), diagram,
        el("h3", {}, L("模型输出 ŷ 和标签 y 并排", "The model output ŷ next to the label y"), lecTag()), yhatVsY(S_, q),
        el("h3", {}, L("到目前为止的回答", "Answers so far")), past),
      el("div", {}, view, el("div", { class: "note" }, viewNote))));
}

function renderHeads() {
  const S_ = state.S, root = $("#tab-heads"), H = S_.heads, Lb = S_.labels, n = S_.n, info = NODE_INFO();
  root.innerHTML = "";
  const tIdx = Array.from({ length: n }, (_, j) => j).filter((j) => S_.det_valid_t[j]);
  const det = (j) => S_.dets.find((d) => d.frame === 1 && d.slot === j);
  const flagged = tIdx.filter((j) => H.ctx_q4[j] > 0.5);
  const M = META.motion;
  root.append(el("div", { class: "card" }, el("h2", {}, L("第 3 步：九个头按思维图（GoT）依次回答", "Step 3: the nine heads answer in graph-of-thoughts (GoT) order"), lecTag()),
    el("div", { class: "explain", html: L(
      `每个头都是一个<b>两层的小神经网络</b>（输入 → 128 个隐藏单元 → 输出），最后一层的激活函数按题型选：是/不是 → <b>sigmoid</b>，选一类 → <b>softmax</b>，坐标 → 不加。箭头表示“子节点读取父节点的<b>离散答案</b>”（选了哪些框、哪个类别），灰点表示该头还读取本车计划。这里显示的是<b>测试模式</b>：父节点传给子节点的是模型自己的答案（训练时传的是标准答案，见“4 损失”）。点击节点查看细节。`,
      `Each head is a <b>small two-layer neural network</b> (input → 128 hidden units → output), and the last activation depends on the kind of answer: yes/no → <b>sigmoid</b>, pick a class → <b>softmax</b>, coordinates → none. An arrow means "the child reads the parent's <b>discrete answer</b>" (which boxes were chosen, which class). A grey dot means the head also reads the own plan. This is <b>test mode</b>: parents pass the model's own answers to their children (training passes the labels instead; see tab 4). Click a node for details.`) })));
  root.append(headsStoryCard(S_));

  const q = state.node, inf = info[q];
  const lab = (j) => S_.tokens[tokIndex(S_, 1, j)].label;
  let body;
  if (["q1", "q2", "q3", "q4"].includes(q)) {
    const rows = tIdx.filter((j) => H[q][j] > 0.05 || Lb["det_" + q][j] > 0).sort((a, b) => H[q][b] - H[q][a]);
    body = el("div", {}, el("table", {}, el("tr", {}, el("th", { class: "l" }, L("框", "box")), el("th", {}, L("模型概率", "model prob.")), el("th", { class: "l" }, ""), el("th", {}, L("选中（传给子节点）", "chosen (passed on)")), el("th", {}, L("标签", "label"))),
      rows.map((j) => el("tr", {}, el("td", { class: "l" }, `${lab(j)} (${whoSaw(det(j))})`), el("td", {}, fmt(H[q][j], 3)), el("td", { class: "l" }, el("span", { class: "bar", style: `width:${H[q][j] * 120}px` })),
        el("td", {}, H["ctx_" + q][j] > 0.5 ? "✔" : ""), el("td", {}, Lb["det_" + q][j] ? el("span", { class: "ok" }, "1") : "0")))),
      rows.length ? null : el("div", { class: "explain" }, L("所有框的概率都低于 0.05、标签也都是 0：这个样本里这道题的答案是“没有”。", "Every box has probability below 0.05 and label 0: in this sample the answer to this question is \"none\".")),
      el("div", { class: "note" }, L("规则：概率 > 0.5 的框里取最高的 3 个（去掉相距 < 2 m 的重复框），作为答案传给子节点。概率 < 0.05 且标签为 0 的框没有列出。", "Rule: among boxes with probability > 0.5, the top 3 (dropping duplicates closer than 2 m) are the answer passed to the children. Boxes with probability < 0.05 and label 0 are not listed.")));
  } else if (q === "q5" || q === "q7") {
    const rows = tIdx.filter((j) => H.ctx_q4[j] > 0.5 || Lb["det_" + q][j] > 0);
    body = el("div", {}, el("table", {}, el("tr", {}, el("th", { class: "l" }, L("框", "box")), el("th", { class: "l" }, L("预测运动", "pred. motion")), el("th", { class: "l" }, L("标签运动", "label motion")), el("th", { class: "l" }, L("预测 3 秒后位置", "pred. 3 s position")), el("th", { class: "l" }, L("标签 3 秒后位置", "label 3 s position")), el("th", {}, L("误差 (m)", "error (m)"))),
      rows.map((j) => { const pm = H[q + "_motion"][j], am = pm.indexOf(Math.max(...pm)), lm = Lb[`det_${q}_motion`][j], pf = H[q + "_future"][j], lf = Lb[`det_${q}_future`][j], has = Lb["det_" + q][j] > 0;
        return el("tr", {}, el("td", { class: "l" }, lab(j)), el("td", { class: "l" }, `${M[am]} (${fmt(pm[am], 2)})`), el("td", { class: "l" }, has && lm >= 0 ? M[lm] : "–"),
          el("td", { class: "l" }, `(${fmt(pf[0], 1)}, ${fmt(pf[1], 1)})`), el("td", { class: "l" }, has ? `(${fmt(lf[0], 1)}, ${fmt(lf[1], 1)})` : "–"), el("td", {}, has ? fmt(Math.hypot(pf[0] - lf[0], pf[1] - lf[1]), 2) : "–")); })),
      rows.length ? null : el("div", { class: "explain" }, L("Q4 没有选中任何框，标签里也没有物体，所以这道题没有内容。", "Q4 chose no box and the label has no object, so this question is empty here.")),
      el("div", { class: "note" }, q === "q7" ? L("Q7 的标签和 Q5 完全相同（报告 3.1 第 (2) 点），所以 Q7 基本在复制 Q5。", "Q7's labels are identical to Q5's (report Section 3.1, point (2)), so Q7 essentially copies Q5.") : L("只对 Q4 选中的框作答；每个框输出 4 个运动类别的概率和一个 3 秒后位置。", "Only the boxes chosen by Q4 are answered; each gets 4 motion-class probabilities and a 3 s position.")));
  } else if (q === "q6") {
    const am = H.q6_motion.indexOf(Math.max(...H.q6_motion)), yes = L("是", "yes"), no = L("否", "no");
    body = el("table", {}, el("tr", {}, el("th", { class: "l" }, ""), el("th", { class: "l" }, L("模型", "model")), el("th", { class: "l" }, L("标签", "label"))),
      el("tr", {}, el("td", { class: "l" }, L("是否重要", "notable?")), el("td", { class: "l" }, `${fmt(H.q6_notable, 3)} → ${H.q6_notable > 0.5 ? yes : no}`), el("td", { class: "l" }, Lb.q6_notable ? yes : no)),
      el("tr", {}, el("td", { class: "l" }, L("运动", "motion")), el("td", { class: "l" }, `${M[am]} (${fmt(H.q6_motion[am], 2)})`), el("td", { class: "l" }, Lb.q6_motion >= 0 ? M[Lb.q6_motion] : "–")),
      el("tr", {}, el("td", { class: "l" }, L("3 秒后位置", "3 s position")), el("td", { class: "l" }, `(${fmt(H.q6_future[0], 1)}, ${fmt(H.q6_future[1], 1)})`), el("td", { class: "l" }, `(${fmt(Lb.q6_future[0], 1)}, ${fmt(Lb.q6_future[1], 1)})`)));
  } else if (q === "q8") {
    body = el("div", { class: "grid2" }, el("div", {}, el("h3", {}, L("速度", "Speed")), probBars(H.q8_speed, META.speed, Lb.q8_speed)), el("div", {}, el("h3", {}, L("转向", "Steering")), probBars(H.q8_steer, META.steer, Lb.q8_steer)));
  } else {
    const d = H.q9.map((p, i) => Math.hypot(p[0] - Lb.q9[i][0], p[1] - Lb.q9[i][1]));
    body = el("table", {}, el("tr", {}, el("th", {}, L("时间", "time")), el("th", {}, L("预测 (x, y)", "pred. (x, y)")), el("th", {}, L("标签 (x, y)", "label (x, y)")), el("th", {}, L("距离 (m)", "distance (m)"))),
      H.q9.map((p, i) => el("tr", {}, el("td", {}, `${(i + 1) * 0.5} s`), el("td", {}, `(${fmt(p[0], 1)}, ${fmt(p[1], 1)})`), el("td", {}, `(${fmt(Lb.q9[i][0], 1)}, ${fmt(Lb.q9[i][1], 1)})`), el("td", {}, fmt(d[i], 2)))),
      el("tr", {}, el("td", { colspan: 3, class: "l" }, L("官方 L2（1/2/3 秒内平均误差的平均）", "official L2 (mean of the average errors up to 1/2/3 s)")), el("td", {}, fmt(S_.l2, 3))));
  }
  const trajs = [{ pts: S_.own_plan, color: PAL.neutral, dash: true, label: L("本车计划", "Own plan"), width: 4, opacity: 0.5 }, { pts: Lb.q9, color: PAL["series-3"], label: L("Q9 标签", "Q9 label") }, { pts: H.q9, color: PAL["series-7"], label: L("Q9 预测", "Q9 prediction") }];
  const arrows = [];
  for (const j of flagged) arrows.push({ from: det(j).box.slice(0, 2), to: H.q7_future[j], color: PAL["series-7"] });
  for (const j of tIdx) if (Lb.det_q7[j] > 0) arrows.push({ from: det(j).box.slice(0, 2), to: Lb.det_q7_future[j], color: PAL["series-3"], dash: true });
  root.append(el("div", { class: "grid2" },
    el("div", { class: "card" }, el("h3", {}, L("模型的答案画在俯视图上", "The model's answers on the top view")),
      bev(S_, { showPrev: false, trajs, arrows, boxStyle: (d) => { const p = d.frame === 1 ? H.q4[d.slot] : 0; return { "fill-opacity": 0.1 + 0.6 * p, "stroke-width": H.ctx_q4[d.slot] > 0.5 && d.frame === 1 ? 3 : 1.2 }; }, boxTip: (d) => d.frame === 1 ? `<br>Q4 ${L("概率", "prob.")} ${fmt(H.q4[d.slot], 3)}, ${L("标签", "label")} ${Lb.det_q4[d.slot]}` : "" }),
      legend([[L("Q9 预测", "Q9 prediction"), PAL["series-7"], "line"], [L("Q9 标签", "Q9 label"), PAL["series-3"], "line"], [L("本车计划（与 Q9 标签重合）", "Own plan (same as the Q9 label)"), PAL.neutral, "dash"]]),
      el("div", { class: "explain" }, L("框越实 = Q4 概率越高；粗边框 = 被 Q4 选中。紫色箭头 = Q7 预测的 3 秒后位置，绿色虚线箭头 = 标签。", "More solid box = higher Q4 probability; thick outline = chosen by Q4. Purple arrows = Q7's predicted 3 s positions, green dashed arrows = labels."))),
    el("div", { class: "card" }, el("h3", {}, `${q.toUpperCase()}: ${inf[0]}`),
      el("div", { class: "explain", html: `<b>${L("问的是：", "Question: ")}</b>${inf[1]}<br><b>${L("输入：", "Inputs: ")}</b>${inf[2]}<br><b>${L("本样本损失（测试模式）：", "Loss on this sample (test mode): ")}</b>${fmt(S_.losses_test[q], 4)}` }), body)));
}

/* ------------------------------------------------------------------ tab 4: losses */
function renderLoss() {
  const S_ = state.S, root = $("#tab-loss"), H = S_.heads, Lb = S_.labels, n = S_.n;
  root.innerHTML = "";
  const lt = S_.losses_test, lf = S_.losses_tf;
  const sTest = L("测试模式", "test mode"), sTF = L("teacher forcing（训练）", "teacher forcing (training)");
  const tIdx = Array.from({ length: n }, (_, j) => j).filter((j) => S_.det_valid_t[j]);
  const lab = (j) => S_.tokens[tokIndex(S_, 1, j)].label;
  const clip = (p) => Math.min(Math.max(p, 1e-4), 1 - 1e-4);
  const bce = (p, y) => -(y * Math.log(clip(p)) + (1 - y) * Math.log(1 - clip(p)));
  const q2 = tIdx.map((j) => ({ j, y: Lb.det_q2[j], p: H.q2[j], l: bce(H.q2[j], Lb.det_q2[j]) }));

  root.append(el("div", { class: "card" }, el("h2", {}, L("第 4 步：损失函数——比较 ŷ 和标签 y", "Step 4: the loss function compares ŷ with the label y"), lecTag()),
    el("div", { class: "explain", html: L(
      `损失函数衡量模型做得好不好，训练就是让它变小。我们用三种：
       <br>• <b>二元交叉熵</b>（Q1–Q4 每个框“是 / 不是”，以及 Q6 “重要吗”）：−<i>y</i> ln ŷ − (1−<i>y</i>) ln(1−ŷ)
       <br>• <b>多分类交叉熵</b>（运动、速度、转向类别，标签是 one-hot）：−Σ<sub><i>i</i></sub> <i>y<sub>i</sub></i> ln ŷ<sub><i>i</i></sub>
       <br>• <b>L2 距离</b>（坐标，单位米）：‖<b>ŷ</b> − <b>y</b>‖
       <br>九个问题的损失<b>直接相加</b>（权重都是 1）就是总损失 <i>L</i>。下面每一种都用这个样本的真实数字算一遍。`,
      `The loss function measures how well the model does, and training makes it smaller. We use three kinds:
       <br>• <b>binary cross-entropy</b> (yes/no per box in Q1–Q4, and Q6's "notable?"): −<i>y</i> ln ŷ − (1−<i>y</i>) ln(1−ŷ)
       <br>• <b>multi-class cross-entropy</b> (motion, speed and steering classes, one-hot labels): −Σ<sub><i>i</i></sub> <i>y<sub>i</sub></i> ln ŷ<sub><i>i</i></sub>
       <br>• <b>L2 distance</b> (coordinates, in meters): ‖<b>ŷ</b> − <b>y</b>‖
       <br>The nine question losses are <b>simply added</b> (all weights 1) to give the total loss <i>L</i>. Each kind is worked out below with this sample's real numbers.`) })));

  // (1) the -ln curves with this sample's Q2 boxes on them
  const W = 420, Hh = 260, m = { l: 40, r: 10, t: 10, b: 30 }, X = (p) => m.l + p * (W - m.l - m.r), Y = (v) => Hh - m.b - Math.min(v, 5) / 5 * (Hh - m.t - m.b);
  const svg = S("svg", { viewBox: `0 0 ${W} ${Hh}`, style: "width:100%;max-width:440px" });
  for (const v of [0, 1, 2, 3, 4, 5]) svg.append(S("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: PAL.grid }), S("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, String(v)));
  for (const v of [0, 0.25, 0.5, 0.75, 1]) svg.append(S("text", { x: X(v), y: Hh - m.b + 15, "text-anchor": "middle" }, String(v)));
  const path = (f) => { let d = ""; for (let p = 0.005; p <= 0.9951; p += 0.005) d += `${d ? "L" : "M"}${X(p).toFixed(1)},${Y(f(p)).toFixed(1)}`; return d; };
  svg.append(S("path", { d: path((p) => -Math.log(p)), fill: "none", stroke: PAL["div-pos"], "stroke-width": 2 }), S("path", { d: path((p) => -Math.log(1 - p)), fill: "none", stroke: PAL["div-neg"], "stroke-width": 2 }));
  for (const r of q2) {
    const c = S("circle", { cx: X(clip(r.p)), cy: Y(r.l), r: 5.5, fill: r.y ? PAL["div-pos"] : PAL["div-neg"], stroke: PAL["surface-1"], "stroke-width": 1.5 });
    c.addEventListener("mousemove", (ev) => showTip(ev, `${lab(r.j)}<br>y = ${r.y}, ŷ = ${fmt(r.p, 3)}<br>${L("损失", "loss")} = <b>${fmt(r.l, 3)}</b>`)); c.addEventListener("mouseleave", hideTip);
    svg.append(c);
  }
  svg.append(S("text", { x: W / 2, y: Hh - 2, "text-anchor": "middle" }, L("ŷ（模型说“是”的概率）", "ŷ (the model's probability of \"yes\")")), S("text", { x: m.l + 4, y: m.t + 10 }, L("损失", "loss")));
  const worst = [...q2].sort((a, b) => b.l - a.l).slice(0, 3);
  root.append(el("div", { class: "card" }, el("h3", {}, L("① 二元交叉熵：用 Q2（遮挡物）的 11 个框", "① Binary cross-entropy, with Q2's (occluders) 11 boxes"), lecTag()),
    el("div", { class: "grid2" },
      el("div", {}, svg, legend([[L("y = 1 时：−ln ŷ", "when y = 1: −ln ŷ"), PAL["div-pos"], "line"], [L("y = 0 时：−ln(1−ŷ)", "when y = 0: −ln(1−ŷ)"), PAL["div-neg"], "line"]]),
        el("div", { class: "note" }, L("每个点是一个框（悬停看数值）。", "Each dot is one box (hover for values)."))),
      el("div", {},
        el("div", { class: "explain", html: L(
          `思路：<b>标签 y = 1</b> 时，ŷ 接近 1 应该几乎没有损失，ŷ 接近 0 应该损失很大，所以用 −ln ŷ（红线）；<b>标签 y = 0</b> 时反过来，用 −ln(1−ŷ)（蓝线）。两种情况合成一个式子：`,
          `The idea: when the <b>label y = 1</b>, ŷ near 1 should cost almost nothing and ŷ near 0 should cost a lot, so use −ln ŷ (red); when the <b>label y = 0</b> it is the other way round, so use −ln(1−ŷ) (blue). Both cases combine into one formula:`) }),
        eq([["error = −<i>y</i> ln ŷ − (1−<i>y</i>) ln(1−ŷ)", ""]]),
        el("div", { class: "formula" }, L(`这个样本里损失最大的 3 个框（都是模型漏掉的遮挡物，y = 1 但 ŷ 很小）：\n`, `The 3 boxes with the largest loss here (all occluders the model missed: y = 1 but ŷ is small):\n`) +
          worst.map((r) => `  ${lab(r.j)}: y = ${r.y}, ŷ = ${fmt(r.p, 3)} → ${r.y ? `−ln(${fmt(r.p, 3)})` : `−ln(1 − ${fmt(r.p, 3)})`} = ${fmt(r.l, 3)}`).join("\n") +
          L(`\n\nQ2 损失 = 11 个框的平均 = ${fmt(mean(q2.map((r) => r.l)), 4)}　（模型记录：${fmt(lt.q2, 4)}）`, `\n\nQ2 loss = mean over the 11 boxes = ${fmt(mean(q2.map((r) => r.l)), 4)}   (model's value: ${fmt(lt.q2, 4)})`)),
        el("div", { class: "note" }, L("y = 0 的框模型都给了很低的概率，所以它们在蓝线底部，损失几乎为 0；Q2 的损失几乎全部来自漏掉的那 4 个遮挡物。", "The model gives every y = 0 box a low probability, so they sit at the bottom of the blue curve with almost no loss; nearly all of Q2's loss comes from the 4 missed occluders."))))));

  // (2) multi-class cross-entropy, written out term by term
  const ys = Lb.q8_speed, yt = Lb.q8_steer, ceS = -Math.log(clip(H.q8_speed[ys])), ceT = -Math.log(clip(H.q8_steer[yt]));
  const expand = (probs, k, names) => probs.map((p, i) => `−(${i === k ? 1 : 0})·ln(ŷ_${names[i].replace(/ /g, "_")} = ${fmt(p, 3)})`).join("\n  ");
  const d9 = H.q9.map((p, i) => Math.hypot(p[0] - Lb.q9[i][0], p[1] - Lb.q9[i][1]));
  root.append(el("div", { class: "grid2" },
    el("div", { class: "card" }, el("h3", {}, L("② 多分类交叉熵：Q8 速度（逐项展开）", "② Multi-class cross-entropy: Q8 speed (expanded term by term)"), lecTag()),
      el("div", { class: "vecs" }, el("div", {}, colVec(H.q8_speed, { d: 3, labels: META.speed, hi: ys }), el("div", { class: "cap" }, "ŷ (softmax)")), el("div", {}, colVec(META.speed.map((_, i) => (i === ys ? 1 : 0)), { d: 0 }), el("div", { class: "cap" }, L("y（one-hot）", "y (one-hot)")))),
      el("div", { class: "formula" }, `−Σ y_i ln ŷ_i =\n  ${expand(H.q8_speed, ys, META.speed)}\n= −ln(${fmt(H.q8_speed[ys], 3)}) = ${fmt(ceS, 4)}` +
        L(`\n\n只剩标签那一类的一项。转向同理 = ${fmt(ceT, 4)}。\nQ8 损失 = 速度 + 转向 ≈ ${fmt(ceS + ceT, 4)}（模型记录：${fmt(lt.q8, 4)}；概率是四舍五入后的）`,
          `\n\nOnly the label class's term is left. Steering likewise = ${fmt(ceT, 4)}.\nQ8 loss = speed + steering ≈ ${fmt(ceS + ceT, 4)} (model's value: ${fmt(lt.q8, 4)}; the probabilities are rounded)`))),
    el("div", { class: "card" }, el("h3", {}, L("③ L2 距离：Q9 的 6 个航点", "③ L2 distance: Q9's 6 waypoints"), lecTag()),
      el("div", { class: "formula" }, H.q9.map((p, i) => `${(i + 1) * 0.5}s: ‖(${fmt(p[0], 2)}, ${fmt(p[1], 2)}) − (${fmt(Lb.q9[i][0], 2)}, ${fmt(Lb.q9[i][1], 2)})‖ = ${fmt(d9[i], 3)} m`).join("\n") +
        L(`\nQ9 损失 = 6 个距离的平均 = ${fmt(mean(d9), 4)}　（模型记录：${fmt(lt.q9, 4)}）`, `\nQ9 loss = mean of the 6 distances = ${fmt(mean(d9), 4)}   (model's value: ${fmt(lt.q9, 4)})`)),
      el("div", { class: "note" }, L(`坐标不是概率，所以不用交叉熵，直接量预测点和真实点差了多少米。报告里的“官方 L2”是 1/2/3 秒内误差平均后再平均 = ${fmt(S_.l2, 3)} m，定义略有不同。`,
        `Coordinates are not probabilities, so instead of cross-entropy we measure how many meters the predicted points are from the real ones. The report's "official L2" averages the errors up to 1/2/3 s and then averages those = ${fmt(S_.l2, 3)} m, a slightly different definition.`)))));

  // (4) the total
  root.append(el("div", { class: "card" }, el("h3", {}, L("④ 总损失 = 九项直接相加", "④ Total loss = the nine terms simply added")),
    eq([["<i>L</i> = <i>L</i><sub>Q1</sub> + <i>L</i><sub>Q2</sub> + … + <i>L</i><sub>Q9</sub>", ""]], L(`本样本（测试模式）：${fmt(lt.total, 4)}`, `this sample (test mode): ${fmt(lt.total, 4)}`)),
    el("div", { class: "grid2" },
      el("div", {}, barChart({ cats: NODES, series: [{ name: sTest, color: PAL["series-1"], vals: NODES.map((k) => lt[k] || 0) }, { name: sTF, color: PAL["series-2"], vals: NODES.map((k) => lf[k] || 0) }], yLabel: L("损失", "loss"), catLabel: (c) => c.toUpperCase() }),
        legend([[sTest, PAL["series-1"]], [sTF, PAL["series-2"]]])),
      el("table", {}, el("tr", {}, el("th", { class: "l" }, L("节点", "node")), el("th", {}, sTest), el("th", {}, "teacher forcing")),
        NODES.map((k) => el("tr", {}, el("td", { class: "l" }, k.toUpperCase()), el("td", {}, fmt(lt[k], 4)), el("td", {}, fmt(lf[k], 4)))),
        el("tr", {}, el("td", { class: "l" }, el("b", {}, L("总和", "total"))), el("td", {}, el("b", {}, fmt(lt.total, 4))), el("td", {}, el("b", {}, fmt(lf.total, 4)))))),
    el("div", { class: "explain", html: L(
      "Q5、Q7 = 运动类别交叉熵 + 3 秒位置 L2；Q6 = 是否重要的二元交叉熵 + 运动交叉熵 + 位置 L2；Q8 = 速度 + 转向两个交叉熵；Q9 = 6 个航点 L2 的平均。",
      "Q5, Q7 = motion-class cross-entropy + 3 s position L2; Q6 = binary cross-entropy for notable + motion cross-entropy + position L2; Q8 = two cross-entropies (speed + steering); Q9 = mean L2 over the 6 waypoints.") }),
    extra(L("测试模式和 teacher forcing 有什么区别", "test mode vs teacher forcing"),
      el("div", { class: "explain", html: L(
        "同一个样本算两遍：<b>测试模式</b>里，后面的问题读的是模型自己对前面问题的答案；<b>teacher forcing</b> 里读的是标准答案。训练时用 teacher forcing 算损失、做反向传播（每个头都拿到正确的输入，学得更快）；评估时用测试模式，因为真正使用时没有标准答案。",
        "The same sample is scored twice: in <b>test mode</b> later questions read the model's own answers to earlier ones; with <b>teacher forcing</b> they read the correct answers. Training computes the loss and back-propagates with teacher forcing (every head gets correct inputs, so it learns faster); evaluation uses test mode, because real use has no correct answers.") }))));
}

/* ------------------------------------------------------------------ tab 5: training */
function renderTrain() {
  const root = $("#tab-train");
  root.innerHTML = "";
  const spe0 = window.TRAINING ? window.TRAINING.steps_per_epoch : 166, P = META.params;
  root.append(el("div", { class: "card" }, el("h2", {}, L("第 5 步：训练一个神经网络需要的三样东西", "Step 5: the three things needed to train a neural network"), lecTag()),
    el("div", { class: "grid2" },
      el("div", {},
        el("h3", {}, L("1. 参数", "1. Parameters")),
        el("div", { class: "explain", html: L(`<i>W</i><sup>[1]</sup>, <i>W</i><sup>[2]</sup>, …, <b>b</b><sup>[1]</sup>, <b>b</b><sup>[2]</sup>, …。我们的模型里所有网络的 W 和 b 加起来一共 <b>${P.total.toLocaleString()}</b> 个数（编码器 + 九个头），训练前随机初始化。`,
          `<i>W</i><sup>[1]</sup>, <i>W</i><sup>[2]</sup>, …, <b>b</b><sup>[1]</sup>, <b>b</b><sup>[2]</sup>, …. All the W and b of all our networks add up to <b>${P.total.toLocaleString()}</b> numbers (encoder + nine heads), randomly initialised before training.`) }),
        el("h3", {}, L("2. 损失函数", "2. Loss function")),
        el("div", { class: "explain", html: L("上一页的总损失 <i>L</i> = 九个问题的交叉熵 / L2 相加。", "The total loss <i>L</i> from the previous tab = the nine questions' cross-entropies / L2 added up.") })),
      el("div", {},
        el("h3", {}, L("3. 训练：梯度下降", "3. Training: gradient descent")),
        eq([[mW("W") + " ← " + mW("W") + " − η ∂<i>L</i>/∂" + mW("W"), ""]], L("每个参数往让损失变小的方向挪一小步；η = 学习率", "move every parameter a small step in the direction that lowers the loss; η = learning rate")),
        el("div", { class: "explain", html: L(
          `∂<i>L</i>/∂<i>W</i> 用<b>反向传播</b>算：损失的梯度从九个头往回传，经过 Transformer，一直传到第 1 步的 token 网络，所以所有部分是一起学的。
           <br>每一步取 64 个训练样本（一个 batch）算平均损失再更新一次；${spe0} 步看完一遍训练集（10,612 个样本）= 一个 epoch。`,
          `∂<i>L</i>/∂<i>W</i> is computed by <b>back-propagation</b>: the loss gradient flows back from the nine heads through the Transformer all the way to the step-1 token networks, so every part learns together.
           <br>Each step takes 64 training samples (a batch), averages their loss and updates once; ${spe0} steps go through the training split (10,612 samples) once = one epoch.`) }))),
    extra(L("我们实际用的优化器设置（AdamW、学习率计划、梯度裁剪）", "the optimizer settings we actually use (AdamW, learning-rate schedule, gradient clipping)"),
      el("div", { class: "formula" }, L(
        `• AdamW：梯度下降的改进版，每个参数自动调整步长，并带权重衰减 0.01（让参数别变得太大）\n• 学习率：前 3% 的步数从 0 线性升到 3e-4（warmup），之后按余弦曲线降到接近 0\n• 梯度裁剪：梯度的总长度超过 1.0 就按比例缩小，防止某一步跳太远\n• dropout 0.1：训练时随机把 10% 的隐藏单元置 0，减少过拟合\n• 选模型：从第 25 个 epoch 起，验证集 Q9 L2 的 3 个 epoch 滑动平均最低的那个存为 best.pt；连续 10 个 epoch 没改进就停`,
        `• AdamW: an improved gradient descent that adapts each parameter's step size, with weight decay 0.01 (keeps the parameters from growing too large)\n• Learning rate: rises linearly from 0 to 3e-4 over the first 3% of steps (warmup), then follows a cosine curve down to near 0\n• Gradient clipping: if the gradient's total length is above 1.0 it is scaled down, so no single step jumps too far\n• Dropout 0.1: during training 10% of hidden units are randomly set to 0, which reduces overfitting\n• Model selection: from epoch 25 on, the epoch with the lowest 3-epoch moving average of validation Q9 L2 is saved as best.pt; training stops after 10 epochs without improvement`)))));
  const C = window.CURVES, run = C[`s3_seed${state.seed}`];
  const seedSeg = seg(3, state.seed, (s) => { state.seed = s; renderTrain(); }, (s) => `seed ${s}`);
  const metrics = [["loss", L("总损失", "total loss")], ["l2", L("验证集 Q9 L2（官方，m）", "validation Q9 L2 (official, m)")], ...NODES.map((q) => ["loss_" + q, q.toUpperCase() + L(" 损失", " loss")]), ["lr", L("学习率", "learning rate")]];
  const msel = el("select", { onchange: (e) => { state.metric = e.target.value; renderTrain(); } }, metrics.map(([v, t]) => el("option", { value: v, selected: v === state.metric ? true : null }, t)));
  let series, yLabel;
  const bestEpoch = Math.max(...run.filter((x) => x.best).map((x) => x.epoch));
  if (state.metric === "l2") {
    series = [{ name: L("S3 验证集", "S3 validation"), color: PAL["series-1"], pts: run.map((r) => [r.epoch + 1, r.val_q9_l2_official_avg]) }];
    if (C[`s1_seed${state.seed}`]) series.push({ name: L("S1 验证集（直接规划基线）", "S1 validation (direct-planning baseline)"), color: PAL["series-2"], pts: C[`s1_seed${state.seed}`].map((r) => [r.epoch + 1, r.val_q9_l2_official_avg]) });
    yLabel = "L2 (m)";
  } else if (state.metric === "lr") {
    series = [{ name: L("学习率", "learning rate"), color: PAL["series-1"], pts: run.map((r) => [r.epoch + 1, r.lr]) }];
    yLabel = L("学习率", "learning rate");
  } else {
    const k = state.metric;
    series = [{ name: L("训练集", "training"), color: PAL["series-1"], pts: run.map((r) => [r.epoch + 1, r["train_" + k]]) }, { name: L("验证集", "validation"), color: PAL["series-2"], pts: run.map((r) => [r.epoch + 1, r["val_" + k]]) }];
    yLabel = L("损失", "loss");
  }
  root.append(el("div", { class: "card" }, el("h2", {}, L("(a) 真实训练过程：损失随 epoch 下降（results/s3 的日志）", "(a) The real training run: the loss falls over the epochs (logs in results/s3)")),
    el("div", { class: "explain", html: L(
      `每个 epoch 记录一次训练集平均损失（teacher forcing、开 dropout）和验证集损失（测试模式）。选模型的规则：从第 25 个 epoch 起，验证集 Q9 L2 的 3 个 epoch 滑动平均最低的那个 epoch 保存为 best.pt；连续 10 个 epoch 没有改进就停止。
      验证集损失比训练集高，是因为验证时子节点读的是模型自己的（可能错误的）答案，而且是没见过的场景。`,
      `After each epoch the mean training loss (teacher forcing, dropout on) and the validation loss (test mode) are logged. Model selection: from epoch 25 on, the epoch with the lowest 3-epoch moving average of validation Q9 L2 is saved as best.pt; training stops after 10 epochs without improvement.
      Validation loss is higher than training loss because at validation the children read the model's own (possibly wrong) answers, and the scenes are unseen.`) }),
    el("div", { class: "controls" }, L("指标：", "Metric: "), msel, "  ", seedSeg),
    lineChart({ series, xLabel: "epoch", yLabel, w: 900, h: 300, vlines: [{ x: bestEpoch + 1, label: `best.pt = epoch ${bestEpoch + 1}` }] }),
    legend(series.map((s) => [s.name, s.color, "line"]))));

  const TR = window.TRAINING;
  if (!TR || !TR.snapshots.length) { root.append(el("div", { class: "card" }, L("还没有训练回放数据：运行 python -m visualization.train_snapshots", "No replay data yet: run python -m visualization.train_snapshots"))); return; }
  const snaps = TR.snapshots;
  if (state.snap === null || state.snap >= snaps.length) state.snap = snaps.length - 1;
  const sn = snaps[state.snap], sp = sn.samples[state.k], S_ = state.S, Lb = S_.labels;
  const tIdx = Array.from({ length: S_.n }, (_, j) => j).filter((j) => S_.det_valid_t[j]);
  const q4map = {}; tIdx.forEach((j, i) => { q4map[j] = sp.q4_prob[i]; });
  const slider = el("input", { type: "range", min: 0, max: snaps.length - 1, value: state.snap, style: "width:420px", oninput: (e) => { state.snap = +e.target.value; renderTrain(); } });
  const play = el("button", { onclick: () => {
    if (state.playing) { clearInterval(state.playing); state.playing = null; renderTrain(); return; }
    if (state.snap >= snaps.length - 1) state.snap = 0;
    state.playing = setInterval(() => { if (state.snap >= snaps.length - 1) { clearInterval(state.playing); state.playing = null; } else state.snap++; if (state.tab === "train") renderTrain(); }, 450);
    renderTrain();
  } }, state.playing ? L("⏸ 暂停", "⏸ Pause") : L("▶ 播放", "▶ Play"));
  const spe = TR.steps_per_epoch;
  // Runs made before the accumulator fix reset it at each epoch start, so the first 10-step mean of an
  // epoch covered fewer than 10 batches; leave those points out.
  const ts = TR.train_steps.filter((r) => TR.acc_fixed || Math.floor((r.step - 1) / spe) === Math.floor((r.step - 10) / spe)).map((r) => [r.step / spe, r.loss]);
  root.append(el("div", { class: "card" }, el("h2", {}, L("(b) 拟合回放：看着梯度下降把模型从随机变准", "(b) Fitting replay: watch gradient descent take the model from random to accurate")),
    el("div", { class: "explain", html: L(
      `真实训练只保存了最终的 best.pt，看不到中间过程，所以我们用<b>完全相同的设置</b>（同样的数据、模型、AdamW、学习率计划、seed 0）重新训练了 ${TR.epochs_done} 个 epoch，并在第 0、5、10、20、40、80、120 步和每个 epoch 结束时，让模型（测试模式）回答报告例子这个样本，同时在 ${TR.val_subset} 个验证样本上算损失。
      Mac 的 GPU（MPS）训练不能逐位复现，所以曲线和 (a) 接近但不完全相同。拖动滑块或点“播放”。`,
      `The real run kept only the final best.pt, so its intermediate states are lost. We therefore retrained for ${TR.epochs_done} epochs with <b>exactly the same settings</b> (same data, model, AdamW, learning-rate schedule, seed 0). At steps 0, 5, 10, 20, 40, 80, 120 and at the end of each epoch, the model (test mode) answered the report-example sample and was scored on ${TR.val_subset} validation samples.
      Training on the Mac GPU (MPS) is not bit-for-bit reproducible, so the curves are close to, but not identical to, (a). Drag the slider or press "Play".`) }),
    el("div", { class: "controls" }, play, slider, el("span", {}, L(`第 ${sn.step} 步 · epoch ${fmt(sn.epoch, 2)} · 学习率 ${sn.lr.toExponential(2)}`, `step ${sn.step} · epoch ${fmt(sn.epoch, 2)} · learning rate ${sn.lr.toExponential(2)}`))),
    el("div", { class: "grid2" },
      el("div", {}, bev(S_, { showPrev: false, trajs: [{ pts: Lb.q9, color: PAL["series-3"], label: L("Q9 标签", "Q9 label") }, { pts: sp.q9, color: PAL["series-7"], label: L("Q9 预测", "Q9 prediction") }],
        boxStyle: (d) => ({ "fill-opacity": 0.05 + 0.7 * (d.frame === 1 ? (q4map[d.slot] || 0) : 0) }), boxTip: (d) => d.frame === 1 ? `<br>Q4 ${L("概率", "prob.")} ${fmt(q4map[d.slot], 3)}, ${L("标签", "label")} ${Lb.det_q4[d.slot]}` : "" }),
        legend([[L("Q9 预测（这一步）", "Q9 prediction (at this step)"), PAL["series-7"], "line"], [L("Q9 标签", "Q9 label"), PAL["series-3"], "line"]]),
        el("div", { class: "explain" }, L(`这个样本此刻的官方 L2 = ${fmt(sp.l2, 2)} m。框的填充深浅 = 此刻 Q4 的概率。`, `Official L2 of this sample at this step = ${fmt(sp.l2, 2)} m. Box fill = Q4 probability at this step.`))),
      el("div", {},
        el("div", { class: "grid2", style: "grid-template-columns:1fr 1fr" }, el("div", {}, el("h3", {}, L("Q8 速度", "Q8 speed")), probBars(sp.q8_speed, META.speed, Lb.q8_speed, 120)), el("div", {}, el("h3", {}, L("Q8 转向", "Q8 steering")), probBars(sp.q8_steer, META.steer, Lb.q8_steer, 120))),
        el("h3", {}, L("这个样本的各节点损失（测试模式）", "Node losses on this sample (test mode)")),
        barChart({ cats: NODES, series: [{ name: L("损失", "loss"), color: PAL["series-1"], vals: NODES.map((q) => sp.losses[q] || 0) }], w: 520, h: 180, yLabel: L("损失", "loss"), catLabel: (c) => c.toUpperCase() }))),
    el("div", { class: "grid2" },
      el("div", {}, el("h3", {}, L("验证子集：Q9 L2（m）", "Validation subset: Q9 L2 (m)")), lineChart({ series: [{ name: L("验证 L2", "validation L2"), color: PAL["series-2"], pts: snaps.map((s) => [s.epoch, s.val.l2]) }], xLabel: "epoch", yLabel: "L2 (m)", w: 620, h: 220, marker: sn.epoch, onX: (x) => { state.snap = snaps.reduce((b, s, i) => (Math.abs(s.epoch - x) < Math.abs(snaps[b].epoch - x) ? i : b), 0); renderTrain(); } })),
      el("div", {}, el("h3", {}, L("训练损失（每 10 步平均）与验证子集总损失", "Training loss (10-step mean) and validation-subset total loss")), lineChart({ series: [{ name: L("训练损失", "training loss"), color: PAL["series-1"], pts: ts }, { name: L("验证损失", "validation loss"), color: PAL["series-2"], pts: snaps.map((s) => [s.epoch, s.val.loss]) }], xLabel: "epoch", yLabel: L("总损失", "total loss"), w: 620, h: 220, marker: sn.epoch }),
        legend([[L("训练损失（teacher forcing）", "training loss (teacher forcing)"), PAL["series-1"], "line"], [L("验证子集损失（测试模式）", "validation-subset loss (test mode)"), PAL["series-2"], "line"]])))));
}

/* ------------------------------------------------------------------ tab 6: test */
/* How to read the L2 histogram; every number is computed from TEST.rows. */
function histNote(rows, l2, med) {
  const n = l2.length, pct = (k) => fmt((l2.filter((v) => v < k).length / n) * 100, 0) + "%";
  const big = rows.filter((r) => r[1] >= 3), share = big.reduce((a, r) => a + r[1], 0) / l2.reduce((a, v) => a + v, 0);
  const byScene = {}; big.forEach((r) => (byScene[r[0]] = (byScene[r[0]] || 0) + 1));
  const top = Object.entries(byScene).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([s]) => s);
  const g = (k) => rows.filter((r) => r[2] === k).map((r) => r[1]);
  const ok = g(1), bad = g(0);
  return el("div", { class: "note", html: L(
    `<b>怎么读</b>：① 大部分样本误差很小：${pct(1)} 小于 1 m，${pct(2)} 小于 2 m，中位数 ${fmt(med, 2)} m（一辆车约 4.5 m 长）。
     ② 平均数（${fmt(mean(l2), 2)} m）比中位数高，是被右边的长尾拉高的：误差 ≥ 3 m 的样本只占 ${fmt((big.length / n) * 100, 0)}%，却贡献了 ${fmt(share * 100, 0)}% 的总误差。
     ③ 长尾主要来自场景 ${top.join("、")}（见下面的分场景图），说明模型是在少数路况下明显失手，而不是处处都差。
     ④ Q8 速度档答对的样本平均 L2 ${fmt(mean(ok), 2)} m，答错的 ${fmt(mean(bad), 2)} m：Q9 读 Q8 的答案，上游答错时轨迹往往也跟着错（相关，不等于因果）。`,
    `<b>How to read it</b>: (1) Most samples have a small error: ${pct(1)} are under 1 m and ${pct(2)} under 2 m; the median is ${fmt(med, 2)} m (a car is about 4.5 m long).
     (2) The mean (${fmt(mean(l2), 2)} m) is above the median because of the long tail on the right: samples with an error of 3 m or more are only ${fmt((big.length / n) * 100, 0)}% of the total but contribute ${fmt(share * 100, 0)}% of the total error.
     (3) The tail comes mainly from scenes ${top.join(", ")} (see the per-scene chart below), so the model fails badly in a few situations rather than being mediocre everywhere.
     (4) Samples where Q8's speed class is right average ${fmt(mean(ok), 2)} m; where it is wrong, ${fmt(mean(bad), 2)} m. Q9 reads Q8's answer, so when the upstream answer is wrong the trajectory often is too (a correlation, not proof of cause).`) });
}
function renderTest() {
  const root = $("#tab-test"), T = window.TEST, rows = T.rows, S_ = state.S;
  root.innerHTML = "";
  const l2 = rows.map((r) => r[1]).sort((a, b) => a - b);
  const med = l2[Math.floor(l2.length / 2)];
  const better = l2.filter((v) => v < S_.l2).length / l2.length;
  root.append(el("div", { class: "card" }, el("h2", {}, L("第 6 步：在整个测试集上评估", "Step 6: evaluation on the whole test split")),
    el("div", { class: "explain", html: L(
      `前面几页只看<b>一个样本</b>；这一页看的是<b>全部 ${rows.length.toLocaleString()} 个测试样本</b>（V2V4Real 官方测试集的 9 个场景，训练和选模型时都没见过），所以和选哪个样本无关。测试时：不算梯度、关掉 dropout，九个头按思维图依次回答，<b>子节点读的是模型自己的答案</b>（没有 teacher forcing）。下面是 S3 seed 0（best.pt）的结果。`,
      `The earlier tabs look at <b>one sample</b>; this tab covers <b>all ${rows.length.toLocaleString()} test samples</b> (the 9 scenes of the official V2V4Real test split, never seen in training or model selection), so it does not depend on the sample. At test time no gradients are computed, dropout is off, the nine heads answer in graph order, and <b>children read the model's own answers</b> (no teacher forcing). Results below are for S3 seed 0 (best.pt).`) }),
    el("div", { class: "tiles" },
      el("div", { class: "tile" }, el("div", { class: "v" }, fmt(mean(l2), 3) + " m"), el("div", { class: "k" }, L("Q9 官方 L2 平均", "mean Q9 official L2"))),
      el("div", { class: "tile" }, el("div", { class: "v" }, fmt(med, 3) + " m"), el("div", { class: "k" }, L("Q9 L2 中位数", "median Q9 L2"))),
      el("div", { class: "tile" }, el("div", { class: "v" }, fmt(mean(rows.map((r) => r[2])) * 100, 1) + "%"), el("div", { class: "k" }, L("Q8 速度类别准确率", "Q8 speed accuracy"))),
      el("div", { class: "tile" }, el("div", { class: "v" }, fmt(mean(rows.map((r) => r[3])) * 100, 1) + "%"), el("div", { class: "k" }, L("Q8 转向类别准确率", "Q8 steering accuracy"))),
      el("div", { class: "tile" }, el("div", { class: "v" }, fmt(S_.l2, 2) + " m"), el("div", { class: "k" }, L(`报告例子的 L2（${fmt(better * 100, 0)}% 的样本比它好）`, `report example's L2 (${fmt(better * 100, 0)}% of samples do better)`))))));
  const bw = 0.25, nb = 32;
  const counts = Array(nb + 1).fill(0);
  l2.forEach((v) => counts[Math.min(nb, Math.floor(v / bw))]++);
  const cats = counts.map((_, i) => i * bw);
  const exBin = Math.min(nb, Math.floor(S_.l2 / bw));
  root.append(el("div", { class: "card" }, el("h3", {}, L("每个测试样本的 Q9 L2 分布（每格 0.25 m）", "Distribution of Q9 L2 over test samples (0.25 m bins)")),
    barChart({ cats, series: [{ name: L("样本数", "samples"), color: PAL["series-1"], vals: counts }], w: 900, h: 260, yLabel: L("样本数", "samples"),
      colorFn: (i) => (i === exBin ? PAL["series-2"] : null),
      catLabel: (c) => (c % 1 === 0 ? (c >= nb * bw ? `≥${c}` : String(c)) : ""),
      tipFn: (i) => `${i < nb ? `${fmt(i * bw, 2)}–${fmt((i + 1) * bw, 2)} m` : `≥ ${nb * bw} m`}: <b>${counts[i]}</b> ${L("个样本", "samples")}` + (i === exBin ? L("<br>报告例子在这一格", "<br>the report example is in this bin") : "") }),
    legend([[L("全部测试样本", "all test samples"), PAL["series-1"]], [L("报告例子所在的格", "bin containing the report example"), PAL["series-2"]]]),
    histNote(rows, l2, med)));
  const scen =[...new Set(rows.map((r) => r[0]))].sort((a, b) => a - b);
  const sm = scen.map((s) => mean(rows.filter((r) => r[0] === s).map((r) => r[1])));
  const sc = scen.map((s) => rows.filter((r) => r[0] === s).length);
  const M = T.metrics;
  const mrow = (name, keyf) => el("tr", {}, el("td", { class: "l" }, name), ...["s1", "s3"].flatMap((m) => [0, 1, 2].map((s) => el("td", {}, M[`${m}_seed${s}`] ? keyf(M[`${m}_seed${s}`]) : "–"))));
  root.append(el("div", { class: "grid2" },
    el("div", { class: "card" }, el("h3", {}, L("按场景的平均 Q9 L2", "Mean Q9 L2 per scene")),
      barChart({ cats: scen, series: [{ name: L("平均 L2", "mean L2"), color: PAL["series-1"], vals: sm }], w: 560, h: 240, yLabel: "L2 (m)", catLabel: (c) => L(`场景${c}`, `scene ${c}`), colorFn: (i) => (scen[i] === S_.scenario ? PAL["series-2"] : null), tipFn: (i) => L(`场景 ${scen[i]}：平均 <b>${fmt(sm[i], 3)} m</b>（${sc[i]} 个样本）`, `scene ${scen[i]}: mean <b>${fmt(sm[i], 3)} m</b> (${sc[i]} samples)`) }),
      el("div", { class: "explain" }, L(`橙色 = 报告例子所在的场景 ${S_.scenario}。不同场景难度差别很大（路况、车速、是否转弯），所以报告用 bootstrap 按场景估计置信区间。`, `Orange = scene ${S_.scenario}, which contains the report example. Scenes differ a lot in difficulty (road, speed, turning), which is why the report bootstraps over scenes for confidence intervals.`))),
    el("div", { class: "card" }, el("h3", {}, L("S1（直接规划）vs S3（Small-GoT），各 3 个 seed", "S1 (direct planning) vs S3 (Small-GoT), 3 seeds each")),
      el("table", {}, el("tr", {}, el("th", { class: "l" }, L("指标", "metric")), ...["S1", "S3"].flatMap((m) => [0, 1, 2].map((s) => el("th", {}, `${m} s${s}`)))),
        mrow(L("Q9 L2 官方平均 (m)", "Q9 official L2 (m)"), (r) => fmt(r.test_q9_l2_official_avg, 3)),
        mrow(L("L2 1 秒", "L2 1 s"), (r) => fmt(r.test_q9_l2_official_1s, 3)), mrow(L("L2 2 秒", "L2 2 s"), (r) => fmt(r.test_q9_l2_official_2s, 3)), mrow(L("L2 3 秒", "L2 3 s"), (r) => fmt(r.test_q9_l2_official_3s, 3)),
        mrow(L("Q8 速度准确率", "Q8 speed accuracy"), (r) => (r.test_q8_speed_acc !== undefined ? fmt(r.test_q8_speed_acc * 100, 1) + "%" : "–")),
        mrow("best epoch", (r) => r.best_epoch + 1)),
      el("div", { class: "note" }, L("数字来自 results/*/seed*/test_metrics.json。S1 只有 Q9 一个头（同样大小的编码器），用来检验中间监督有没有帮助。", "Numbers from results/*/seed*/test_metrics.json. S1 has only the Q9 head (same-size encoder) and tests whether the intermediate supervision helps.")))));
}

/* ------------------------------------------------------------------ app */
const RENDER = { overview: renderOverview, raw: renderRaw, token: renderToken, tf: renderTF, heads: renderHeads, loss: renderLoss, train: renderTrain, test: renderTest };
function renderChrome() {
  document.documentElement.lang = state.lang === "en" ? "en" : "zh-CN";
  $("#title").textContent = L("Small-GoT (S3)：从原始数据到训练与测试", "Small-GoT (S3): from raw data to training and testing");
  $("#subtitle").innerHTML = L(
    "所有数字来自真实数据（V2V4Real 测试集 + V2V-GoT-QA 标签）和训练好的 S3 模型 <code>results/s3/seed0/best.pt</code>。坐标系：提问车 t 时刻的位置为原点，x 朝前，y 朝右，单位米。",
    "All numbers come from real data (V2V4Real test split + V2V-GoT-QA labels) and the trained S3 model <code>results/s3/seed0/best.pt</code>. Frame: the asker at time t is the origin, x forward, y right, metres.");
  const S_ = state.S;
  $("#sampleInfo").textContent = L(
    `样本：报告例子 · 测试集第 ${S_.index} 个 · 场景 ${S_.scenario} · 帧 ${S_.t} · 提问车 ${S_.asker === "ego" ? "CAV_EGO" : "CAV_1"} · ${S_.tokens.length} 个 token · Q9 官方 L2 = ${fmt(S_.l2, 2)} m`,
    `Sample: report example · test index ${S_.index} · scene ${S_.scenario} · frame ${S_.t} · asker ${S_.asker === "ego" ? "CAV_EGO" : "CAV_1"} · ${S_.tokens.length} tokens · Q9 official L2 = ${fmt(S_.l2, 2)} m`);
  const nav = $("#nav");
  nav.innerHTML = "";
  TABS().forEach(([id, label]) => nav.append(el("button", { "data-tab": id, class: id === state.tab ? "on" : null, onclick: () => { state.tab = id; render(); window.scrollTo(0, 0); } }, label)));
  document.querySelectorAll("#langSeg button").forEach((b) => b.classList.toggle("on", b.dataset.lang === state.lang));
}
function render() {
  renderChrome();
  document.querySelectorAll("section.tab").forEach((s) => s.classList.toggle("on", s.id === "tab-" + state.tab));
  RENDER[state.tab]();
}
function init() {
  readPalette();
  const S_ = state.S;
  state.token = Math.min(2 + S_.n, S_.tokens.length - 1);
  state.key = 2 + S_.n;
  document.querySelectorAll("#langSeg button").forEach((b) => b.addEventListener("click", () => { state.lang = b.dataset.lang; localStorage.setItem("smallgot-viz-lang", state.lang); render(); }));
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readPalette(); render(); });
  const h = new URLSearchParams(location.hash.slice(1));  // optional deep link: index.html#tab=tf&lang=en
  if (h.get("tab") && RENDER[h.get("tab")]) state.tab = h.get("tab");
  if (h.get("node") && NODES.includes(h.get("node"))) state.node = h.get("node");
  if (h.get("step")) state.tfStep = clamp(+h.get("step") - 1, 0, 8);
  if (h.get("lang")) state.lang = h.get("lang") === "en" ? "en" : "zh";
  render();
  if (h.get("card")) {  // index.html#tab=heads&card=1 starts the page at that card (used to frame screenshots)
    const sec = $(`#tab-${state.tab}`);
    let c = sec.querySelectorAll(".card")[+h.get("card")];
    while (c && c.parentElement !== sec) c = c.parentElement;
    for (let e = c && c.previousElementSibling; e; e = e.previousElementSibling) e.style.display = "none";
  }
}
init();
