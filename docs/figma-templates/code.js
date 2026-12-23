// =====================================================================
// Team 5709 — Report design templates generator (Figma plugin)
// Builds: Design Research board, header/footer components, 10 design
// directions × 13 A4 pages. Layout only — no report content.
// =====================================================================

const A4W = 595, A4H = 842;
const TEAM = 'Team 5709';
const ZIPNAME = '5709_xTerra.zip';
const PREFIX = '5709 · ';

// ---------- colour + paint helpers ----------
function hex(h) {
  h = h.replace('#', '');
  return { r: parseInt(h.slice(0, 2), 16) / 255, g: parseInt(h.slice(2, 4), 16) / 255, b: parseInt(h.slice(4, 6), 16) / 255 };
}
function paint(h, op) {
  const p = { type: 'SOLID', color: hex(h) };
  if (op != null && op < 1) p.opacity = op;
  return p;
}
function grad(stops, angle) {
  // angle: 0 = left→right, 90 = top→bottom
  const a = (angle || 0) * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return {
    type: 'GRADIENT_LINEAR',
    gradientTransform: [[c, s, 0.5 - c / 2 - s / 2], [-s, c, 0.5 + s / 2 - c / 2]],
    gradientStops: stops.map(function (st) { const k = hex(st[1]); return { position: st[0], color: { r: k.r, g: k.g, b: k.b, a: st[2] == null ? 1 : st[2] } }; })
  };
}
function setEffects(node, effects) {
  try { node.effects = effects; }
  catch (e) {
    try { node.effects = effects.map(function (x) { const y = Object.assign({}, x); delete y.blurType; return y; }); } catch (e2) { }
  }
}
function blur(r) { return { type: 'LAYER_BLUR', blurType: 'NORMAL', radius: r, visible: true }; }
function bgBlur(r) { return { type: 'BACKGROUND_BLUR', blurType: 'NORMAL', radius: r, visible: true }; }
function shadow(y, r, h, a) { const k = hex(h); return { type: 'DROP_SHADOW', color: { r: k.r, g: k.g, b: k.b, a: a }, offset: { x: 0, y: y }, radius: r, spread: 0, visible: true, blendMode: 'NORMAL' }; }

// ---------- deterministic random ----------
let _seed = 5709;
function rnd() { _seed |= 0; _seed = _seed + 0x6D2B79F5 | 0; let t = Math.imul(_seed ^ _seed >>> 15, 1 | _seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }
function reseed(s) { _seed = s; }

// ---------- fonts ----------
const F = { fam: '', reg: null, bold: null, med: null, light: null, ital: null, boldItal: null, note: '' };
async function pickFonts() {
  const list = await figma.listAvailableFontsAsync();
  const byFam = {};
  list.forEach(function (f) { (byFam[f.fontName.family] = byFam[f.fontName.family] || []).push(f.fontName.style); });
  const order = ['Helvetica', 'Helvetica Neue', 'Arimo', 'Liberation Sans', 'Arial', 'Inter'];
  let fam = order.find(function (f) { return byFam[f]; });
  if (!fam) fam = list[0].fontName.family;
  const st = byFam[fam];
  function pick(c) { const s = c.find(function (x) { return st.indexOf(x) >= 0; }); return { family: fam, style: s || st[0] }; }
  F.fam = fam;
  F.reg = pick(['Regular', 'Roman', 'Book', 'Normal']);
  F.bold = pick(['Bold', 'Semi Bold', 'Semibold', 'Medium', 'Regular']);
  F.med = pick(['Medium', 'Bold', 'Regular']);
  F.light = pick(['Light', 'Regular', 'Roman']);
  F.ital = pick(['Oblique', 'Italic', 'Regular', 'Roman']);
  F.boldItal = pick(['Bold Oblique', 'Bold Italic', 'Bold']);
  const all = [F.reg, F.bold, F.med, F.light, F.ital, F.boldItal];
  for (let i = 0; i < all.length; i++) await figma.loadFontAsync(all[i]);
  F.note = fam === 'Helvetica' ? 'Helvetica (as requested)' : (fam + ' — Helvetica not available in this Figma; closest match used');
}

// ---------- node helpers ----------
function R(p, x, y, w, h, fill, o) {
  o = o || {};
  const r = figma.createRectangle();
  p.appendChild(r);
  r.x = x; r.y = y; r.resize(Math.max(w, 0.01), Math.max(h, 0.01));
  r.fills = fill ? [typeof fill === 'string' ? paint(fill, o.op) : fill] : [];
  if (o.r) r.cornerRadius = o.r;
  if (o.stroke) { r.strokes = [paint(o.stroke, o.sop)]; r.strokeWeight = o.sw || 0.5; r.strokeAlign = o.align || 'INSIDE'; if (o.dash) r.dashPattern = o.dash; }
  if (o.name) r.name = o.name;
  if (o.rot) r.rotation = o.rot;
  return r;
}
function E(p, x, y, w, h, fill, o) {
  o = o || {};
  const e = figma.createEllipse();
  p.appendChild(e);
  e.x = x; e.y = y; e.resize(w, h);
  e.fills = fill ? [typeof fill === 'string' ? paint(fill, o.op) : fill] : [];
  if (o.stroke) { e.strokes = [paint(o.stroke, o.sop)]; e.strokeWeight = o.sw || 0.5; }
  if (o.name) e.name = o.name;
  return e;
}
function HL(p, x, y, w, t, c, op) { return R(p, x, y, w, t || 0.5, c, { op: op, name: 'rule' }); }
function VL(p, x, y, h, t, c, op) { return R(p, x, y, t || 0.5, h, c, { op: op, name: 'rule' }); }
function G(p, name, x, y, w, h, clip) {
  const f = figma.createFrame();
  p.appendChild(f);
  f.name = name; f.x = x; f.y = y; f.resize(Math.max(w, 1), Math.max(h, 1));
  f.fills = []; f.clipsContent = !!clip;
  return f;
}
function TX(p, str, x, y, o) {
  o = o || {};
  const t = figma.createText();
  t.fontName = o.font || F.reg;
  t.fontSize = o.size || 9;
  t.characters = String(str);
  t.fills = [paint(o.color || '#111111', o.op)];
  if (o.lh) t.lineHeight = { unit: 'PIXELS', value: o.lh };
  if (o.ls != null) t.letterSpacing = { unit: 'PERCENT', value: o.ls };
  if (o.upper) t.textCase = 'UPPER';
  if (o.align) t.textAlignHorizontal = o.align;
  p.appendChild(t);
  if (o.w) { t.textAutoResize = 'HEIGHT'; t.resize(o.w, Math.max(t.height, 1)); }
  else t.textAutoResize = 'WIDTH_AND_HEIGHT';
  t.x = x; t.y = y;
  if (o.anchor === 'end') t.x = x - t.width;
  if (o.anchor === 'middle') t.x = x - t.width / 2;
  if (o.vmid) t.y = y - t.height / 2;
  if (o.name) t.name = o.name;
  return t;
}
function SV(p, svg, x, y, name) {
  const n = figma.createNodeFromSvg(svg);
  p.appendChild(n);
  n.x = x; n.y = y; n.name = name || 'vector';
  n.fills = []; n.clipsContent = false;
  return n;
}
function svgWrap(w, h, body) {
  return '<svg xmlns="http://www.w3.org/2000/svg" width="' + w + '" height="' + h + '" viewBox="0 0 ' + w + ' ' + h + '">' + body + '</svg>';
}

// placeholder "text" — grey lines
function bars(p, x, y, w, n, lead, color, o) {
  o = o || {};
  const bh = o.bh || 3;
  const g = G(p, o.name || 'Placeholder text', x, y, w, n * lead, false);
  for (let i = 0; i < n; i++) {
    const last = (i === n - 1) && o.short !== false;
    const ww = last ? w * (0.3 + rnd() * 0.5) : (o.ragged ? w * (0.86 + rnd() * 0.14) : w);
    R(g, 0, i * lead + (lead - bh) / 2, ww, bh, color, { r: bh / 2 });
  }
  return g;
}


// =====================================================================
// Domain figures — wheeled-legged quadruped, drawn as editable vectors
// Each returns { svg: <svg ...>, labels: [{x,y,t,size,anchor,color,bold}] }
// =====================================================================

function f2(n) { return Math.round(n * 10) / 10; }

// Side-view DHAV-Hy style wheeled-legged quadruped, local box 0..232 × 0..142 (ground at y=142)
// mode: 'solid' | 'line'
function robotFrag(P, mode, o) {
  o = o || {};
  const line = mode === 'line';
  const ink = o.ink || P.ink, body = o.body || (line ? 'none' : P.acc), mute = o.mute || P.mute;
  const sw = o.sw || (line ? 1.4 : 0);
  const legW = line ? 1.6 : 9, calfW = line ? 1.6 : 7;
  function leg(hx, hy, kx, ky, wx, wy, op) {
    let s = '<g opacity="' + op + '">';
    if (line) {
      s += '<path d="M' + hx + ' ' + hy + ' L' + kx + ' ' + ky + ' L' + wx + ' ' + wy + '" fill="none" stroke="' + ink + '" stroke-width="' + legW + '" stroke-linecap="round" stroke-linejoin="round"/>';
      s += '<circle cx="' + wx + '" cy="' + wy + '" r="20" fill="none" stroke="' + ink + '" stroke-width="' + sw + '"/>';
      s += '<circle cx="' + wx + '" cy="' + wy + '" r="7" fill="none" stroke="' + ink + '" stroke-width="' + sw + '"/>';
      s += '<circle cx="' + hx + '" cy="' + hy + '" r="7" fill="none" stroke="' + ink + '" stroke-width="' + sw + '"/>';
      s += '<circle cx="' + kx + '" cy="' + ky + '" r="4" fill="none" stroke="' + ink + '" stroke-width="' + sw + '"/>';
    } else {
      s += '<line x1="' + hx + '" y1="' + hy + '" x2="' + kx + '" y2="' + ky + '" stroke="' + mute + '" stroke-width="' + legW + '" stroke-linecap="round"/>';
      s += '<line x1="' + kx + '" y1="' + ky + '" x2="' + wx + '" y2="' + wy + '" stroke="' + mute + '" stroke-width="' + calfW + '" stroke-linecap="round"/>';
      s += '<circle cx="' + wx + '" cy="' + wy + '" r="20" fill="' + ink + '"/>';
      s += '<circle cx="' + wx + '" cy="' + wy + '" r="12" fill="' + mute + '"/>';
      s += '<circle cx="' + wx + '" cy="' + wy + '" r="4" fill="' + ink + '"/>';
      s += '<circle cx="' + hx + '" cy="' + hy + '" r="8" fill="' + mute + '" stroke="' + ink + '" stroke-width="1"/>';
      s += '<circle cx="' + kx + '" cy="' + ky + '" r="5" fill="' + ink + '"/>';
    }
    return s + '</g>';
  }
  let s = '';
  // far-side legs (offset, faded)
  s += leg(58, 42, 36, 80, 62, 116, 0.35) + leg(178, 42, 156, 80, 182, 116, 0.35);
  // body
  if (line) {
    s += '<rect x="20" y="20" width="182" height="34" rx="8" fill="none" stroke="' + ink + '" stroke-width="' + sw + '"/>';
    s += '<rect x="198" y="26" width="20" height="22" rx="4" fill="none" stroke="' + ink + '" stroke-width="' + sw + '"/>';
    s += '<line x1="30" y1="28" x2="190" y2="28" stroke="' + ink + '" stroke-width="0.6" opacity="0.6"/>';
  } else {
    s += '<rect x="20" y="20" width="182" height="34" rx="8" fill="' + body + '"/>';
    s += '<rect x="20" y="20" width="182" height="8" rx="4" fill="' + ink + '" opacity="0.18"/>';
    s += '<rect x="198" y="26" width="20" height="22" rx="4" fill="' + ink + '"/>';
    s += '<circle cx="209" cy="33" r="2.6" fill="' + mute + '"/><circle cx="209" cy="42" r="2.6" fill="' + mute + '"/>';
  }
  // near-side legs
  s += leg(52, 48, 30, 86, 56, 122, 1) + leg(172, 48, 150, 86, 176, 122, 1);
  return s;
}
// place robot fragment inside a figure: fits width rw, ground at gy
function robotAt(P, mode, x, gy, rw, o) {
  const sc = rw / 232;
  return '<g transform="translate(' + f2(x) + ' ' + f2(gy - 142 * sc) + ') scale(' + f2(sc * 1000) / 1000 + ')">' + robotFrag(P, mode, o) + '</g>';
}
function arrow(x1, y1, x2, y2, c, w, dash) {
  const a = Math.atan2(y2 - y1, x2 - x1), L = 5 + w;
  const p1 = (x2 - L * Math.cos(a - 0.45)) + ' ' + (y2 - L * Math.sin(a - 0.45));
  const p2 = (x2 - L * Math.cos(a + 0.45)) + ' ' + (y2 - L * Math.sin(a + 0.45));
  return '<line x1="' + f2(x1) + '" y1="' + f2(y1) + '" x2="' + f2(x2 - 2 * Math.cos(a)) + '" y2="' + f2(y2 - 2 * Math.sin(a)) + '" stroke="' + c + '" stroke-width="' + w + '"' + (dash ? ' stroke-dasharray="' + dash + '"' : '') + '/>' +
    '<path d="M' + f2(x2) + ' ' + f2(y2) + ' L' + p1.split(' ').map(f2).join(' ') + ' L' + p2.split(' ').map(f2).join(' ') + ' Z" fill="' + c + '"/>';
}
function axes(x0, y0, w, h, P, gridN) {
  let s = '';
  for (let i = 1; i <= (gridN || 4); i++) { const y = y0 + h - h * i / (gridN || 4); s += '<line x1="' + x0 + '" y1="' + f2(y) + '" x2="' + (x0 + w) + '" y2="' + f2(y) + '" stroke="' + P.grid + '" stroke-width="0.5"/>'; }
  s += '<line x1="' + x0 + '" y1="' + y0 + '" x2="' + x0 + '" y2="' + (y0 + h) + '" stroke="' + P.ink + '" stroke-width="0.8"/>';
  s += '<line x1="' + x0 + '" y1="' + (y0 + h) + '" x2="' + (x0 + w) + '" y2="' + (y0 + h) + '" stroke="' + P.ink + '" stroke-width="0.8"/>';
  for (let i = 1; i <= 5; i++) { const x = x0 + w * i / 5; s += '<line x1="' + f2(x) + '" y1="' + (y0 + h) + '" x2="' + f2(x) + '" y2="' + (y0 + h + 3) + '" stroke="' + P.ink + '" stroke-width="0.6"/>'; }
  return s;
}
function poly(pts, c, w, o) {
  o = o || {};
  return '<path d="' + pts.map(function (p, i) { return (i ? 'L' : 'M') + f2(p[0]) + ' ' + f2(p[1]); }).join(' ') + (o.close ? ' Z' : '') + '" fill="' + (o.fill || 'none') + '"' + (o.fop ? ' fill-opacity="' + o.fop + '"' : '') + ' stroke="' + c + '" stroke-width="' + w + '"' + (o.dash ? ' stroke-dasharray="' + o.dash + '"' : '') + ' stroke-linejoin="round" stroke-linecap="round"/>';
}
function L(x, y, t, o) { o = o || {}; return { x: x, y: y, t: t, size: o.size || 6.5, anchor: o.anchor || 'start', color: o.color, bold: o.bold, vmid: o.vmid !== false }; }

const FIG = {};

FIG.robot = function (w, h, P) {
  let s = '', lb = [];
  const gy = h - 16;
  s += '<line x1="8" y1="' + gy + '" x2="' + (w - 8) + '" y2="' + gy + '" stroke="' + P.ink + '" stroke-width="0.8"/>';
  for (let x = 12; x < w - 8; x += 8) s += '<line x1="' + x + '" y1="' + gy + '" x2="' + (x - 5) + '" y2="' + (gy + 5) + '" stroke="' + P.grid + '" stroke-width="0.6"/>';
  const rw = Math.min(w * 0.55, (gy - 14) * 232 / 142);
  const rx = w * 0.3 - rw / 2 + 10;
  s += robotAt(P, 'solid', rx, gy, rw);
  const top = gy - 142 * rw / 232;
  const ax = rx + rw + 18;
  s += arrow(ax, top + 30, Math.min(ax + 70, w - 10), top + 30, P.acc, 1.6);
  s += arrow(ax, top + 30, ax + 30, top + 54, P.acc2, 1.2);
  s += '<path d="M' + (ax - 4) + ' ' + (top + 6) + ' A 16 10 0 1 1 ' + (ax + 20) + ' ' + (top + 2) + '" fill="none" stroke="' + P.acc3 + '" stroke-width="1.2"/>';
  lb.push(L(Math.min(ax + 70, w - 10), top + 22, 'v_x', { anchor: 'end', bold: true }));
  lb.push(L(ax + 34, top + 58, 'v_y'));
  lb.push(L(ax + 24, top - 4, 'yaw'));
  lb.push(L(rx + rw * 0.5, top - 8, 'IMU + joint states (blind)', { anchor: 'middle', size: 6 }));
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.kin = function (w, h, P) {
  let s = '', lb = [];
  const gy = h - 12, rw = Math.min(w * 0.62, (gy - 10) * 232 / 142), rx = 10, sc = rw / 232, top = gy - 142 * sc;
  s += '<line x1="6" y1="' + gy + '" x2="' + (w - 6) + '" y2="' + gy + '" stroke="' + P.grid + '" stroke-width="0.8"/>';
  s += robotAt(P, 'line', rx, gy, rw, { ink: P.ink });
  const J = [[52, 48, 'hip'], [30, 86, 'thigh/knee'], [56, 122, 'wheel'], [172, 48, 'hip'], [150, 86, 'knee'], [176, 122, 'wheel']];
  const cols = [P.acc, P.acc2, P.acc3];
  J.forEach(function (j, i) { s += '<circle cx="' + f2(rx + j[0] * sc) + '" cy="' + f2(top + j[1] * sc) + '" r="3.2" fill="' + cols[i % 3] + '"/>'; });
  s += '<rect x="' + f2(rx + 95 * sc) + '" y="' + f2(top + 26 * sc) + '" width="' + f2(26 * sc) + '" height="' + f2(18 * sc) + '" fill="' + P.acc + '" opacity="0.25" stroke="' + P.acc + '" stroke-width="0.8"/>';
  const lx = rx + rw + 14;
  const items = [['Hip abduction (4)', P.acc], ['Thigh / knee (4)', P.acc2], ['Calf to wheel (4)', P.acc2], ['Wheel, velocity (4)', P.acc3], ['IMU (body)', P.acc]];
  items.forEach(function (it, i) {
    const y = 14 + i * Math.min(18, (h - 24) / 5);
    s += '<circle cx="' + lx + '" cy="' + f2(y) + '" r="3" fill="' + it[1] + '"/>';
    lb.push(L(lx + 7, y, it[0]));
  });
  lb.push(L(lx, h - 14, '16-dim action · 50 Hz', { bold: true }));
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.terrain = function (w, h, P) {
  let s = '', lb = [];
  const names = ['Flat', 'Slope 15°', 'Slope 25°', 'Rough', 'Obstacles ≤ 10 cm', 'Payload 10 kg'];
  const n = names.length, gap = 8, tw = (w - 16 - gap * (n - 1)) / n, th = h - 34;
  for (let i = 0; i < n; i++) {
    const x = 8 + i * (tw + gap), y = 6;
    s += '<rect x="' + f2(x) + '" y="' + y + '" width="' + f2(tw) + '" height="' + f2(th) + '" fill="' + P.paper + '" stroke="' + P.grid + '" stroke-width="0.6"/>';
    const by = y + th - 10;
    let pts = [];
    if (i === 0 || i === 5) pts = [[x + 4, by], [x + tw - 4, by]];
    if (i === 1) pts = [[x + 4, by], [x + tw - 4, by - (tw - 8) * 0.268]];
    if (i === 2) pts = [[x + 4, by], [x + tw - 4, by - (tw - 8) * 0.466]];
    if (i === 3) { for (let k = 0; k <= 12; k++) pts.push([x + 4 + (tw - 8) * k / 12, by - (k % 2 ? 4 + rnd() * 5 : rnd() * 3)]); }
    if (i === 4) pts = [[x + 4, by], [x + tw * 0.3, by], [x + tw * 0.3, by - 9], [x + tw * 0.48, by - 9], [x + tw * 0.48, by], [x + tw * 0.66, by], [x + tw * 0.66, by - 6], [x + tw * 0.8, by - 6], [x + tw * 0.8, by], [x + tw - 4, by]];
    s += poly(pts.concat([[x + tw - 4, by + 6], [x + 4, by + 6]]), P.ink, 0.9, { fill: P.mute, fop: 0.6, close: true });
    const rw = Math.min(tw * 0.62, th * 0.9);
    const cx = x + tw / 2 - rw / 2;
    let gy = by;
    if (i === 1) gy = by - (tw / 2 - 4) * 0.268;
    if (i === 2) gy = by - (tw / 2 - 4) * 0.466;
    if (i === 3) gy = by - 4;
    const ang = i === 1 ? -15 : (i === 2 ? -25 : 0);
    s += '<g transform="rotate(' + ang + ' ' + f2(x + tw / 2) + ' ' + f2(gy) + ')">' + robotAt(P, 'solid', cx, gy, rw) + '</g>';
    if (i === 5) s += '<rect x="' + f2(x + tw / 2 - rw * 0.22) + '" y="' + f2(gy - rw * 0.62 - 10) + '" width="' + f2(rw * 0.44) + '" height="10" fill="' + P.acc2 + '"/>';
    lb.push(L(x + tw / 2, y + th + 9, names[i], { anchor: 'middle' }));
  }
  s += arrow(10, h - 6, w - 10, h - 6, P.acc, 1);
  lb.push(L(w / 2, h - 12, 'curriculum difficulty', { anchor: 'middle', size: 5.5, color: P.acc }));
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.pipeline = function (w, h, P) {
  let s = '', lb = [];
  const bh = Math.min(32, h * 0.26), y1 = h * 0.24, y2 = h * 0.60, fy = y2 + bh / 2 + 9;
  const bx = [['Proprio.\nhistory', 0.07], ['Encoder', 0.25], ['z + cmd', 0.41], ['Actor MLP', 0.56], ['16 actions', 0.71], ['PD + wheel\nvel. ctrl', 0.86]];
  const bw = w * 0.12;
  bx.forEach(function (b, i) {
    const cx = w * b[1], x = cx - bw / 2;
    const hl = i === 1 || i === 3;
    s += '<rect x="' + f2(x) + '" y="' + f2(y1 - bh / 2) + '" width="' + f2(bw) + '" height="' + f2(bh) + '" rx="3" fill="' + (hl ? P.acc : P.paper) + '" fill-opacity="' + (hl ? 0.14 : 1) + '" stroke="' + (hl ? P.acc : P.ink) + '" stroke-width="0.9"/>';
    if (i === 0) for (let k = 1; k <= 3; k++) s += '<rect x="' + f2(x - k * 3) + '" y="' + f2(y1 - bh / 2 - k * 3) + '" width="' + f2(bw) + '" height="' + f2(bh) + '" rx="3" fill="none" stroke="' + P.ink + '" stroke-width="0.5" opacity="' + (0.5 - k * 0.12) + '"/>';
    b[0].split('\n').forEach(function (t, k, a) { lb.push(L(cx, y1 + (k - (a.length - 1) / 2) * 8, t, { anchor: 'middle', bold: hl })); });
    if (i < bx.length - 1) s += arrow(x + bw + 2, y1, w * bx[i + 1][1] - bw / 2 - 2, y1, P.ink, 0.9);
  });
  // teacher branch
  const tx = w * 0.25;
  s += '<rect x="' + f2(w * 0.07 - bw / 2) + '" y="' + f2(y2 - bh / 2) + '" width="' + f2(bw) + '" height="' + f2(bh) + '" rx="3" fill="' + P.paper + '" stroke="' + P.ink + '" stroke-width="0.6" stroke-dasharray="3 2"/>';
  lb.push(L(w * 0.07, y2 - 4, 'Privileged', { anchor: 'middle' })); lb.push(L(w * 0.07, y2 + 4, 'obs. (sim)', { anchor: 'middle' }));
  s += '<rect x="' + f2(tx - bw / 2) + '" y="' + f2(y2 - bh / 2) + '" width="' + f2(bw) + '" height="' + f2(bh) + '" rx="3" fill="' + P.acc2 + '" fill-opacity="0.14" stroke="' + P.acc2 + '" stroke-width="0.9" stroke-dasharray="3 2"/>';
  lb.push(L(tx, y2, 'Teacher', { anchor: 'middle' }));
  s += arrow(w * 0.07 + bw / 2 + 2, y2, tx - bw / 2 - 2, y2, P.ink, 0.7, '3 2');
  s += arrow(tx, y2 - bh / 2 - 2, tx, y1 + bh / 2 + 3, P.acc2, 0.9, '3 2');
  lb.push(L(tx + 5, (y1 + y2) / 2, 'distill / regress', { size: 5.5, color: P.acc2 }));
  // robot at end
  const rx = w * 0.86, rw = Math.min(w * 0.12, (h - y2) * 1.2);
  s += robotAt(P, 'solid', rx - rw / 2, h - 6, rw);
  s += arrow(rx, y1 + bh / 2 + 2, rx, h - 8 - rw * 0.62, P.ink, 0.9);
  // feedback
  s += poly([[rx - rw / 2 - 6, fy], [w * 0.07, fy], [w * 0.07, y2 + bh / 2 + 2]], P.ink, 0.6, { dash: '2 2' });
  lb.push(L(w * 0.45, fy + 7, 'joint states + IMU (feedback)', { anchor: 'middle', size: 5.5 }));
  return { svg: svgWrap(w, h, s), labels: lb };
};

function smooth(n, f) { const a = []; for (let i = 0; i <= n; i++) a.push(f(i / n)); return a; }
FIG.track = function (w, h, P) {
  let s = '', lb = [];
  const x0 = 26, y0 = 10, pw = w - x0 - 70, ph = h - 32;
  s += axes(x0, y0, pw, ph, P, 4);
  const cmd = [[0, 0], [0.12, 0], [0.12, 0.85], [0.6, 0.85], [0.6, 0.5], [1, 0.5]];
  s += poly(cmd.map(function (p) { return [x0 + p[0] * pw, y0 + ph - p[1] * ph]; }), P.ink, 0.9, { dash: '3 2' });
  const m = smooth(80, function (t) { let v = t < 0.12 ? 0 : (t < 0.6 ? 0.85 * (1 - Math.exp(-(t - 0.12) * 22)) : 0.5 + 0.35 * Math.exp(-(t - 0.6) * 25)); v += (rnd() - 0.5) * 0.03; return [x0 + t * pw, y0 + ph - v * ph]; });
  s += poly(m, P.acc, 1.3);
  const lat = smooth(80, function (t) { let v = 0.12 + 0.1 * Math.sin(t * 18) * (t > 0.3 ? 1 : 0.3) + (rnd() - 0.5) * 0.02; return [x0 + t * pw, y0 + ph - v * ph]; });
  s += poly(lat, P.acc2, 1);
  const lx = x0 + pw + 10;
  [['command', P.ink, '3 2'], ['measured v_x', P.acc, ''], ['measured v_y', P.acc2, '']].forEach(function (it, i) {
    s += '<line x1="' + lx + '" y1="' + (y0 + 6 + i * 12) + '" x2="' + (lx + 12) + '" y2="' + (y0 + 6 + i * 12) + '" stroke="' + it[1] + '" stroke-width="1.2"' + (it[2] ? ' stroke-dasharray="' + it[2] + '"' : '') + '/>';
    lb.push(L(lx + 16, y0 + 6 + i * 12, it[0]));
  });
  lb.push(L(x0 + pw / 2, h - 6, 'time (s)', { anchor: 'middle' }));
  lb.push(L(4, y0 + 2, 'v (m/s)'));
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.cot = function (w, h, P) {
  let s = '', lb = [];
  const x0 = 24, y0 = 8, pw = w - x0 - 8, ph = h - 34;
  s += axes(x0, y0, pw, ph, P, 4);
  const n = 5, gw = pw / n;
  for (let i = 0; i < n; i++) {
    const a = 0.35 + i * 0.08 + rnd() * 0.05, b = a * (1.2 + rnd() * 0.2);
    const bw = gw * 0.28, x = x0 + i * gw + gw * 0.18;
    s += '<rect x="' + f2(x) + '" y="' + f2(y0 + ph - b * ph) + '" width="' + f2(bw) + '" height="' + f2(b * ph) + '" fill="' + P.mute + '"/>';
    s += '<rect x="' + f2(x + bw + 2) + '" y="' + f2(y0 + ph - a * ph) + '" width="' + f2(bw) + '" height="' + f2(a * ph) + '" fill="' + P.acc + '"/>';
    lb.push(L(x0 + i * gw + gw / 2, y0 + ph + 8, ['2', '4', '6', '8', '10'][i], { anchor: 'middle' }));
  }
  lb.push(L(x0 + pw / 2, h - 5, 'commanded v_x (m/s)', { anchor: 'middle' }));
  lb.push(L(4, y0 + 1, 'COT'));
  s += '<rect x="' + (w - 70) + '" y="' + (y0 + 2) + '" width="7" height="5" fill="' + P.mute + '"/><rect x="' + (w - 70) + '" y="' + (y0 + 12) + '" width="7" height="5" fill="' + P.acc + '"/>';
  lb.push(L(w - 60, y0 + 4.5, 'baseline')); lb.push(L(w - 60, y0 + 14.5, 'ours'));
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.push = function (w, h, P) {
  let s = '', lb = [];
  const x0 = 24, y0 = 8, pw = w - x0 - 8, ph = h - 30;
  const tp = 0.35;
  s += '<rect x="' + f2(x0 + tp * pw) + '" y="' + y0 + '" width="' + f2(pw * 0.03) + '" height="' + ph + '" fill="' + P.acc + '" opacity="0.18"/>';
  s += axes(x0, y0, pw, ph, P, 4);
  s += '<line x1="' + x0 + '" y1="' + (y0 + 6) + '" x2="' + (x0 + pw) + '" y2="' + (y0 + 6) + '" stroke="' + P.acc + '" stroke-width="0.8" stroke-dasharray="4 2"/>';
  lb.push(L(x0 + pw - 2, y0 + 12, '70° safety trip', { anchor: 'end', color: P.acc, size: 5.5 }));
  const mid = y0 + ph * 0.72;
  const roll = smooth(90, function (t) { let v = t < tp ? (rnd() - 0.5) * 0.02 : 0.32 * Math.exp(-(t - tp) * 9) * Math.cos((t - tp) * 40); return [x0 + t * pw, mid - v * ph]; });
  const pitch = smooth(90, function (t) { let v = t < tp ? (rnd() - 0.5) * 0.015 : 0.12 * Math.exp(-(t - tp) * 12) * Math.sin((t - tp) * 34); return [x0 + t * pw, mid - v * ph]; });
  s += poly(roll, P.acc, 1.2) + poly(pitch, P.acc2, 1);
  lb.push(L(x0 + tp * pw + 4, y0 + ph - 4, '250 N · 0.1 s', { size: 5.5 }));
  lb.push(L(x0 + pw / 2, h - 5, 'time (s)', { anchor: 'middle' }));
  lb.push(L(x0 + 6, y0 + 16, 'roll', { color: P.acc })); lb.push(L(x0 + 30, y0 + 16, 'pitch', { color: P.acc2 }));
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.payload = function (w, h, P) {
  let s = '', lb = [];
  // top view
  const tw = w * 0.5, bx = 14, by = 16, bw = tw - 28, bhh = h - 40;
  s += '<rect x="' + bx + '" y="' + by + '" width="' + f2(bw) + '" height="' + f2(bhh) + '" rx="6" fill="' + P.paper + '" stroke="' + P.ink + '" stroke-width="0.9"/>';
  [[bx - 6, by + 2], [bx + bw - 6, by + 2], [bx - 6, by + bhh - 14], [bx + bw - 6, by + bhh - 14]].forEach(function (p) { s += '<rect x="' + f2(p[0]) + '" y="' + f2(p[1]) + '" width="12" height="12" rx="2" fill="' + P.ink + '"/>'; });
  const cx = bx + bw / 2, cy = by + bhh / 2, d = Math.min(bw, bhh) * 0.28;
  s += '<rect x="' + f2(cx - d) + '" y="' + f2(cy - d) + '" width="' + f2(2 * d) + '" height="' + f2(2 * d) + '" fill="' + P.acc + '" fill-opacity="0.12" stroke="' + P.acc + '" stroke-width="0.8" stroke-dasharray="3 2"/>';
  s += '<circle cx="' + f2(cx) + '" cy="' + f2(cy) + '" r="4" fill="' + P.acc + '"/>';
  s += '<circle cx="' + f2(cx + d * 0.6) + '" cy="' + f2(cy - d * 0.4) + '" r="2.5" fill="none" stroke="' + P.acc + '" stroke-width="0.8"/>';
  lb.push(L(cx, by + bhh + 10, 'top view · CoM ±7 cm (x, y)', { anchor: 'middle' }));
  // side view
  const sx = tw + 8, sw2 = w - sx - 10, gy = h - 18;
  const rw = Math.min(sw2 * 0.8, (gy - 34) * 232 / 142);
  s += '<line x1="' + sx + '" y1="' + gy + '" x2="' + (w - 6) + '" y2="' + gy + '" stroke="' + P.grid + '" stroke-width="0.8"/>';
  s += robotAt(P, 'solid', sx + 4, gy, rw);
  const top = gy - 142 * rw / 232;
  const px = sx + 4 + rw * 0.3, pw = rw * 0.36;
  s += '<rect x="' + f2(px) + '" y="' + f2(top + 20 * rw / 232 - 14) + '" width="' + f2(pw) + '" height="14" fill="' + P.acc2 + '"/>';
  lb.push(L(px + pw / 2, top + 20 * rw / 232 - 7, '10 kg', { anchor: 'middle', size: 5.5, color: '#FFFFFF', bold: true }));
  s += arrow(px + pw + 10, top + 6, px + pw + 10, top - 18, P.acc, 0.9);
  lb.push(L(px + pw + 14, top - 10, '+14 cm (z)', { size: 5.5 }));
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.curves = function (w, h, P) {
  let s = '', lb = [];
  const x0 = 24, y0 = 8, pw = w - x0 - 8, ph = h - 30;
  s += axes(x0, y0, pw, ph, P, 4);
  const cfg = [[P.acc, 0.88, 6], [P.acc2, 0.7, 4], [P.mute, 0.55, 3]];
  cfg.forEach(function (c, k) {
    const up = smooth(60, function (t) { return [x0 + t * pw, y0 + ph - (c[1] * (1 - Math.exp(-t * c[2])) + 0.03) * ph + (rnd() - 0.5) * 3]; });
    if (k === 0) { const lo = up.map(function (p) { return [p[0], p[1] + 5]; }).reverse(); s += poly(up.map(function (p) { return [p[0], p[1] - 5]; }).concat(lo), 'none', 0, { fill: c[0], fop: 0.12, close: true }); }
    s += poly(up, c[0], k === 0 ? 1.3 : 1);
    lb.push(L(x0 + pw - 2, y0 + ph - (c[1] * (1 - Math.exp(-c[2])) + 0.03) * ph - 6, ['A', 'B', 'C'][k], { anchor: 'end', bold: true, color: c[0] === P.mute ? P.ink : c[0] }));
  });
  lb.push(L(x0 + pw / 2, h - 5, 'training iterations', { anchor: 'middle' }));
  lb.push(L(4, y0 + 1, 'return'));
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.torque = function (w, h, P) {
  let s = '', lb = [];
  const x0 = 26, y0 = 8, pw = w - x0 - 10, ph = h - 30, my = y0 + ph / 2;
  s += '<line x1="' + x0 + '" y1="' + y0 + '" x2="' + x0 + '" y2="' + (y0 + ph) + '" stroke="' + P.ink + '" stroke-width="0.8"/>';
  s += '<line x1="' + x0 + '" y1="' + my + '" x2="' + (x0 + pw) + '" y2="' + my + '" stroke="' + P.ink + '" stroke-width="0.8"/>';
  for (let i = 1; i <= 3; i++) { s += '<line x1="' + x0 + '" y1="' + f2(my - ph / 2 * i / 3) + '" x2="' + (x0 + pw) + '" y2="' + f2(my - ph / 2 * i / 3) + '" stroke="' + P.grid + '" stroke-width="0.5"/><line x1="' + x0 + '" y1="' + f2(my + ph / 2 * i / 3) + '" x2="' + (x0 + pw) + '" y2="' + f2(my + ph / 2 * i / 3) + '" stroke="' + P.grid + '" stroke-width="0.5"/>'; }
  const T = function (t) { return t < 0.45 ? 0.9 : 0.9 * (1 - (t - 0.45) / 0.55) + 0.02; };
  s += poly(smooth(40, function (t) { return [x0 + t * pw, my - T(t) * ph / 2]; }), P.acc, 1.4);
  s += poly(smooth(40, function (t) { return [x0 + t * pw, my + T(t) * ph / 2]; }), P.acc, 1.1, { dash: '3 2' });
  for (let i = 0; i < 26; i++) { const t = rnd(), lim = T(t), v = (rnd() * 1.6 - 0.6) * lim; s += '<circle cx="' + f2(x0 + t * pw) + '" cy="' + f2(my - Math.min(v, lim) * ph / 2) + '" r="1.6" fill="' + P.acc2 + '" fill-opacity="0.75"/>'; }
  lb.push(L(x0 + pw * 0.25, y0 + ph * 0.02 + 2, 'motoring limit', { size: 5.5, color: P.acc }));
  lb.push(L(x0 + pw * 0.25, y0 + ph - 4, 'braking (flipped)', { size: 5.5, color: P.acc }));
  lb.push(L(x0 + pw - 2, my + 7, 'speed (rad/s)', { anchor: 'end' }));
  lb.push(L(4, y0 + 1, 'torque (N·m)'));
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.simreal = function (w, h, P) {
  let s = '', lb = [];
  const pw = (w - 30) / 2, ph = h - 28;
  ['Simulation', 'Hardware'].forEach(function (nm, k) {
    const x0 = 10 + k * (pw + 10), y0 = 14;
    s += '<rect x="' + f2(x0) + '" y="' + y0 + '" width="' + f2(pw) + '" height="' + ph + '" fill="' + P.paper + '" stroke="' + P.grid + '" stroke-width="0.6"/>';
    const gy = y0 + ph - 8;
    s += '<line x1="' + (x0 + 4) + '" y1="' + gy + '" x2="' + f2(x0 + pw - 4) + '" y2="' + gy + '" stroke="' + P.ink + '" stroke-width="0.6"/>';
    const rw = Math.min(pw * 0.5, (ph - 16) * 232 / 142 * 0.7);
    s += robotAt(P, k ? 'solid' : 'line', x0 + pw / 2 - rw / 2, gy, rw, k ? {} : { ink: P.acc });
    const tr = smooth(40, function (t) { return [x0 + 6 + t * (pw - 12), y0 + 10 + Math.sin(t * 12 + k) * 4 + (k ? (rnd() - 0.5) * 3 : 0)]; });
    s += poly(tr, k ? P.acc2 : P.acc, 0.9);
    lb.push(L(x0 + 2, y0 - 6, nm, { bold: true }));
  });
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.timeline = function (w, h, P) {
  let s = '', lb = [];
  const y = h * 0.5, x0 = 14, x1 = w - 14, n = 8;
  s += '<line x1="' + x0 + '" y1="' + y + '" x2="' + x1 + '" y2="' + y + '" stroke="' + P.ink + '" stroke-width="1"/>';
  for (let i = 0; i < n; i++) {
    const x = x0 + (x1 - x0) * i / (n - 1), up = i % 2 === 0;
    const hot = i === n - 1;
    s += '<line x1="' + f2(x) + '" y1="' + y + '" x2="' + f2(x) + '" y2="' + f2(up ? y - 18 : y + 18) + '" stroke="' + P.grid + '" stroke-width="0.8"/>';
    s += '<circle cx="' + f2(x) + '" cy="' + y + '" r="' + (hot ? 5 : 3.5) + '" fill="' + (hot ? P.acc : P.paper) + '" stroke="' + (hot ? P.acc : P.ink) + '" stroke-width="1"/>';
    const by = up ? y - 34 : y + 22;
    lb.push(L(x, by + 2, 'M' + (i + 1), { anchor: 'middle', bold: true }));
    s += '<rect x="' + f2(x - 20) + '" y="' + f2(by + 7) + '" width="40" height="2.6" rx="1.3" fill="' + P.mute + '"/>';
    s += '<rect x="' + f2(x - 14) + '" y="' + f2(by + 12) + '" width="28" height="2.6" rx="1.3" fill="' + P.mute + '"/>';
  }
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.failures = function (w, h, P) {
  let s = '', lb = [];
  const n = 4, gap = 8, pw = (w - 16 - gap * (n - 1)) / n, ph = h - 22;
  const tags = ['(a) ramp 25°', '(b) self-contact', '(c) payload + high v_x', '(d) base too low'];
  for (let i = 0; i < n; i++) {
    const x = 8 + i * (pw + gap), y = 4;
    s += '<rect x="' + f2(x) + '" y="' + y + '" width="' + f2(pw) + '" height="' + ph + '" fill="' + P.paper + '" stroke="' + P.grid + '" stroke-width="0.6"/>';
    const gy = y + ph - 8, rw = Math.min(pw * 0.62, (ph - 14) * 232 / 142 * 0.9);
    const cx = x + pw / 2;
    if (i === 0) {
      s += poly([[x + 4, gy], [x + pw - 4, gy - (pw - 8) * 0.466 * 0.5]], P.ink, 0.8);
      s += '<g transform="rotate(-48 ' + f2(cx) + ' ' + f2(gy - 10) + ')">' + robotAt(P, 'solid', cx - rw / 2, gy - 6, rw * 0.9) + '</g>';
    } else {
      s += '<line x1="' + (x + 4) + '" y1="' + gy + '" x2="' + f2(x + pw - 4) + '" y2="' + gy + '" stroke="' + P.ink + '" stroke-width="0.8"/>';
      const dy = i === 3 ? 10 : 0;
      s += robotAt(P, 'solid', cx - rw / 2, gy + dy, rw);
      if (i === 2) s += '<rect x="' + f2(cx - rw * 0.15) + '" y="' + f2(gy - rw * 0.62 - 8) + '" width="' + f2(rw * 0.3) + '" height="8" fill="' + P.acc2 + '"/>';
    }
    const hx = i === 1 ? cx - rw * 0.32 : (i === 3 ? cx - rw * 0.3 : cx);
    const hy = i === 1 ? gy - rw * 0.2 : (i === 3 ? gy - 2 : gy - rw * 0.35);
    s += '<circle cx="' + f2(hx) + '" cy="' + f2(hy) + '" r="' + f2(rw * 0.16) + '" fill="none" stroke="' + P.acc + '" stroke-width="1.2" stroke-dasharray="3 2"/>';
    lb.push(L(x + 3, y + ph + 8, tags[i]));
  }
  return { svg: svgWrap(w, h, s), labels: lb };
};

FIG.heightmap = function (w, h, P) {
  let s = '';
  for (let k = 0; k < 9; k++) {
    const pts = smooth(60, function (t) { return [t * w, h * (0.15 + k * 0.09) + Math.sin(t * 7 + k * 0.7) * 6 + Math.sin(t * 17 + k) * 2]; });
    s += poly(pts, k % 3 === 0 ? P.acc : P.mute, k % 3 === 0 ? 0.9 : 0.6);
  }
  return { svg: svgWrap(w, h, s), labels: [] };
};

// Draw a figure into parent at x,y (w,h). Returns the frame.
function drawFigure(parent, kind, x, y, w, h, P, name) {
  const g = G(parent, name || ('Figure · ' + kind), x, y, w, h, false);
  if (P.figBox) R(g, 0, 0, w, h, P.figBox, { stroke: P.figStroke, sw: 0.5, r: P.figR || 0, name: 'figure background' });
  const pad = P.figPad == null ? 6 : P.figPad;
  const r = FIG[kind](w - 2 * pad, h - 2 * pad, P);
  const v = SV(g, r.svg, pad, pad, 'Vector art · ' + kind);
  r.labels.forEach(function (l) {
    TX(g, l.t, pad + l.x, pad + l.y, { size: l.size, color: l.color || P.ink, font: l.bold ? F.bold : F.reg, anchor: l.anchor, vmid: l.vmid, name: 'label' });
  });
  return g;
}


// =====================================================================
// Page engine — outline, headings, captions, tables, 2-column flow
// =====================================================================

// Report outline (from PS p.7 "Technical Report" + organiser guidance:
// research-paper style, findings, experiments, ablations, training
// setup, timeline of progress, citations).
const OUTLINE = [
  { run: 'Abstract & Introduction', wide: [{ pos: 'top', type: 'abstract' }], blocks: [
    ['h1', 1, 'Introduction'], ['p', 7], ['h2', '1.1', 'Problem and objectives'], ['p', 8], ['fig', 'robot', 112],
    ['h2', '1.2', 'Contributions'], ['p', 7], ['h2', '1.3', 'Report organisation'], ['p', 5]] },
  { run: 'Related Work', blocks: [
    ['h1', 2, 'Related Work'], ['p', 6], ['h2', '2.1', 'High-speed blind locomotion'], ['p', 10], ['h2', '2.2', 'Wheeled-legged control'], ['p', 9],
    ['tab', 'related'], ['h2', '2.3', 'Sim-to-real transfer'], ['p', 10], ['h2', '2.4', 'Positioning of this work'], ['p', 7]] },
  { run: 'Platform & Problem Setup', blocks: [
    ['h1', 3, 'Platform and Problem Setup'], ['p', 5], ['fig', 'kin', 128], ['h2', '3.1', 'DHAV-Hy platform'], ['p', 8],
    ['h2', '3.2', 'Observation and action spaces'], ['p', 6], ['tab', 'obs'], ['h2', '3.3', 'Evaluation criteria'], ['p', 9]] },
  { run: 'Training Setup', wide: [{ pos: 'top', type: 'fig', kind: 'terrain', h: 118 }], blocks: [
    ['h1', 4, 'Training Setup'], ['p', 4], ['h2', '4.1', 'Simulation environment'], ['p', 6], ['h2', '4.2', 'Terrain curriculum'], ['p', 7],
    ['h2', '4.3', 'Reward design'], ['p', 4], ['tab', 'reward'], ['h2', '4.4', 'Domain randomisation'], ['p', 8]] },
  { run: 'Policy Architecture', wide: [{ pos: 'top', type: 'fig', kind: 'pipeline', h: 138 }], blocks: [
    ['h1', 5, 'Policy Architecture and Method'], ['p', 5], ['h2', '5.1', 'Network architecture'], ['p', 8], ['h2', '5.2', 'State estimation from history'], ['p', 8],
    ['h2', '5.3', 'Training algorithm'], ['p', 5], ['tab', 'hyper'], ['h2', '5.4', 'Onboard deployment'], ['p', 6]] },
  { run: 'Experiments & Results', wide: [{ pos: 'bottom', type: 'fig', kind: 'track', h: 128 }], blocks: [
    ['h1', 6, 'Experiments and Results'], ['p', 4], ['h2', '6.1', 'Forward speed: 100 m dash'], ['p', 7], ['fig', 'cot', 108],
    ['h2', '6.2', 'Velocity tracking'], ['p', 8], ['h2', '6.3', 'Cost of transport'], ['p', 7]] },
  { run: 'Robustness & Stability', blocks: [
    ['h1', 7, 'Robustness and Stability'], ['p', 4], ['h2', '7.1', 'Push recovery'], ['p', 5], ['fig', 'push', 104], ['h2', '7.2', 'Payload and CoM shift'], ['p', 5],
    ['fig', 'payload', 104], ['h2', '7.3', 'Slopes and obstacles'], ['p', 6], ['h2', '7.4', 'Self-collision'], ['p', 5]] },
  { run: 'Ablations', wide: [{ pos: 'top', type: 'tab', kind: 'ablation' }], blocks: [
    ['h1', 8, 'Ablation Studies'], ['p', 5], ['fig', 'curves', 108], ['h2', '8.1', 'Architecture'], ['p', 6], ['h2', '8.2', 'Reward terms'], ['p', 6],
    ['h2', '8.3', 'Curriculum and randomisation'], ['p', 6]] },
  { run: 'Sim-to-Real Transfer', blocks: [
    ['h1', 9, 'Sim-to-Real Transfer'], ['p', 5], ['h2', '9.1', 'Actuator and torque modelling'], ['p', 6], ['fig', 'torque', 108], ['h2', '9.2', 'Latency and control rate'], ['p', 6],
    ['h2', '9.3', 'Simulation versus hardware'], ['p', 4], ['fig', 'simreal', 100], ['h2', '9.4', 'Deployment checklist'], ['p', 5]] },
  { run: 'Timeline & Conclusion', wide: [{ pos: 'top', type: 'fig', kind: 'timeline', h: 92 }, { pos: 'bottom', type: 'fig', kind: 'failures', h: 104 }], blocks: [
    ['h1', 10, 'Timeline of Progress'], ['p', 7], ['h1', 11, 'Failure Cases and Limitations'], ['p', 6], ['h1', 12, 'Conclusion'], ['p', 6],
    ['h2', '12.1', 'Future work'], ['p', 4]] }
];

const TABLES = {
  related: { cols: ['Method', 'Platform', 'Blind', 'Wheels', 'S2R'], fr: [0.3, 0.22, 0.16, 0.16, 0.16], rows: 6 },
  obs: { cols: ['Signal', 'Dim.', 'Source', 'Noise'], fr: [0.36, 0.16, 0.26, 0.22], rows: 6 },
  reward: { cols: ['Term', 'Expression', 'Weight'], fr: [0.34, 0.44, 0.22], rows: 8 },
  hyper: { cols: ['Hyper-parameter', 'Value'], fr: [0.62, 0.38], rows: 7 },
  ablation: { cols: ['Variant', 'v_x max', 'Track err.', 'COT', 'Falls', 'Self-coll.', 'Push 250 N'], fr: [0.28, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12], rows: 7 }
};

function pfmt(T, n) { return T.pfmt ? T.pfmt(n) : String(n); }

// ---------- headings ----------
function h1Node(par, T, num, title, w) {
  const c = T.h1, col = T.c;
  const g = G(par, 'H1 · ' + (num != null ? num + ' ' : '') + title, 0, 0, w, 10, false);
  let y = 0;
  if (c.rule === 'above') { HL(g, 0, 0, w, c.ruleW || 0.5, c.ruleCol || col.rule); y = c.ruleGap || 5; }
  const numStr = num == null ? '' : c.numFmt(num);
  const tOpt = { size: c.size, font: c.italic ? F.boldItal : (c.light ? F.light : F.bold), color: col.head, upper: c.upper, ls: c.ls, lh: c.size * 1.18 };
  let bottom = y;
  if (num == null) {
    const t = TX(g, title, 0, y, Object.assign({ w: w, align: c.style === 'center' ? 'CENTER' : 'LEFT' }, tOpt));
    bottom = y + t.height;
  } else if (c.style === 'center') {
    const t = TX(g, numStr + ' ' + title, 0, y, Object.assign({ w: w, align: 'CENTER' }, tOpt));
    bottom = y + t.height;
  } else if (c.style === 'stack') {
    const n = TX(g, numStr, 0, y, { size: c.numSize || c.size * 1.7, font: F.bold, color: col.num, lh: (c.numSize || c.size * 1.7) * 1.05 });
    y += n.height + 2;
    const t = TX(g, title, 0, y, Object.assign({ w: w }, tOpt));
    bottom = y + t.height;
  } else if (c.style === 'box' || c.style === 'pill') {
    const bs = Math.round(c.size + 8), bw = c.style === 'pill' ? Math.max(bs * 1.6, numStr.length * c.size * 0.62 + 10) : Math.max(bs, numStr.length * c.size * 0.62 + 8);
    const b = R(g, 0, y, bw, bs, null, { r: c.style === 'pill' ? bs / 2 : (c.boxR || 0), name: 'number box' });
    b.fills = [T.numPaint ? T.numPaint() : paint(col.num)];
    TX(g, numStr, bw / 2, y + bs / 2, { size: c.size * 0.78, font: F.bold, color: c.numTxt || '#FFFFFF', anchor: 'middle', vmid: true });
    const t = TX(g, title, bw + 7, y + (bs - c.size * 1.18) / 2, Object.assign({ w: w - bw - 7 }, tOpt));
    bottom = Math.max(y + bs, t.y + t.height);
  } else { // inline
    const n = TX(g, numStr, 0, y, Object.assign({}, tOpt, { color: col.num }));
    const off = Math.max(n.width + (c.numGap || 6), c.numCol || 0);
    const t = TX(g, title, off, y, Object.assign({ w: w - off }, tOpt));
    bottom = y + t.height;
  }
  if (c.rule === 'below') { HL(g, 0, bottom + (c.ruleGap || 4), w, c.ruleW || 0.5, c.ruleCol || col.rule); bottom += (c.ruleGap || 4) + (c.ruleW || 0.5); }
  g.resize(w, Math.max(bottom, 1));
  return g;
}
function h2Node(par, T, num, title, w) {
  const c = T.h2, col = T.c;
  const g = G(par, 'H2 · ' + num + ' ' + title, 0, 0, w, 10, false);
  const tOpt = { size: c.size, font: c.italic ? F.ital : (c.font === 'reg' ? F.reg : F.bold), color: c.color || col.head, upper: c.upper, ls: c.ls, lh: c.size * 1.2 };
  if (c.center) {
    const t = TX(g, (c.numFmt ? c.numFmt(num) : num) + ' ' + title, 0, 0, Object.assign({ w: w, align: 'CENTER' }, tOpt));
    g.resize(w, t.height); return g;
  }
  const n = TX(g, c.numFmt ? c.numFmt(num) : num, 0, 0, Object.assign({}, tOpt, { color: c.numColor || col.num, font: F.bold }));
  const off = Math.max(n.width + 5, c.numCol || 0);
  const t = TX(g, title, off, 0, Object.assign({ w: w - off }, tOpt));
  g.resize(w, Math.max(t.height, n.height));
  return g;
}

// ---------- captions ----------
const CAP_H = 20;
function captionNode(par, T, label, w) {
  const g = G(par, 'Caption · ' + label, 0, 0, w, CAP_H, false);
  const c = T.cap || {};
  const l = TX(g, label, 0, 0, { size: 7.5, font: c.italic ? F.boldItal : F.bold, color: T.c.cap, upper: c.upper, ls: c.ls, lh: 10 });
  R(g, l.width + 6, 3.5, Math.max(10, w * 0.86 - l.width - 6), 3, T.c.bar, { r: 1.5, name: 'caption placeholder' });
  R(g, 0, 13.5, w * 0.55, 3, T.c.bar, { r: 1.5, name: 'caption placeholder' });
  return g;
}

// ---------- tables ----------
function tableHeight(kind) { return CAP_H + 6 + 15 + TABLES[kind].rows * 12.5 + 4; }
function tableNode(par, T, kind, w, num) {
  const D = TABLES[kind], col = T.c, tb = T.tab || {};
  const g = G(par, 'Table ' + num + ' · ' + kind, 0, 0, w, tableHeight(kind), false);
  captionNode(g, T, (T.tabPrefix || 'Table') + ' ' + num, w);
  let y = CAP_H + 6;
  if (tb.frame) R(g, 0, y, w, 15 + D.rows * 12.5 + 2, null, { stroke: col.rule, sw: 0.5, r: tb.r || 0, name: 'table frame' });
  if (tb.headFill) R(g, 0, y, w, 15, tb.headFill, { op: tb.headOp, r: tb.r || 0, name: 'header fill' });
  HL(g, 0, y, w, tb.topW || 0.8, col.ink);
  let x = 0;
  D.cols.forEach(function (c, i) {
    TX(g, c, x + 4, y + 7.5, { size: 6.5, font: F.bold, color: tb.headTxt || col.ink, upper: tb.upper, ls: tb.upper ? 4 : 0, vmid: true });
    x += D.fr[i] * w;
  });
  y += 15;
  HL(g, 0, y, w, 0.4, col.ink, 0.8);
  for (let r = 0; r < D.rows; r++) {
    if (tb.zebra && r % 2 === 1) R(g, 0, y, w, 12.5, tb.zebra, { name: 'zebra' });
    if (kind === 'ablation' && r === 0) R(g, 0, y, w, 12.5, col.acc, { op: 0.08, name: 'highlight row (ours)' });
    x = 0;
    D.cols.forEach(function (c, i) {
      const cw = D.fr[i] * w - 8;
      R(g, x + 4, y + 4.75, cw * (i === 0 ? 0.55 + rnd() * 0.35 : 0.35 + rnd() * 0.4), 3, (kind === 'ablation' && r === 0) ? col.acc : col.bar, { r: 1.5, op: (kind === 'ablation' && r === 0) ? 0.45 : 1 });
      x += D.fr[i] * w;
    });
    y += 12.5;
  }
  HL(g, 0, y + 1, w, tb.topW || 0.8, col.ink);
  return g;
}

// ---------- figure block ----------
function figHeight(h) { return h + 6 + CAP_H; }
function figureBlock(par, T, kind, w, h, num) {
  const g = G(par, 'Figure ' + num + ' · ' + kind, 0, 0, w, figHeight(h), false);
  drawFigure(g, kind, 0, 0, w, h, T.P);
  const c = captionNode(g, T, (T.figPrefix || 'Fig.') + ' ' + num, w);
  c.y = h + 6;
  return g;
}

// ---------- abstract (wide) ----------
function abstractBlock(par, T, w) {
  const g = G(par, 'Abstract', 0, 0, w, 10, false);
  const a = T.abs || {};
  let y = 0;
  if (a.box) R(g, 0, 0, w, 96, a.box, { op: a.boxOp, stroke: a.stroke, sw: 0.5, r: a.r || 0, name: 'abstract panel' });
  const pad = a.box ? 10 : 0;
  const t = TX(g, 'Abstract', pad, pad, { size: 8, font: F.bold, color: T.c.head, upper: a.upper, ls: a.upper ? 8 : 0 });
  y = pad + t.height + 4;
  bars(g, pad, y, w - 2 * pad, 5, T.lead, T.c.bar);
  y += 5 * T.lead + 4;
  const k = TX(g, 'Keywords', pad, y, { size: 7, font: F.bold, color: T.c.head });
  for (let i = 0; i < 5; i++) R(g, pad + k.width + 8 + i * 52, y + 3, 44, 3, T.c.bar, { r: 1.5 });
  y += 12 + pad;
  if (a.box) g.children[0].resize(w, y);
  if (!a.box) HL(g, 0, y + 2, w, 0.5, T.c.rule);
  g.resize(w, y + 4);
  return g;
}

// ---------- body page flow ----------
function bodyPage(pf, T, spec, pno, ctx) {
  const x0 = T.m.l, cw = A4W - T.m.l - T.m.r, colW = (cw - T.gut) / 2, lead = T.lead;
  let top = T.m.t, bottom = A4H - T.m.b;
  const body = G(pf, 'Body', 0, 0, A4W, A4H, false);
  const wideTop = (spec.wide || []).filter(function (b) { return b.pos === 'top'; });
  const wideBot = (spec.wide || []).filter(function (b) { return b.pos === 'bottom'; });
  function wideH(b) { return b.type === 'fig' ? figHeight(b.h) : (b.type === 'tab' ? tableHeight(b.kind) : 0); }
  function placeWide(b, y) {
    let n;
    if (b.type === 'abstract') n = abstractBlock(body, T, cw);
    else if (b.type === 'fig') { ctx.fig++; ctx.figs.push({ n: ctx.fig, p: pno, kind: b.kind }); n = figureBlock(body, T, b.kind, cw, b.h, ctx.fig); }
    else { ctx.tab++; ctx.tabs.push({ n: ctx.tab, p: pno, kind: b.kind }); n = tableNode(body, T, b.kind, cw, ctx.tab); }
    n.name = 'Full-width · ' + n.name; n.x = x0; n.y = y;
    return n;
  }
  wideTop.forEach(function (b) { const n = placeWide(b, top); top += n.height + 14; });
  if (wideTop.length && T.wideRule !== false) HL(body, x0, top - 8, cw, 0.4, T.c.rule, 0.6);
  let botY = bottom;
  wideBot.forEach(function (b) { botY -= wideH(b) + 14; });
  const colBottom = botY;
  if (T.colRule) VL(body, x0 + colW + T.gut / 2, top, colBottom - top, 0.4, T.c.rule, 0.6);

  const cols = [{ x: x0, y: top }, { x: x0 + colW + T.gut, y: top }];
  let ci = 0;
  const lost = [];
  function avail() { return colBottom - cols[ci].y; }
  function fillCol() { const n = Math.floor(avail() / lead); if (n > 0) { bars(body, cols[ci].x, cols[ci].y, colW, n, lead, T.c.bar, { short: false }); cols[ci].y += n * lead; } }
  function next() { fillCol(); if (ci === 0) { ci = 1; return true; } return false; }
  function atTop() { return cols[ci].y <= top + 0.5; }

  for (let i = 0; i < spec.blocks.length; i++) {
    const b = spec.blocks[i];
    if (b[0] === 'p') {
      let n = b[1];
      while (n > 0) {
        const k = Math.floor(avail() / lead);
        if (k < 2 && n > 1) { if (!next()) { lost.push(n + ' lines'); n = 0; break; } continue; }
        const take = Math.min(n, k);
        if (take <= 0) { if (!next()) { lost.push(n + ' lines'); break; } continue; }
        bars(body, cols[ci].x, cols[ci].y, colW, take, lead, T.c.bar, { short: take === n });
        cols[ci].y += take * lead; n -= take;
      }
      if (n === 0) cols[ci].y += lead * 0.5;
    } else if (b[0] === 'h1' || b[0] === 'h2') {
      const node = b[0] === 'h1' ? h1Node(body, T, b[1], b[2], colW) : h2Node(body, T, b[1], b[2], colW);
      const sb = atTop() ? 0 : (b[0] === 'h1' ? T.h1.spaceB || 10 : T.h2.spaceB || 6);
      const sa = b[0] === 'h1' ? (T.h1.spaceA || 6) : (T.h2.spaceA || 4);
      if (avail() < sb + node.height + sa + 3 * lead) {
        if (!next()) { lost.push(b[0] + ' ' + b[2]); node.remove(); continue; }
      }
      const s2 = atTop() ? 0 : sb;
      node.x = cols[ci].x; node.y = cols[ci].y + s2;
      cols[ci].y += s2 + node.height + sa;
      if (b[0] === 'h1') ctx.secs.push({ lvl: 1, num: b[1], t: b[2], p: pno }); else ctx.secs.push({ lvl: 2, num: b[1], t: b[2], p: pno });
    } else if (b[0] === 'fig' || b[0] === 'tab') {
      const h = b[0] === 'fig' ? figHeight(b[2]) : tableHeight(b[1]);
      const sb = atTop() ? 0 : 6;
      if (avail() < sb + h + 6) {
        if (!next()) { lost.push((b[0] === 'fig' ? 'figure ' : 'table ') + b[1]); continue; }
      }
      const s2 = atTop() ? 0 : sb;
      let node;
      if (b[0] === 'fig') { ctx.fig++; ctx.figs.push({ n: ctx.fig, p: pno, kind: b[1] }); node = figureBlock(body, T, b[1], colW, b[2], ctx.fig); }
      else { ctx.tab++; ctx.tabs.push({ n: ctx.tab, p: pno, kind: b[1] }); node = tableNode(body, T, b[1], colW, ctx.tab); }
      node.x = cols[ci].x; node.y = cols[ci].y + s2;
      cols[ci].y += s2 + h + 10;
    }
  }
  fillCol();
  if (ci === 0) { ci = 1; fillCol(); }
  let by = colBottom + 14;
  if (wideBot.length && T.wideRule !== false) HL(body, x0, colBottom + 6, cw, 0.4, T.c.rule, 0.6);
  wideBot.forEach(function (b) { const n = placeWide(b, by); by += n.height + 14; });
  if (lost.length) ctx.overflow.push('p' + pno + ': ' + lost.join(', '));
}

// ---------- contents page ----------
function dots(par, x, y, w, c) {
  if (w < 6) return;
  SV(par, svgWrap(Math.round(w), 2, '<line x1="0" y1="1" x2="' + Math.round(w) + '" y2="1" stroke="' + c + '" stroke-width="0.8" stroke-dasharray="0.8 2.4" stroke-linecap="round"/>'), x, y, 'leader');
}
function contentsPage(pf, T, ctx) {
  const x0 = T.m.l, cw = A4W - T.m.l - T.m.r, colW = (cw - T.gut) / 2, col = T.c;
  const body = G(pf, 'Body', 0, 0, A4W, A4H, false);
  let y = T.m.t;
  const h = h1Node(body, T, null, 'Contents', colW); h.x = x0; h.y = y; y += h.height + 10;
  ctx.secs.forEach(function (s) {
    const lvl1 = s.lvl === 1;
    if (lvl1 && y > T.m.t + 40) y += 4;
    const ind = lvl1 ? 0 : 14;
    const n = TX(body, String(s.num), x0 + ind, y, { size: lvl1 ? 8.5 : 7.5, font: lvl1 ? F.bold : F.reg, color: lvl1 ? col.num : col.ink });
    const t = TX(body, s.t, x0 + ind + (lvl1 ? 16 : 20), y, { size: lvl1 ? 8.5 : 7.5, font: lvl1 ? F.bold : F.reg, color: col.ink });
    const pn = TX(body, pfmt(T, s.p), x0 + colW, y, { size: lvl1 ? 8.5 : 7.5, font: lvl1 ? F.bold : F.reg, color: col.ink, anchor: 'end' });
    dots(body, t.x + t.width + 4, y + t.height * 0.62, pn.x - t.x - t.width - 8, col.rule);
    y += lvl1 ? 13 : 11.5;
  });
  ctx.contentsBottom = y;
  if (y > A4H - T.m.b) ctx.overflow.push('p2 contents: list runs ' + Math.round(y - (A4H - T.m.b)) + ' pt past the margin');
  // right column — lists
  const x1 = x0 + colW + T.gut;
  let y2 = T.m.t;
  function list(title, items, prefix) {
    const hh = h1Node(body, T, null, title, colW); hh.x = x1; hh.y = y2; y2 += hh.height + 8;
    items.forEach(function (f) {
      const l = TX(body, prefix + ' ' + f.n, x1, y2, { size: 7.5, font: F.bold, color: col.cap });
      R(body, x1 + 42, y2 + 3.5, colW * (0.35 + rnd() * 0.25), 3, col.bar, { r: 1.5, name: 'caption placeholder' });
      const pn = TX(body, pfmt(T, f.p), x1 + colW, y2, { size: 7.5, color: col.ink, anchor: 'end' });
      y2 += 12;
    });
    y2 += 12;
  }
  if (T.colRule) VL(body, x0 + colW + T.gut / 2, T.m.t, A4H - T.m.t - T.m.b, 0.4, col.rule, 0.6);
  list('List of Figures', ctx.figs, T.figPrefix || 'Fig.');
  list('List of Tables', ctx.tabs, T.tabPrefix || 'Table');
  if (y2 > A4H - T.m.b) ctx.overflow.push('p2 lists: run ' + Math.round(y2 - (A4H - T.m.b)) + ' pt past the margin');
}

// ---------- references & declarations ----------
function referencesPage(pf, T, pno, ctx) {
  const x0 = T.m.l, cw = A4W - T.m.l - T.m.r, colW = (cw - T.gut) / 2, col = T.c, lead = T.lead;
  const body = G(pf, 'Body', 0, 0, A4W, A4H, false);
  let y = T.m.t;
  const h = h1Node(body, T, null, 'References', colW); h.x = x0; h.y = y; y += h.height + 8;
  for (let i = 1; i <= 18; i++) {
    TX(body, '[' + i + ']', x0, y, { size: 7, font: F.bold, color: col.cap, lh: lead });
    bars(body, x0 + 20, y, colW - 20, 2 + (i % 3 === 0 ? 1 : 0), lead * 0.86, col.bar, { name: 'Reference ' + i, bh: 2.6 });
    y += (2 + (i % 3 === 0 ? 1 : 0)) * lead * 0.86 + 5;
  }
  if (y > A4H - T.m.b) ctx.overflow.push('p' + pno + ' references: ' + Math.round(y - (A4H - T.m.b)) + ' pt past the margin');
  if (T.colRule) VL(body, x0 + colW + T.gut / 2, T.m.t, A4H - T.m.t - T.m.b, 0.4, col.rule, 0.6);
  const x1 = x0 + colW + T.gut;
  let y2 = T.m.t;
  const d = h1Node(body, T, null, 'Declarations', colW); d.x = x1; d.y = y2; y2 += d.height + 8;
  function sub(t, n) {
    const tt = TX(body, t, x1, y2, { size: T.h2.size, font: F.bold, color: T.h2.color || col.head, upper: T.h2.upper, ls: T.h2.ls });
    y2 += tt.height + 4;
    bars(body, x1, y2, colW, n, lead, col.bar); y2 += n * lead + 8;
  }
  sub('Reproducibility', 3);
  const items = ['final.pt — latest policy (TorchScript)', 'deploy.yaml — gains, default joint pose', 'Runner files — policy architecture', 'logs/ — TensorBoard file or PDF of curves', ZIPNAME + ' — submission archive'];
  items.forEach(function (it) {
    R(body, x1, y2 + 1, 7, 7, null, { stroke: col.ink, sw: 0.7, name: 'checkbox' });
    TX(body, it, x1 + 12, y2, { size: 7, color: col.ink, w: colW - 12, lh: 9 });
    y2 += 12;
  });
  y2 += 8;
  sub('Anonymity', 2);
  const an = TX(body, 'This report identifies the team only by its code (' + TEAM + '). No names, institute or personal information appear in the text, figures, file names or document metadata.', x1, y2, { size: 7, color: col.ink, w: colW, lh: 9.5, font: F.ital });
  y2 += an.height + 10;
  sub('Use of AI tools', 2);
  sub('Data and code availability', 2);
  sub('Acknowledgements', 2);
  if (y2 > A4H - T.m.b) ctx.overflow.push('p' + pno + ' declarations: ' + Math.round(y2 - (A4H - T.m.b)) + ' pt past the margin');
}


// =====================================================================
// Design directions
// header(c,T) → returns section TEXT node (component property "Section")
// footer(c,T) → returns page TEXT node   (component property "Page")
// =====================================================================

const RED = '#B30A0A', PUR = '#5A2CB3', PURD = '#50168F', GOLD = '#FFC355';
const TITLE = 'Report title goes here, set in two lines at most';
const SUB = 'High-speed blind locomotion policy for the DHAV-Hy wheeled-legged quadruped';
function pad2(n) { return (n < 10 ? '0' : '') + n; }
function roman(n) { return ['', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII', 'XIII'][n] || String(n); }
function secW(T) { return 250; }
function rightText(c, str, xr, y, w, o) { return TX(c, str, xr - w, y, Object.assign({ w: w, align: 'RIGHT' }, o)); }
function basePal(o) { return Object.assign({ ink: '#111111', mute: '#CFCFCF', grid: '#E6E6E6', paper: '#FFFFFF', acc: RED, acc2: '#555555', acc3: '#999999' }, o); }

const THEMES = [];

// ---------------------------------------------------------------- D01
THEMES.push({
  id: 'D01', name: 'Classic Conference', short: 'Two-column proceedings paper: centred small-caps headings, roman numerals, hairlines, black only.',
  c: { ink: '#111111', bar: '#D7D7D7', rule: '#111111', acc: RED, head: '#111111', num: '#111111', cap: '#111111' },
  P: basePal({}), m: { t: 64, b: 58, l: 50, r: 50 }, gut: 16, lead: 12.4, hh: 50, fh: 46,
  h1: { style: 'center', size: 9.5, upper: true, ls: 6, numFmt: function (n) { return roman(n) + '.'; }, spaceB: 10, spaceA: 6 },
  h2: { size: 9, italic: true, font: 'reg', numFmt: function (s) { const k = parseInt(String(s).split('.')[1], 10); return isNaN(k) ? s : 'ABCDEFG'[k - 1] + '.'; }, color: '#111111', numColor: '#111111' },
  header: function (c, T) {
    TX(c, 'Team 5709 — Technical Report', 50, 28, { size: 6.5, upper: true, ls: 8, color: '#111111' });
    const s = rightText(c, 'Section', A4W - 50, 27, secW(T), { size: 7, font: F.ital, color: '#111111' });
    HL(c, 50, 42, A4W - 100, 0.5, '#111111');
    return s;
  },
  footer: function (c, T) { return TX(c, '1', A4W / 2 - 30, 16, { size: 8, w: 60, align: 'CENTER', color: '#111111' }); },
  cover: function (pf, T) {
    TX(pf, 'Technical Report  ·  Mid Prep', 0, 96, { size: 8, upper: true, ls: 18, w: A4W, align: 'CENTER', color: '#111111' });
    HL(pf, 120, 118, A4W - 240, 0.5, '#111111'); HL(pf, 120, 121, A4W - 240, 0.5, '#111111');
    const t = TX(pf, TITLE, 80, 146, { size: 26, font: F.bold, w: A4W - 160, align: 'CENTER', lh: 31, color: '#111111' });
    const s = TX(pf, SUB, 110, t.y + t.height + 14, { size: 11, font: F.ital, w: A4W - 220, align: 'CENTER', lh: 15, color: '#333333' });
    TX(pf, TEAM, 0, s.y + s.height + 22, { size: 10, font: F.bold, w: A4W, align: 'CENTER', upper: true, ls: 10 });
    TX(pf, 'Problem statement set by xTerra Robotics', 0, s.y + s.height + 38, { size: 8, font: F.ital, w: A4W, align: 'CENTER', color: '#555555' });
    drawFigure(pf, 'robot', 90, 430, A4W - 180, 168, T.P, 'Cover figure');
    HL(pf, 90, 620, A4W - 180, 0.5, '#111111');
    const a = TX(pf, 'Abstract', 90, 632, { size: 8, font: F.bold, upper: true, ls: 10 });
    bars(pf, 90, 650, A4W - 180, 6, 12.4, '#D7D7D7');
    HL(pf, 90, 732, A4W - 180, 0.5, '#111111');
    TX(pf, 'Submission: ' + ZIPNAME + '   ·   Policy: final.pt + deploy.yaml   ·   2026', 0, 790, { size: 6.5, w: A4W, align: 'CENTER', color: '#555555', ls: 4 });
  }
});

// ---------------------------------------------------------------- D02
THEMES.push({
  id: 'D02', name: 'Journal Masthead', short: 'Journal article with a black masthead band, red section numbers, ruled section openings.',
  c: { ink: '#141414', bar: '#D9D9D9', rule: '#141414', acc: RED, head: '#141414', num: RED, cap: RED },
  P: basePal({ ink: '#141414' }), m: { t: 80, b: 58, l: 46, r: 46 }, gut: 18, lead: 12.4, hh: 66, fh: 46,
  h1: { style: 'inline', size: 12, numFmt: function (n) { return String(n); }, rule: 'above', ruleW: 1.2, ruleCol: '#141414', ruleGap: 6, spaceB: 12, spaceA: 6 },
  h2: { size: 9.5, numColor: RED },
  header: function (c, T) {
    R(c, 0, 0, A4W, 30, '#141414', { name: 'masthead band' });
    TX(c, 'DHAV-Hy Technical Reports', 46, 15, { size: 8.5, font: F.bold, color: '#FFFFFF', vmid: true, ls: 2 });
    TX(c, 'Team 5709  ·  Vol. 15  ·  2026', A4W - 46, 15, { size: 6.5, color: '#FFFFFF', anchor: 'end', vmid: true, ls: 6, upper: true });
    R(c, 46, 30, 40, 3, RED, { name: 'red tab' });
    const s = TX(c, 'Section', 46, 42, { size: 7, font: F.bold, upper: true, ls: 10, color: RED, w: 300 });
    HL(c, 46, 58, A4W - 92, 0.5, '#141414');
    return s;
  },
  footer: function (c, T) {
    HL(c, 46, 8, A4W - 92, 0.5, '#141414');
    TX(c, 'Team 5709 — Technical Report', 46, 18, { size: 6.5, color: '#666666' });
    return rightText(c, '1', A4W - 46, 17, 40, { size: 8, font: F.bold });
  },
  cover: function (pf, T) {
    R(pf, 0, 0, A4W, 132, '#141414', { name: 'masthead' });
    TX(pf, 'DHAV-Hy', 46, 30, { size: 12, font: F.bold, color: RED, upper: true, ls: 18 });
    TX(pf, 'Technical Reports', 46, 46, { size: 34, font: F.bold, color: '#FFFFFF', lh: 38 });
    TX(pf, 'Team 5709  ·  Vol. 15  ·  Mid Prep  ·  2026', A4W - 46, 108, { size: 7, color: '#FFFFFF', anchor: 'end', upper: true, ls: 8 });
    R(pf, 0, 132, A4W, 4, RED, { name: 'red rule' });
    TX(pf, 'Research report', 46, 168, { size: 7.5, font: F.bold, upper: true, ls: 14, color: RED });
    const t = TX(pf, TITLE, 46, 186, { size: 28, font: F.bold, w: 330, lh: 32 });
    const s = TX(pf, SUB, 46, t.y + t.height + 12, { size: 10, w: 330, lh: 14, color: '#444444' });
    TX(pf, TEAM, 46, s.y + s.height + 16, { size: 8.5, font: F.bold, upper: true, ls: 8 });
    HL(pf, 46, 430, 330, 0.5, '#141414');
    TX(pf, 'Abstract', 46, 440, { size: 8, font: F.bold });
    bars(pf, 46, 456, 330, 7, 12.4, '#D9D9D9');
    VL(pf, 394, 168, 372, 0.5, '#141414');
    TX(pf, 'In this report', 408, 168, { size: 7.5, font: F.bold, upper: true, ls: 10, color: RED });
    for (let i = 0; i < 12; i++) { TX(pf, pad2(i + 1), 408, 190 + i * 22, { size: 9, font: F.bold, color: RED }); R(pf, 432, 193 + i * 22, 70 + rnd() * 60, 3, '#D9D9D9', { r: 1.5 }); R(pf, 432, 201 + i * 22, 50 + rnd() * 40, 3, '#E8E8E8', { r: 1.5 }); }
    drawFigure(pf, 'terrain', 46, 572, A4W - 92, 150, Object.assign({}, T.P, { figBox: '#F4F4F4' }), 'Cover figure');
    TX(pf, 'Problem statement: xTerra Robotics  ·  Submission ' + ZIPNAME, 46, 790, { size: 6.5, color: '#666666', ls: 4 });
  }
});

// ---------------------------------------------------------------- D03
THEMES.push({
  id: 'D03', name: 'xTerra Brand', short: 'Built on the company palette: xTerra purple with a gold accent, numbered boxes, quiet body pages.',
  c: { ink: '#1A1530', bar: '#DCD8E8', rule: PUR, acc: PUR, head: '#1A1530', num: PUR, cap: PUR },
  P: basePal({ ink: '#1A1530', acc: PUR, acc2: '#D9951A', acc3: '#9B86D8', mute: '#CFC9E0', grid: '#ECE9F4' }),
  m: { t: 72, b: 62, l: 52, r: 52 }, gut: 18, lead: 12.5, hh: 56, fh: 52,
  h1: { style: 'box', size: 12, numFmt: function (n) { return String(n); }, spaceB: 12, spaceA: 7 },
  h2: { size: 9.5, numColor: PUR },
  header: function (c, T) {
    R(c, 0, 0, A4W, 6, PUR, { name: 'brand bar' }); R(c, 52, 0, 64, 6, GOLD, { name: 'gold tab' });
    TX(c, 'DHAV-Hy  ·  Technical Report', 52, 24, { size: 7, font: F.bold, color: PUR, ls: 4 });
    const s = rightText(c, 'Section', A4W - 52, 24, secW(T), { size: 7, color: '#1A1530' });
    HL(c, 52, 42, A4W - 104, 0.5, PUR, 0.35);
    return s;
  },
  footer: function (c, T) {
    TX(c, TEAM, 52, 22, { size: 6.5, color: '#6B6485', upper: true, ls: 8 });
    E(c, A4W - 52 - 20, 13, 20, 20, PUR, { name: 'page dot' });
    return TX(c, '1', A4W - 52 - 20, 18, { size: 7.5, font: F.bold, color: '#FFFFFF', w: 20, align: 'CENTER' });
  },
  cover: function (pf, T) {
    const top = R(pf, 0, 0, A4W, 540, null, { name: 'purple field' }); top.fills = [grad([[0, PUR], [1, PURD]], 90)];
    SV(pf, svgWrap(A4W, 540, '<path d="M0 470 L' + A4W + ' 250 L' + A4W + ' 300 L0 520 Z" fill="' + GOLD + '"/><path d="M0 440 L' + A4W + ' 220 L' + A4W + ' 232 L0 452 Z" fill="' + GOLD + '" opacity="0.45"/>'), 0, 0, 'gold sash');
    TX(pf, 'Technical Report', 52, 60, { size: 8, font: F.bold, color: GOLD, upper: true, ls: 18 });
    TX(pf, TITLE, 52, 80, { size: 28, font: F.bold, color: '#FFFFFF', w: 400, lh: 32 });
    SV(pf, svgWrap(330, 200, robotAt(T.P, 'line', 0, 200, 330, { ink: '#FFFFFF' })), A4W - 380, 250, 'Robot line art');
    TX(pf, SUB, 52, 580, { size: 11, color: '#1A1530', w: 360, lh: 15 });
    const cells = [['Team', TEAM], ['Problem statement', 'xTerra Robotics · DHAV-Hy'], ['Stage', 'Mid Prep · 2026']];
    cells.forEach(function (cl, i) {
      const x = 52 + i * 166;
      HL(pf, x, 660, 150, 1.5, i === 0 ? GOLD : PUR);
      TX(pf, cl[0], x, 670, { size: 6.5, upper: true, ls: 10, color: PUR });
      TX(pf, cl[1], x, 684, { size: 9, font: F.bold, color: '#1A1530', w: 150 });
    });
    R(pf, 0, A4H - 10, A4W, 10, PUR, { name: 'base bar' }); R(pf, 52, A4H - 10, 64, 10, GOLD, { name: 'gold tab' });
  }
});

// ---------------------------------------------------------------- D04
THEMES.push({
  id: 'D04', name: 'PS Cover Graphics', short: 'Echoes the problem-statement PDF: red and black block grid, offset squares, red half-circles.',
  c: { ink: '#000000', bar: '#D9D6D6', rule: '#000000', acc: RED, head: '#000000', num: RED, cap: RED },
  P: basePal({ ink: '#000000', acc: RED, acc2: '#000000', acc3: '#7A7A7A', mute: '#C8C4C4', grid: '#E8E5E5' }),
  m: { t: 84, b: 70, l: 50, r: 50 }, gut: 18, lead: 12.5, hh: 72, fh: 64,
  h1: { style: 'inline', size: 15, numFmt: function (n) { return String(n); }, numGap: 8, spaceB: 12, spaceA: 7 },
  h2: { size: 10, numColor: RED },
  header: function (c, T) {
    R(c, 50, 26, 20, 20, RED, { name: 'red square' }); R(c, 62, 38, 12, 12, '#000000', { name: 'offset square' });
    TX(c, 'Team 5709', 82, 26, { size: 9, font: F.bold, lh: 10 });
    TX(c, 'Technical Report', 82, 37, { size: 9, font: F.bold, lh: 10 });
    R(c, A4W - 36, 20, 12, 30, RED, { name: 'red bar' }); R(c, A4W - 46, 14, 14, 14, '#000000', { name: 'black square' });
    return rightText(c, 'Section', A4W - 56, 38, secW(T), { size: 7.5, font: F.bold, upper: true, ls: 6, color: RED });
  },
  footer: function (c, T) {
    c.clipsContent = true;
    E(c, A4W - 230, 26, 180, 180, RED, { name: 'half circle' });
    E(c, A4W - 180, 48, 80, 80, '#FFFFFF', { name: 'half circle cut' });
    R(c, 50, 30, 12, 12, RED, { name: 'square' }); R(c, 58, 38, 10, 10, '#000000', { name: 'square' });
    return TX(c, '1', 76, 30, { size: 10, font: F.bold, w: 40 });
  },
  cover: function (pf, T) {
    const gx = 30, gy = 36, gw = A4W - 60, gh = 520, cols = 5, rows = 5, cw = gw / cols, chh = gh / rows;
    const pat = ['RRBBR', 'BBBBR', 'RBBBB', 'BBBBB', 'RRRBB'];
    for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) R(pf, gx + k * cw, gy + r * chh, cw, chh, pat[r][k] === 'R' ? RED : '#000000', { name: 'grid cell' });
    const rob = SV(pf, svgWrap(gw, gh, robotAt(Object.assign({}, T.P, { acc: '#5A3FC0', mute: '#D9D9D9', ink: '#202020' }), 'solid', gw * 0.08, gh - 70, gw * 0.84)), gx, gy, 'Robot');
    for (let k = 1; k < cols; k++) VL(pf, gx + k * cw, gy, gh, 1.2, RED);
    for (let r = 1; r < rows; r++) HL(pf, gx, gy + r * chh, gw, 1.2, RED);
    R(pf, gx, gy + gh - 104, gw * 0.62, 104, RED, { name: 'label band' });
    TX(pf, 'TECHNICAL', gx + 18, gy + gh - 96, { size: 34, font: F.bold, color: '#FFFFFF', lh: 38 });
    TX(pf, 'REPORT', gx + 18, gy + gh - 58, { size: 34, font: F.bold, color: '#FFFFFF', lh: 38 });
    R(pf, gx + 24, gy + 20, 150, 46, RED, { name: 'badge' });
    TX(pf, 'Team 5709', gx + 36, gy + 30, { size: 10, font: F.bold, color: '#FFFFFF' });
    TX(pf, 'DHAV-Hy  ·  Mid Prep', gx + 36, gy + 44, { size: 7.5, color: '#FFFFFF' });
    R(pf, A4W - 30, 0, 22, 22, '#000000'); R(pf, A4W - 60, gy + gh - 10, 40, 30, '#000000'); R(pf, 8, 64, 10, 30, RED);
    TX(pf, TITLE, 30, 600, { size: 30, font: F.bold, w: A4W - 80, lh: 33 });
    TX(pf, SUB, 30, 680, { size: 10, w: 380, lh: 14, color: '#333333' });
    R(pf, 8, A4H - 40, 22, 30, '#000000'); R(pf, A4W - 40, A4H - 60, 22, 34, RED); R(pf, A4W - 32, A4H - 44, 22, 34, '#000000');
  }
});

// ---------------------------------------------------------------- D05
THEMES.push({
  id: 'D05', name: 'Swiss Minimal', short: 'International-style grid: big numerals, one red dot, strict left alignment, lots of white.',
  c: { ink: '#0A0A0A', bar: '#DEDEDE', rule: '#0A0A0A', acc: RED, head: '#0A0A0A', num: RED, cap: '#0A0A0A' },
  P: basePal({ ink: '#0A0A0A', acc: RED, acc2: '#0A0A0A', acc3: '#8C8C8C' }), m: { t: 86, b: 72, l: 56, r: 44 }, gut: 16, lead: 12.2, hh: 70, fh: 64,
  h1: { style: 'stack', size: 15, numSize: 24, numFmt: pad2, spaceB: 16, spaceA: 7 },
  h2: { size: 8.5, upper: true, ls: 6, numColor: '#0A0A0A' },
  pfmt: pad2, wideRule: false,
  header: function (c, T) {
    const s = TX(c, 'Section', 56, 34, { size: 9, font: F.bold, w: 300 });
    TX(c, TEAM, A4W - 44 - 14, 36, { size: 7, anchor: 'end' });
    E(c, A4W - 44 - 8, 37, 8, 8, RED, { name: 'red dot' });
    HL(c, 56, 56, A4W - 100, 1, '#0A0A0A');
    return s;
  },
  footer: function (c, T) {
    TX(c, 'Technical Report — ' + ZIPNAME, A4W - 44, 30, { size: 6.5, anchor: 'end', color: '#555555' });
    return TX(c, '01', 56, 18, { size: 22, font: F.bold, w: 80, lh: 24 });
  },
  cover: function (pf, T) {
    for (let k = 0; k < 5; k++) VL(pf, 56 + k * 123.75, 0, A4H, 0.4, '#0A0A0A', 0.12);
    TX(pf, '5709', 50, 60, { size: 150, font: F.bold, ls: -5, lh: 150 });
    E(pf, A4W - 44 - 120, 250, 120, 120, RED, { name: 'red disc' });
    TX(pf, 'Technical Report', 56, 410, { size: 9, font: F.bold, upper: true, ls: 14 });
    TX(pf, TITLE, 56, 430, { size: 34, font: F.bold, w: 440, lh: 37, ls: -1 });
    SV(pf, svgWrap(200, 124, robotAt(T.P, 'line', 0, 124, 200, { ink: '#0A0A0A' })), A4W - 44 - 200, 560, 'Robot line art');
    HL(pf, 56, 720, A4W - 100, 1, '#0A0A0A');
    [['Problem', 'DHAV-Hy wheeled-legged quadruped — high-speed blind locomotion'], ['Set by', 'xTerra Robotics'], ['Stage', 'Mid Prep, 2026']].forEach(function (m, i) {
      TX(pf, m[0], 56 + i * 165, 732, { size: 6.5, font: F.bold, upper: true, ls: 10 });
      TX(pf, m[1], 56 + i * 165, 746, { size: 8, w: 150, lh: 11 });
    });
  }
});

// ---------------------------------------------------------------- D06
THEMES.push({
  id: 'D06', name: 'Telemetry', short: 'Mission-control look: HUD brackets, rulers, channel labels, green/amber signal colours.',
  c: { ink: '#0E1116', bar: '#DADDE2', rule: '#0E1116', acc: '#00A07A', head: '#0E1116', num: '#00A07A', cap: '#00A07A' },
  P: basePal({ ink: '#0E1116', acc: '#00A07A', acc2: '#E39B12', acc3: '#3D7FD9', mute: '#C9CED6', grid: '#E5E8EC' }),
  m: { t: 78, b: 64, l: 58, r: 46 }, gut: 16, lead: 12.4, hh: 64, fh: 52,
  h1: { style: 'inline', size: 10.5, upper: true, ls: 8, numFmt: function (n) { return '[' + pad2(n) + ']'; }, rule: 'below', ruleW: 0.5, ruleGap: 4, spaceB: 12, spaceA: 7 },
  h2: { size: 8, upper: true, ls: 6, numColor: '#00A07A' },
  cap: { upper: true, ls: 6 }, figPrefix: 'Fig', tabPrefix: 'Tab', tab: { upper: true, zebra: '#F4F6F8' },
  pfmt: function (n) { return pad2(n) + ' / 13'; },
  header: function (c, T) {
    const br = '<path d="M0 10 L0 0 L10 0" fill="none" stroke="#0E1116" stroke-width="1"/>';
    SV(c, svgWrap(10, 10, br), 46, 20, 'bracket');
    SV(c, svgWrap(10, 10, '<path d="M0 0 L10 0 L10 10" fill="none" stroke="#0E1116" stroke-width="1"/>'), A4W - 46, 20, 'bracket');
    E(c, 62, 27, 5, 5, '#00A07A', { name: 'status led' });
    TX(c, 'Team 5709 // Technical Report', 72, 26, { size: 6.5, upper: true, ls: 14, color: '#0E1116' });
    const s = rightText(c, 'Section', A4W - 58, 25, secW(T), { size: 7, font: F.bold, upper: true, ls: 10 });
    let tk = '';
    for (let x = 0; x <= A4W - 104; x += 10) tk += '<line x1="' + x + '" y1="0" x2="' + x + '" y2="' + (x % 50 === 0 ? 6 : 3) + '" stroke="#0E1116" stroke-width="0.5"/>';
    SV(c, svgWrap(A4W - 104 + 1, 7, '<line x1="0" y1="0" x2="' + (A4W - 104) + '" y2="0" stroke="#0E1116" stroke-width="0.8"/>' + tk), 58, 46, 'ruler');
    return s;
  },
  footer: function (c, T) {
    TX(c, 'DHAV-Hy // 50 Hz // 16 DoF // blind', 58, 22, { size: 6, upper: true, ls: 12, color: '#6B7380' });
    TX(c, 'PG', A4W - 46 - 54, 22, { size: 6, upper: true, ls: 10, color: '#6B7380', anchor: 'end' });
    return rightText(c, '01 / 13', A4W - 46, 20, 50, { size: 8, font: F.bold, color: '#00A07A' });
  },
  deco: function (pf, T, pno) {
    let tk = '';
    for (let y = 0; y <= 680; y += 10) tk += '<line x1="' + (y % 50 === 0 ? 0 : 4) + '" y1="' + y + '" x2="8" y2="' + y + '" stroke="#0E1116" stroke-width="0.5"/>';
    SV(pf, svgWrap(9, 681, '<line x1="8" y1="0" x2="8" y2="680" stroke="#0E1116" stroke-width="0.6"/>' + tk), 24, 82, 'side ruler');
  },
  cover: function (pf, T) {
    pf.fills = [paint('#0B0E13')];
    let g = '';
    for (let x = 0; x <= A4W; x += 20) g += '<line x1="' + x + '" y1="0" x2="' + x + '" y2="' + A4H + '" stroke="#FFFFFF" stroke-opacity="' + (x % 100 === 0 ? 0.09 : 0.035) + '" stroke-width="0.6"/>';
    for (let y = 0; y <= A4H; y += 20) g += '<line x1="0" y1="' + y + '" x2="' + A4W + '" y2="' + y + '" stroke="#FFFFFF" stroke-opacity="' + (y % 100 === 0 ? 0.09 : 0.035) + '" stroke-width="0.6"/>';
    SV(pf, svgWrap(A4W, A4H, g), 0, 0, 'grid');
    const hud = function (x, y, w, h) { const L2 = 14; return '<path d="M' + x + ' ' + (y + L2) + ' V' + y + ' H' + (x + L2) + ' M' + (x + w - L2) + ' ' + y + ' H' + (x + w) + ' V' + (y + L2) + ' M' + (x + w) + ' ' + (y + h - L2) + ' V' + (y + h) + ' H' + (x + w - L2) + ' M' + (x + L2) + ' ' + (y + h) + ' H' + x + ' V' + (y + h - L2) + '" fill="none" stroke="#00D29E" stroke-width="1.2"/>'; };
    SV(pf, svgWrap(A4W, A4H, hud(30, 30, A4W - 60, A4H - 60)), 0, 0, 'HUD frame');
    TX(pf, 'Technical Report // Team 5709', 56, 64, { size: 7.5, upper: true, ls: 18, color: '#00D29E' });
    TX(pf, TITLE, 56, 86, { size: 28, font: F.bold, color: '#F2F5F8', w: 420, lh: 32 });
    TX(pf, SUB, 56, 162, { size: 9.5, color: '#9AA6B2', w: 380, lh: 13 });
    const DP = Object.assign({}, T.P, { ink: '#9AA6B2', grid: '#1E2733', paper: '#0B0E13', acc: '#00D29E', acc2: '#F0A92A', mute: '#3A4554' });
    drawFigure(pf, 'track', 56, 230, A4W - 112, 220, Object.assign({}, DP, { figPad: 0 }), 'Signal traces');
    SV(pf, svgWrap(260, 160, robotAt(DP, 'line', 0, 160, 260, { ink: '#00D29E' })), 56, 480, 'Robot line art');
    const ro = [['V_X', 'm/s'], ['COT', '—'], ['ROLL', 'deg'], ['PAYLOAD', 'kg']];
    ro.forEach(function (r, i) {
      const x = 56 + i * 124, y = 680;
      R(pf, x, y, 112, 72, null, { stroke: '#2A3442', sw: 0.8, name: 'readout' });
      TX(pf, r[0], x + 10, y + 10, { size: 6.5, upper: true, ls: 14, color: '#00D29E' });
      TX(pf, '— —', x + 10, y + 26, { size: 22, font: F.bold, color: '#F2F5F8' });
      TX(pf, r[1], x + 102, y + 56, { size: 6.5, color: '#6B7380', anchor: 'end' });
    });
    TX(pf, 'CH 00 // ' + ZIPNAME + ' // MID PREP', 56, 776, { size: 6.5, upper: true, ls: 14, color: '#6B7380' });
  }
});

// ---------------------------------------------------------------- D07
THEMES.push({
  id: 'D07', name: 'Map Sheet', short: 'Domain-themed survey sheet: neatline frame, grid coordinates, contour lines, sensor-colour legend.',
  c: { ink: '#2B2A26', bar: '#DAD6CC', rule: '#2B2A26', acc: '#3D6B4F', head: '#2B2A26', num: '#3D6B4F', cap: '#3D6B4F', page: '#FBF9F4' },
  P: basePal({ ink: '#2B2A26', acc: '#3D6B4F', acc2: '#B5652B', acc3: '#2F6FB0', mute: '#CFC9BB', grid: '#E6E1D6' }),
  m: { t: 80, b: 76, l: 58, r: 58 }, gut: 18, lead: 12.4, hh: 64, fh: 64,
  h1: { style: 'box', size: 11, boxR: 0, numFmt: function (n) { return String(n); }, spaceB: 12, spaceA: 7 },
  h2: { size: 9.5, color: '#2B2A26', numColor: '#B5652B' },
  pfmt: function (n) { return 'Sheet ' + pad2(n) + ' / 13'; },
  header: function (c, T) {
    TX(c, 'DHAV-Hy locomotion survey  ·  Team 5709', 58, 38, { size: 6.5, upper: true, ls: 10 });
    const s = rightText(c, 'Section', A4W - 58, 37, secW(T), { size: 7.5, font: F.bold, color: '#3D6B4F' });
    HL(c, 58, 52, A4W - 116, 0.5, '#2B2A26');
    return s;
  },
  footer: function (c, T) {
    HL(c, 58, 6, A4W - 116, 0.5, '#2B2A26');
    [['IMU', '#2F6FB0'], ['Joint encoders', '#C2452D'], ['Wheel speed', '#E0A526']].forEach(function (k, i) {
      R(c, 58 + i * 84, 16, 8, 8, k[1], { name: 'legend chip' });
      TX(c, k[0], 70 + i * 84, 16, { size: 6.5 });
    });
    return rightText(c, 'Sheet 01 / 13', A4W - 58, 15, 90, { size: 7.5, font: F.bold });
  },
  deco: function (pf, T, pno) {
    R(pf, 22, 22, A4W - 44, A4H - 44, null, { stroke: '#2B2A26', sw: 0.8, name: 'neatline' });
    R(pf, 27, 27, A4W - 54, A4H - 54, null, { stroke: '#2B2A26', sw: 0.3, name: 'inner neatline' });
    const L1 = 'ABCDEF';
    for (let i = 0; i < 6; i++) {
      const x = 27 + (A4W - 54) * (i + 0.5) / 6;
      TX(pf, L1[i], x, 14, { size: 6, anchor: 'middle', color: '#2B2A26' });
      TX(pf, L1[i], x, A4H - 20, { size: 6, anchor: 'middle', color: '#2B2A26' });
      if (i) { VL(pf, 27 + (A4W - 54) * i / 6, 22, 5, 0.5, '#2B2A26'); VL(pf, 27 + (A4W - 54) * i / 6, A4H - 27, 5, 0.5, '#2B2A26'); }
    }
    for (let i = 0; i < 8; i++) {
      const y = 27 + (A4H - 54) * (i + 0.5) / 8;
      TX(pf, String(i + 1), 12, y, { size: 6, vmid: true });
      TX(pf, String(i + 1), A4W - 17, y, { size: 6, vmid: true });
      if (i) { HL(pf, 22, 27 + (A4H - 54) * i / 8, 5, 0.5, '#2B2A26'); HL(pf, A4W - 27, 27 + (A4H - 54) * i / 8, 5, 0.5, '#2B2A26'); }
    }
  },
  cover: function (pf, T) {
    pf.fills = [paint('#F3EFE4')];
    let s = '';
    const cx = [380, 160, 470], cy = [300, 560, 640];
    for (let c = 0; c < 3; c++) for (let k = 1; k <= 9; k++) {
      const pts = [], r0 = 18 * k + c * 6;
      for (let a = 0; a <= 36; a++) { const th = a / 36 * Math.PI * 2; const rr = r0 * (1 + 0.18 * Math.sin(th * 3 + c) + 0.07 * Math.sin(th * 5 + k)); pts.push([cx[c] + rr * Math.cos(th) * 1.25, cy[c] + rr * Math.sin(th)]); }
      s += poly(pts, k % 4 === 0 ? '#8C6A43' : '#B39A78', k % 4 === 0 ? 0.9 : 0.5, { close: true });
    }
    s += poly([[60, 760], [140, 690], [210, 640], [300, 600], [350, 520], [420, 470], [500, 400], [540, 330]], '#B5652B', 1.6, { dash: '6 4' });
    [[60, 760], [210, 640], [350, 520], [500, 400]].forEach(function (p) { s += '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="4" fill="#F3EFE4" stroke="#B5652B" stroke-width="1.4"/>'; });
    const g = SV(pf, svgWrap(A4W, A4H, s), 0, 0, 'Contours + route');
    T.deco(pf, T, 1);
    SV(pf, svgWrap(70, 44, robotAt(T.P, 'solid', 0, 44, 70)), 505, 300, 'Robot marker');
    TX(pf, 'Technical Report', 48, 52, { size: 8, font: F.bold, upper: true, ls: 16, color: '#3D6B4F' });
    TX(pf, TITLE, 48, 70, { size: 26, font: F.bold, w: 360, lh: 30 });
    TX(pf, SUB, 48, 140, { size: 9.5, w: 300, lh: 13, color: '#4A4740' });
    R(pf, 48, 640, 150, 128, '#FBF9F4', { stroke: '#2B2A26', sw: 0.6, name: 'legend box' });
    TX(pf, 'Legend', 58, 650, { size: 7, font: F.bold, upper: true, ls: 10 });
    [['IMU', '#2F6FB0'], ['Joint encoders', '#C2452D'], ['Wheel speed', '#E0A526'], ['Route (100 m dash)', '#B5652B'], ['Contour (terrain)', '#8C6A43']].forEach(function (k, i) {
      R(pf, 58, 670 + i * 18, 10, 6, k[1]); TX(pf, k[0], 74, 668 + i * 18, { size: 7 });
    });
    const bx = 330, by = 680, bw = 218;
    R(pf, bx, by, bw, 88, '#FBF9F4', { stroke: '#2B2A26', sw: 0.8, name: 'title block' });
    [['Team', TEAM], ['Sheet', '01 / 13'], ['Problem', 'xTerra Robotics · DHAV-Hy'], ['Stage', 'Mid Prep · 2026']].forEach(function (r, i) {
      const y = by + i * 22;
      if (i) HL(pf, bx, y, bw, 0.5, '#2B2A26');
      TX(pf, r[0], bx + 8, y + 11, { size: 6, upper: true, ls: 10, color: '#6B675C', vmid: true });
      TX(pf, r[1], bx + 64, y + 11, { size: 8, font: F.bold, vmid: true });
    });
    VL(pf, bx + 56, by, 88, 0.5, '#2B2A26');
  }
});

// ---------------------------------------------------------------- D08
THEMES.push({
  id: 'D08', name: 'Kinetic', short: 'Motion-graphic energy: slanted speed streaks, oblique type, a progress bar that fills page by page.',
  c: { ink: '#111111', bar: '#DADADA', rule: '#111111', acc: '#E0301E', head: '#111111', num: '#E0301E', cap: '#E0301E' },
  P: basePal({ acc: '#E0301E', acc2: '#FF7A1A', acc3: '#444444' }), m: { t: 78, b: 68, l: 52, r: 48 }, gut: 16, lead: 12.4, hh: 64, fh: 58,
  h1: { style: 'inline', size: 14, italic: true, numFmt: pad2, numGap: 8, spaceB: 12, spaceA: 7 },
  h2: { size: 9.5, numColor: '#E0301E' }, pfmt: pad2,
  header: function (c, T) {
    let st = '';
    [[0, 38], [10, 26], [20, 14]].forEach(function (s, i) { st += '<path d="M' + (6 + s[0] * 0) + ' ' + (i * 6) + ' L' + (6 + s[1]) + ' ' + (i * 6) + ' L' + s[1] + ' ' + (i * 6 + 4) + ' L0 ' + (i * 6 + 4) + ' Z" fill="' + ['#E0301E', '#F2541C', '#FF7A1A'][i] + '"/>'; });
    SV(c, svgWrap(46, 16, st), 52, 26, 'speed streaks');
    TX(c, 'Team 5709 / Technical Report', 104, 28, { size: 7, font: F.boldItal, upper: true, ls: 6 });
    const s = rightText(c, 'Section', A4W - 48, 28, secW(T), { size: 7.5, font: F.boldItal, color: '#E0301E' });
    HL(c, 52, 50, A4W - 100, 0.5, '#111111');
    return s;
  },
  footer: function (c, T) {
    R(c, 52, 22, A4W - 100 - 50, 1.5, '#E4E4E4', { name: 'progress track' });
    TX(c, '0 m', 52, 30, { size: 6, color: '#888888' });
    TX(c, '100 m', A4W - 100 - 2, 30, { size: 6, color: '#888888', anchor: 'end' });
    return rightText(c, '01', A4W - 48, 14, 40, { size: 13, font: F.boldItal });
  },
  deco: function (pf, T, pno) {
    const w = (A4W - 150) * pno / 13;
    const b = R(pf, 52, A4H - 58 + 22, w, 1.5, null, { name: 'progress fill' }); b.fills = [grad([[0, '#E0301E'], [1, '#FF7A1A']], 0)];
    E(pf, 52 + w - 3, A4H - 58 + 19.75, 6, 6, '#E0301E', { name: 'progress marker' });
  },
  cover: function (pf, T) {
    let s = '';
    for (let i = 0; i < 26; i++) {
      const y = 250 + i * 13 + rnd() * 4, len = 120 + rnd() * 380, x = A4W - len - rnd() * 60, h = 3 + rnd() * 6;
      s += '<path d="M' + f2(x + 10) + ' ' + f2(y) + ' L' + f2(x + len + 10) + ' ' + f2(y) + ' L' + f2(x + len) + ' ' + f2(y + h) + ' L' + f2(x) + ' ' + f2(y + h) + ' Z" fill="' + (i % 3 === 0 ? '#E0301E' : (i % 3 === 1 ? '#FF7A1A' : '#F2541C')) + '" opacity="' + f2(0.25 + rnd() * 0.7) + '"/>';
    }
    SV(pf, svgWrap(A4W, A4H, s), 0, 0, 'Speed streaks');
    for (let k = 3; k >= 1; k--) { const g = SV(pf, svgWrap(300, 184, robotAt(T.P, 'solid', 0, 184, 300)), 150 - k * 34, 430, 'Robot ghost'); g.opacity = 0.12 * (4 - k); }
    SV(pf, svgWrap(300, 184, robotAt(T.P, 'solid', 0, 184, 300, { body: '#E0301E', mute: '#D8D8D8', ink: '#111111' })), 150, 430, 'Robot');
    let ln = '';
    for (let i = 0; i < 4; i++) ln += '<line x1="0" y1="' + (i * 18) + '" x2="' + A4W + '" y2="' + (i * 18) + '" stroke="#111111" stroke-width="' + (i === 0 ? 1.2 : 0.5) + '"/>';
    for (let x = 52; x < A4W; x += 49) ln += '<line x1="' + x + '" y1="0" x2="' + (x - 8) + '" y2="54" stroke="#111111" stroke-width="0.5" stroke-dasharray="2 3"/>';
    SV(pf, svgWrap(A4W, 56, ln), 0, 616, 'Track lanes');
    TX(pf, '0 m', 52, 680, { size: 8, font: F.boldItal }); TX(pf, '100 m', A4W - 48, 680, { size: 8, font: F.boldItal, anchor: 'end' });
    TX(pf, 'Technical Report / Team 5709', 52, 70, { size: 8, font: F.boldItal, upper: true, ls: 14, color: '#E0301E' });
    TX(pf, TITLE, 52, 90, { size: 34, font: F.boldItal, w: 460, lh: 37 });
    TX(pf, SUB, 52, 182, { size: 10, w: 340, lh: 14, color: '#444444' });
    TX(pf, 'xTerra Robotics  ·  Mid Prep  ·  ' + ZIPNAME, 52, 780, { size: 7, upper: true, ls: 10, color: '#666666' });
  }
});

// ---------------------------------------------------------------- D09
THEMES.push({
  id: 'D09', name: 'Glass Gradient', short: 'Modern soft-gradient cover with frosted-glass panels; body pages stay white with rounded, tinted panels.',
  c: { ink: '#1B1530', bar: '#E1DDEE', rule: '#C9C2E6', acc: '#6C4CF5', head: '#1B1530', num: '#6C4CF5', cap: '#6C4CF5' },
  P: basePal({ ink: '#1B1530', acc: '#6C4CF5', acc2: '#FF6FAE', acc3: '#38B6FF', mute: '#D3CCEB', grid: '#EEEAF8', figBox: '#FAF9FF', figStroke: '#E8E3FA', figR: 8, figPad: 8 }),
  m: { t: 80, b: 66, l: 50, r: 50 }, gut: 18, lead: 12.5, hh: 64, fh: 56,
  h1: { style: 'pill', size: 12, numFmt: function (n) { return String(n); }, spaceB: 12, spaceA: 7 },
  numPaint: function () { return grad([[0, '#6C4CF5'], [1, '#FF6FAE']], 0); },
  h2: { size: 9.5, numColor: '#6C4CF5' },
  tab: { frame: true, r: 6, headFill: '#F3F0FF' }, abs: { box: '#F6F3FF', stroke: '#E4DEFA', r: 10 },
  header: function (c, T) {
    const chip = R(c, 50, 22, A4W - 100, 28, null, { r: 14, stroke: '#E4DEFA', sw: 0.8, name: 'glass chip' });
    chip.fills = [grad([[0, '#F1EDFF'], [1, '#FFEFF6']], 0)];
    const d = E(c, 62, 32, 8, 8, null, { name: 'gradient dot' }); d.fills = [grad([[0, '#6C4CF5'], [1, '#FF6FAE']], 0)];
    TX(c, 'Team 5709 · Technical Report', 76, 31, { size: 7, font: F.bold });
    return rightText(c, 'Section', A4W - 64, 31, secW(T), { size: 7, color: '#6C4CF5' });
  },
  footer: function (c, T) {
    TX(c, ZIPNAME, 50, 22, { size: 6.5, color: '#8A84A3' });
    const p = R(c, A4W - 50 - 44, 17, 44, 18, null, { r: 9, name: 'page pill' }); p.fills = [grad([[0, '#6C4CF5'], [1, '#FF6FAE']], 0)];
    return TX(c, '1', A4W - 50 - 44, 21, { size: 7.5, font: F.bold, color: '#FFFFFF', w: 44, align: 'CENTER' });
  },
  deco: function (pf, T, pno) {
    const b = E(pf, A4W - 150, -110, 260, 200, '#6C4CF5', { op: 0.10, name: 'soft glow' }); setEffects(b, [blur(60)]);
  },
  cover: function (pf, T) {
    pf.fills = [paint('#F4F1FF')];
    [[-60, 40, 360, 320, '#6C4CF5', 0.75], [300, -40, 360, 340, '#FF6FAE', 0.6], [220, 300, 420, 360, '#38B6FF', 0.5], [-80, 560, 360, 320, '#FF6FAE', 0.35]].forEach(function (b) {
      const e = E(pf, b[0], b[1], b[2], b[3], b[4], { op: b[5], name: 'gradient blob' }); setEffects(e, [blur(90)]);
    });
    SV(pf, svgWrap(300, 184, robotAt(T.P, 'line', 0, 184, 300, { ink: '#FFFFFF' })), A4W / 2 - 150, 96, 'Robot line art');
    const card = R(pf, 50, 320, A4W - 100, 360, '#FFFFFF', { op: 0.38, r: 24, stroke: '#FFFFFF', sop: 0.8, sw: 1, name: 'glass card' });
    setEffects(card, [bgBlur(30), shadow(18, 40, '#3B2A86', 0.12)]);
    ['Technical Report', TEAM, 'Mid Prep'].forEach(function (t, i) {
      const tt = TX(pf, t, 0, 0, { size: 7, font: F.bold, upper: true, ls: 8, color: '#4A3FA8' });
      const x = 76 + i * 128;
      const p = R(pf, x, 346, tt.width + 18, 20, '#FFFFFF', { op: 0.7, r: 10, name: 'chip' });
      tt.remove(); TX(pf, t, x + 9, 356, { size: 7, font: F.bold, upper: true, ls: 8, color: '#4A3FA8', vmid: true });
    });
    TX(pf, TITLE, 76, 392, { size: 30, font: F.bold, w: A4W - 152, lh: 34, color: '#1B1530' });
    TX(pf, SUB, 76, 476, { size: 10.5, w: 380, lh: 15, color: '#4A4560' });
    [['v_x', 'm/s'], ['COT', ''], ['Payload', 'kg']].forEach(function (k, i) {
      const x = 76 + i * 150;
      const c = R(pf, x, 560, 136, 90, '#FFFFFF', { op: 0.55, r: 16, stroke: '#FFFFFF', sw: 1, name: 'stat card' }); setEffects(c, [bgBlur(20)]);
      TX(pf, k[0], x + 14, 574, { size: 7, font: F.bold, color: '#6C4CF5', upper: true, ls: 6 });
      TX(pf, '— —', x + 14, 592, { size: 24, font: F.bold, color: '#1B1530' });
      TX(pf, k[1], x + 122, 634, { size: 7, color: '#8A84A3', anchor: 'end' });
    });
    TX(pf, 'xTerra Robotics · DHAV-Hy · ' + ZIPNAME, 0, 780, { size: 7, w: A4W, align: 'CENTER', color: '#4A4560', ls: 6 });
  }
});

// ---------------------------------------------------------------- D10
THEMES.push({
  id: 'D10', name: 'Engineering Datasheet', short: 'Blueprint cover and title-block header/footer like an engineering drawing; column rule, framed tables.',
  c: { ink: '#10243F', bar: '#D5DCE6', rule: '#10243F', acc: '#1F5FBF', head: '#10243F', num: '#1F5FBF', cap: '#1F5FBF' },
  P: basePal({ ink: '#10243F', acc: '#1F5FBF', acc2: '#D9822B', acc3: '#6E8DB8', mute: '#C7D1DE', grid: '#E3E8EF' }),
  m: { t: 82, b: 76, l: 50, r: 50 }, gut: 16, lead: 12.4, hh: 66, fh: 50, colRule: true,
  h1: { style: 'inline', size: 10.5, upper: true, ls: 6, numFmt: function (n) { return '§' + n; }, rule: 'below', ruleW: 0.5, ruleGap: 4, spaceB: 12, spaceA: 7 },
  h2: { size: 8.5, upper: true, ls: 4, numColor: '#1F5FBF' },
  tab: { frame: true, headFill: '#EEF2F8', upper: true }, figPrefix: 'Fig.', pfmt: pad2,
  header: function (c, T) {
    const x = 50, y = 22, w = A4W - 100, h = 32, cw = [80, 118, w - 80 - 118 - 64, 64];
    R(c, x, y, w, h, null, { stroke: '#10243F', sw: 0.7, name: 'title block' });
    const lab = ['Team', 'Document', 'Section', 'Rev'], val = ['5709', 'Technical Report', 'Section', 'A'];
    let cx = x, sNode = null;
    cw.forEach(function (ww, i) {
      if (i) VL(c, cx, y, h, 0.5, '#10243F');
      TX(c, lab[i], cx + 5, y + 4, { size: 4.8, upper: true, ls: 10, color: '#6E8DB8' });
      const t = TX(c, val[i], cx + 5, y + 14, { size: 7.5, font: F.bold, w: ww - 10 });
      if (i === 2) sNode = t;
      cx += ww;
    });
    return sNode;
  },
  footer: function (c, T) {
    const x = 50, y = 8, w = A4W - 100, h = 26;
    R(c, x, y, w, h, null, { stroke: '#10243F', sw: 0.7, name: 'title block' });
    VL(c, x + w - 150, y, h, 0.5, '#10243F'); VL(c, x + w - 64, y, h, 0.5, '#10243F');
    TX(c, 'DHAV-Hy · wheeled-legged quadruped · blind high-speed policy', x + 6, y + 13, { size: 6.5, upper: true, ls: 6, vmid: true });
    TX(c, ZIPNAME, x + w - 144, y + 13, { size: 6.5, vmid: true });
    TX(c, 'Sheet', x + w - 58, y + 4, { size: 4.8, upper: true, ls: 10, color: '#6E8DB8' });
    return TX(c, '01', x + w - 58, y + 12, { size: 8, font: F.bold, w: 50 });
  },
  deco: function (pf, T) {
    const m = '<path d="M0 8 H14 M8 0 V14" stroke="#10243F" stroke-width="0.5" fill="none"/>';
    [[14, 14], [A4W - 28, 14], [14, A4H - 28], [A4W - 28, A4H - 28]].forEach(function (p) { SV(pf, svgWrap(14, 14, m), p[0], p[1], 'registration mark'); });
  },
  cover: function (pf, T) {
    pf.fills = [paint('#0F2D5C')];
    let g = '';
    for (let x = 0; x <= A4W; x += 12) g += '<line x1="' + x + '" y1="0" x2="' + x + '" y2="' + A4H + '" stroke="#FFFFFF" stroke-opacity="' + (x % 60 === 0 ? 0.14 : 0.05) + '" stroke-width="0.5"/>';
    for (let y = 0; y <= A4H; y += 12) g += '<line x1="0" y1="' + y + '" x2="' + A4W + '" y2="' + y + '" stroke="#FFFFFF" stroke-opacity="' + (y % 60 === 0 ? 0.14 : 0.05) + '" stroke-width="0.5"/>';
    SV(pf, svgWrap(A4W, A4H, g), 0, 0, 'blueprint grid');
    R(pf, 24, 24, A4W - 48, A4H - 48, null, { stroke: '#FFFFFF', sw: 1, name: 'border' });
    const rw = 430, rx = (A4W - rw) / 2, gy = 560, sc = rw / 232, top = gy - 142 * sc;
    SV(pf, svgWrap(rw + 2, 142 * sc + 2, robotAt(T.P, 'line', 1, 142 * sc + 1, rw, { ink: '#FFFFFF' })), rx - 1, top - 1, 'Robot drawing');
    let d = arrow(rx + 20 * sc + 30, gy + 26, rx + 20 * sc, gy + 26, '#9CC3FF', 0.7) + arrow(rx + 218 * sc - 30, gy + 26, rx + 218 * sc, gy + 26, '#9CC3FF', 0.7);
    d += '<line x1="' + f2(rx + 20 * sc) + '" y1="' + (gy + 6) + '" x2="' + f2(rx + 20 * sc) + '" y2="' + (gy + 32) + '" stroke="#9CC3FF" stroke-width="0.5"/><line x1="' + f2(rx + 218 * sc) + '" y1="' + (gy + 6) + '" x2="' + f2(rx + 218 * sc) + '" y2="' + (gy + 32) + '" stroke="#9CC3FF" stroke-width="0.5"/>';
    d += arrow(rx - 20, top + 60, rx - 20, top, '#9CC3FF', 0.7) + arrow(rx - 20, gy - 60, rx - 20, gy, '#9CC3FF', 0.7);
    SV(pf, svgWrap(A4W, A4H, d), 0, 0, 'Dimension lines');
    TX(pf, 'L', rx + 119 * sc, gy + 26, { size: 8, font: F.bold, color: '#9CC3FF', anchor: 'middle', vmid: true });
    TX(pf, 'H', rx - 28, (top + gy) / 2, { size: 8, font: F.bold, color: '#9CC3FF', anchor: 'end', vmid: true });
    TX(pf, 'Technical Report', 50, 60, { size: 8, font: F.bold, upper: true, ls: 18, color: '#9CC3FF' });
    TX(pf, TITLE, 50, 80, { size: 28, font: F.bold, w: 420, lh: 32, color: '#FFFFFF' });
    TX(pf, SUB, 50, 150, { size: 9.5, w: 360, lh: 13, color: '#C9DBF5' });
    const bx = A4W - 24 - 260, by = A4H - 24 - 110, bw = 260;
    R(pf, bx, by, bw, 110, '#0F2D5C', { stroke: '#FFFFFF', sw: 1, name: 'title block' });
    [['Title', 'Report title placeholder'], ['Team', '5709'], ['Document', 'Technical Report'], ['Sheet', '01 / 13'], ['Rev / Date', 'A · 2026']].forEach(function (r, i) {
      const y = by + i * 22;
      if (i) HL(pf, bx, y, bw, 0.5, '#FFFFFF');
      TX(pf, r[0], bx + 8, y + 11, { size: 5.5, upper: true, ls: 10, color: '#9CC3FF', vmid: true });
      TX(pf, r[1], bx + 78, y + 11, { size: 8, font: F.bold, color: '#FFFFFF', vmid: true });
    });
    VL(pf, bx + 70, by, 110, 0.5, '#FFFFFF');
    TX(pf, 'Problem statement: xTerra Robotics · Mid Prep', 50, A4H - 50, { size: 6.5, upper: true, ls: 8, color: '#9CC3FF' });
  }
});


// =====================================================================
// Research board + build + QA
// =====================================================================

function card(par, x, y, w, title, tag) {
  const f = G(par, 'Card · ' + title, x, y, w, 100, false);
  f.fills = [paint('#FFFFFF')]; f.cornerRadius = 14;
  f.strokes = [paint('#E3E3E3')]; f.strokeWeight = 1;
  if (tag) TX(f, tag, 28, 24, { size: 11, font: F.bold, upper: true, ls: 12, color: RED });
  TX(f, title, 28, tag ? 44 : 26, { size: 26, font: F.bold, color: '#111111' });
  return f;
}
function cardBody(f, y) { f.resize(f.width, y + 28); }
function para(par, str, x, y, w, o) { return TX(par, str, x, y, Object.assign({ size: 14, lh: 21, w: w, color: '#222222' }, o || {})); }
function bullets(par, items, x, y, w, o) {
  o = o || {};
  items.forEach(function (it) {
    E(par, x, y + 8, 6, 6, o.dot || RED);
    const t = para(par, it, x + 18, y, w - 18, o);
    y += t.height + (o.gap || 8);
  });
  return y;
}

function buildResearch(page) {
  const board = G(page, 'DESIGN RESEARCH BOARD', 0, 0, 3160, 4000, false);
  board.fills = [paint('#F5F4F2')];
  TX(board, 'Design Research', 80, 70, { size: 64, font: F.bold });
  TX(board, 'Report design templates for the xTerra Robotics problem statement  ·  ' + TEAM + '  ·  layout only, no report content', 84, 150, { size: 20, color: '#555555' });
  TX(board, 'Plugin v3  ·  Font: ' + F.note, 84, 182, { size: 16, font: F.bold, color: RED });
  let y0 = 250;
  let rowBottom = 0;
  function track(cc) { rowBottom = Math.max(rowBottom, cc.y + cc.height); }

  // --- brief
  let c = card(board, 80, y0, 720, 'The brief', '01 · Problem statement');
  let y = 92;
  let tb = para(c, 'Train a reinforcement-learning policy for high-speed, blind locomotion of DHAV-Hy, xTerra Robotics’ wheeled-legged quadruped. Inputs are joint states and IMU only (no LiDAR or camera); 50 Hz policy, 16-dim joint-position output (legs position-controlled, wheels velocity-controlled); Raspberry-Pi-class onboard compute.', 28, y, 664);
  y = tb.y + tb.height + 16;
  TX(c, 'Judged on', 28, y, { size: 13, font: F.bold, upper: true, ls: 8, color: '#777777' }); y += 26;
  y = bullets(c, ['Very high forward velocity — the main criterion', 'Low cost of transport (COT)', 'Velocity tracking for lateral and yaw motion', 'No falls; recovers from a 250 N, 0.1 s lateral push', 'No self-collisions; comfortable yaw at high speed', 'Carries ≥ 10 kg; CoM shifts ±7 cm (x, y), +14 cm (z)', 'Measures for sim-to-real transfer'], 28, y, 664, { size: 14, gap: 6 });
  y += 8;
  TX(c, 'Scoring', 28, y, { size: 13, font: F.bold, upper: true, ls: 8, color: '#777777' }); y += 28;
  [['Real run / 100 m dash', 60], ['Hidden sim evaluation', 25], ['Technical report', 10], ['Novelty presentation', 5]].forEach(function (s) {
    TX(c, s[0], 28, y, { size: 14 }); R(c, 260, y + 4, 380 * s[1] / 60, 12, s[0] === 'Technical report' ? RED : '#111111', { r: 6 });
    TX(c, s[1] + '%', 268 + 380 * s[1] / 60, y, { size: 14, font: F.bold }); y += 26;
  });
  cardBody(c, y); track(c);

  // --- company & brand
  c = card(board, 840, y0, 720, 'Company & brand', '02 · xTerra Robotics');
  y = 92;
  tb = para(c, 'Indian deep-tech startup founded in 2023, building autonomous legged robots and embodied AI; designs, manufactures and assembles in India. Products: SVAN M2 quadruped, DHAV industrial quadruped, and DHAV-Hy — the wheeled-legged variant (5 m/s, 10 kg payload; inspection, security and field use). The name reads as x (any variable) + Terra (terrain).', 28, y, 664);
  y = tb.y + tb.height + 16;
  TX(c, 'Tone', 28, y, { size: 13, font: F.bold, upper: true, ls: 8, color: '#777777' }); y += 26;
  y = bullets(c, ['Engineering-first and field-ready: plain claims, numbers, hardware', 'Self-reliance (“indigenous”, made in India) is central to the story', 'Confident, compact headlines; no decorative flourish'], 28, y, 664, { gap: 6 });
  y += 8;
  TX(c, 'PS visual language', 28, y, { size: 13, font: F.bold, upper: true, ls: 8, color: '#777777' }); y += 26;
  y = bullets(c, ['Cover: grid of red and black blocks split by red hairlines, robot photo across the cells', 'Bold grotesque type (Helvetica-like), black on white', 'Small offset red/black squares at page corners; red half-circles at page foot', 'Purple robot body; logo in purple and gold'], 28, y, 664, { gap: 6 });
  cardBody(c, y); track(c);

  // --- palette
  c = card(board, 1600, y0, 720, 'Palette', '03 · Sampled from the PS PDF');
  y = 96;
  const sw = [['#B30A0A', 'PS red', 'cover blocks, header, rules'], ['#000000', 'PS black', 'cover blocks, type'], ['#5A2CB3', 'xTerra purple', 'logo / robot body'], ['#50168F', 'Deep purple', 'logo shade'], ['#FFC355', 'xTerra gold', 'logo accent'], ['#635F5E', 'PS warm grey', 'body text'], ['#A09E99', 'PS light grey', 'secondary text'], ['#D9D9D9', 'Placeholder grey', 'text lines in templates']];
  sw.forEach(function (s, i) {
    const x = 28 + (i % 4) * 166, yy = y + Math.floor(i / 4) * 170;
    R(c, x, yy, 150, 96, s[0], { r: 10, stroke: '#E3E3E3', sw: 1 });
    TX(c, s[0], x, yy + 104, { size: 15, font: F.bold });
    TX(c, s[1], x, yy + 124, { size: 12, color: '#555555' });
    TX(c, s[2], x, yy + 140, { size: 10.5, color: '#888888', w: 150 });
  });
  y += 350;
  para(c, 'Hex values were read from rendered pixels of the PS cover (150 dpi) and logo. Body pages keep colour to one accent; full colour is reserved for covers.', 28, y, 664, { size: 13, color: '#555555' });
  cardBody(c, y + 50); track(c);

  // --- typography
  c = card(board, 2360, y0, 720, 'Typography', '04 · ' + F.fam);
  y = 96;
  [['Cover title', 30, F.bold, '26–34 / 1.1'], ['H1 section', 13, F.bold, '9.5–15 / 1.18'], ['H2 subsection', 9.5, F.bold, '8–10 / 1.2'], ['Body (placeholder lines)', 9, F.reg, '9 / 12.4–12.5'], ['Caption', 7.5, F.bold, '7.5 / 10'], ['Header · footer', 6.5, F.reg, '6.5–7, caps +8–14 %']].forEach(function (t) {
    TX(c, t[0], 28, y, { size: 12, color: '#777777' });
    TX(c, t[3], 692, y, { size: 12, color: '#777777', anchor: 'end' });
    const s = TX(c, 'DHAV-Hy 5709 Aa', 28, y + 18, { size: t[1] * 2, font: t[2], color: '#111111' });
    y += 18 + s.height + 16;
  });
  y = bullets(c, ['Column measure 241 pt ≈ 55–62 characters at 9 pt — inside the 45–75 comfort range', 'Leading ≈ 1.38 x body size for two-column reading', 'Captions in bold label + regular text; tables use 6.5 pt bold headers', 'One family throughout; weight and case create hierarchy'], 28, y, 664, { size: 13, gap: 5 });
  cardBody(c, y); track(c);

  // --- A4 grid
  y0 = rowBottom + 60; rowBottom = 0;
  c = card(board, 80, y0, 720, 'A4 page grid', '05 · Layout');
  const s = 0.72, gx = 40, gy = 100;
  const pg = G(c, 'A4 diagram', gx, gy, A4W * s, A4H * s, true); pg.fills = [paint('#FFFFFF')]; pg.strokes = [paint('#111111')]; pg.strokeWeight = 1;
  R(pg, 0, 0, A4W * s, 56 * s, RED, { op: 0.12 }); R(pg, 0, (A4H - 56) * s, A4W * s, 56 * s, RED, { op: 0.12 });
  R(pg, 48 * s, 56 * s, 241 * s, (A4H - 112) * s, '#1F5FBF', { op: 0.10 });
  R(pg, (48 + 241 + 17) * s, 56 * s, 241 * s, (A4H - 112) * s, '#1F5FBF', { op: 0.10 });
  R(pg, 48 * s, 56 * s, 499 * s, 130 * s, '#E39B12', { op: 0.22 });
  for (let k = 0; k < 40; k++) HL(pg, 48 * s, (200 + k * 12.5) * s, 499 * s, 0.3, '#1F5FBF', 0.35);
  TX(c, 'Header band (running head = section name)', gx + A4W * s + 20, gy + 10, { size: 12, color: RED, w: 230 });
  TX(c, 'Full-width slot 499 pt — wide figures and tables', gx + A4W * s + 20, gy + 80, { size: 12, color: '#B57400', w: 230 });
  TX(c, 'Two columns 241 pt · gutter 17 pt', gx + A4W * s + 20, gy + 200, { size: 12, color: '#1F5FBF', w: 230 });
  TX(c, 'Baseline 12.4–12.5 pt', gx + A4W * s + 20, gy + 250, { size: 12, color: '#1F5FBF', w: 230 });
  TX(c, 'Footer band (page number)', gx + A4W * s + 20, gy + A4H * s - 30, { size: 12, color: RED, w: 230 });
  y = gy + A4H * s + 20;
  y = bullets(c, ['A4 = 595 x 842 pt. Margins 56–86 pt top, 48–58 pt sides depending on direction.', 'Figures and tables snap to a column or the full width; never between.', 'Hairline rules 0.4–0.5 pt; heavier 0.8–1.2 pt only for table tops and section openers.'], 28, y, 664, { size: 13, gap: 5 });
  cardBody(c, y); track(c);

  // --- constraints
  c = card(board, 840, y0, 720, 'Constraints', '06 · From the guidelines');
  y = 92;
  [['Page limit', 'None given yet (asked on Discord, unanswered). Templates use 13 A4 pages.'], ['Style', 'Research-paper style; LaTeX not required. Include ablations and citations.'], ['Required content', 'Findings, experiments, ablations, training setup, timeline of progress (PS p.7).'], ['Weight', 'Technical report = 10 % of the final score.'], ['File naming', 'Submission zip: <teamcode>_<companyname>.zip, so ' + ZIPNAME + '. Policy: final.pt + deploy.yaml; logs folder (TensorBoard or PDF of curves).'], ['Anonymity', 'Hide personal information. Templates show only “' + TEAM + '” — no names, no institute, no logos other than the company context. Check PDF metadata before export.'], ['Deadline', 'Final submission date not yet announced (as of 30 Nov).']].forEach(function (r) {
    TX(c, r[0], 28, y, { size: 13, font: F.bold, upper: true, ls: 6, color: RED, w: 170 });
    const t = para(c, r[1], 210, y - 3, 482, { size: 14 });
    y += Math.max(t.height, 20) + 16;
  });
  cardBody(c, y); track(c);

  // --- outline
  c = card(board, 1600, y0, 1480, 'Report outline to pages', '07 · Section map');
  y = 96;
  const rows = [['01', 'Cover', '—']].concat([['02', 'Contents · list of figures · list of tables', '—']])
    .concat(OUTLINE.map(function (o, i) {
      const h = o.blocks.filter(function (b) { return b[0] === 'h1'; }).map(function (b) { return b[1] + ' ' + b[2]; }).join(' · ');
      const subs = o.blocks.filter(function (b) { return b[0] === 'h2'; }).map(function (b) { return b[1] + ' ' + b[2]; }).join(', ');
      const fl = o.blocks.filter(function (b) { return b[0] === 'fig' || b[0] === 'tab'; }).map(function (b) { return b[0] + ':' + b[1]; }).concat((o.wide || []).filter(function (b) { return b.type !== 'abstract'; }).map(function (b) { return 'wide ' + b.type + ':' + b.kind; }));
      return [pad2(i + 3), h + (subs ? '  —  ' + subs : ''), fl.join(', ') || '—'];
    })).concat([['13', 'References · Declarations (reproducibility, anonymity, AI use)', '—']]);
  TX(c, 'Page', 28, y, { size: 12, font: F.bold, color: '#777777' }); TX(c, 'Sections (from the PS report requirements)', 100, y, { size: 12, font: F.bold, color: '#777777' }); TX(c, 'Figures / tables', 1120, y, { size: 12, font: F.bold, color: '#777777' });
  y += 26;
  rows.forEach(function (r) {
    HL(c, 28, y - 6, 1424, 0.8, '#E3E3E3');
    TX(c, r[0], 28, y, { size: 14, font: F.bold, color: RED });
    const t = para(c, r[1], 100, y, 990, { size: 13, lh: 19 });
    para(c, r[2], 1120, y, 330, { size: 12, lh: 18, color: '#555555' });
    y += Math.max(t.height, 20) + 14;
  });
  cardBody(c, y); track(c);

  // --- directions
  y0 = rowBottom + 90;
  TX(board, 'Design directions', 80, y0, { size: 40, font: F.bold });
  THEMES.forEach(function (T, i) {
    const x = 80 + (i % 5) * 608, y1 = y0 + 70 + Math.floor(i / 5) * 400;
    const d = card(board, x, y1, 580, T.name, T.id);
    para(d, T.short, 28, 90, 524, { size: 14 });
    const chips = [T.c.ink, T.c.acc, T.P.acc2, T.P.acc3, T.c.bar, T.c.page || '#FFFFFF'];
    chips.forEach(function (h, k) { R(d, 28 + k * 62, 190, 54, 54, h, { r: 8, stroke: '#E3E3E3', sw: 1 }); TX(d, h.toUpperCase(), 28 + k * 62, 250, { size: 9, color: '#777777' }); });
    TX(d, 'Page “' + PREFIX + T.id + ' ' + T.name + '”', 28, 290, { size: 12, color: '#555555' });
    T._card = d;
    d.resize(580, 340);
  });
  return { board: board, qaY: y0 + 70 + 2 * 400 };
}

function makeComponents(compPage, T, i) {
  const hc = figma.createComponent();
  compPage.appendChild(hc);
  hc.name = T.id + ' / Header'; hc.resize(A4W, T.hh); hc.fills = []; hc.clipsContent = false;
  hc.x = 0; hc.y = i * 260;
  const sNode = T.header(hc, T);
  const sKey = hc.addComponentProperty('Section', 'TEXT', 'Section');
  sNode.name = 'Section name'; sNode.componentPropertyReferences = { characters: sKey };
  hc.description = T.name + ' running header. Edit the “Section” property on each page instance.';
  const fc = figma.createComponent();
  compPage.appendChild(fc);
  fc.name = T.id + ' / Footer'; fc.resize(A4W, T.fh); fc.fills = [];
  fc.x = A4W + 80; fc.y = i * 260;
  const pNode = T.footer(fc, T);
  const pKey = fc.addComponentProperty('Page', 'TEXT', pNode.characters);
  pNode.name = 'Page number'; pNode.componentPropertyReferences = { characters: pKey };
  fc.description = T.name + ' footer. Edit the “Page” property on each page instance.';
  TX(compPage, T.id + ' ' + T.name, -260, i * 260 + 10, { size: 18, font: F.bold });
  return { hc: hc, fc: fc, sKey: sKey, pKey: pKey };
}

function qaFrame(pf) {
  const out = { clipped: [], overlaps: 0, samples: [] };
  const fb = pf.absoluteBoundingBox;
  const texts = pf.findAllWithCriteria({ types: ['TEXT'] });
  const boxes = [];
  texts.forEach(function (t) {
    if (!t.visible) return;
    const b = t.absoluteBoundingBox; if (!b) return;
    if (b.x < fb.x - 1 || b.y < fb.y - 1 || b.x + b.width > fb.x + fb.width + 1 || b.y + b.height > fb.y + fb.height + 1) out.clipped.push(t.characters.slice(0, 30));
    boxes.push({ b: b, t: t.characters.slice(0, 24) });
  });
  for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
    const a = boxes[i].b, b = boxes[j].b;
    const ix = Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x), iy = Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y);
    if (ix > 1.5 && iy > 1.5) { out.overlaps++; if (out.samples.length < 3) out.samples.push('“' + boxes[i].t + '” overlaps “' + boxes[j].t + '”'); }
  }
  return out;
}

async function buildDesign(T, idx, compPage) {
  reseed(5709 + idx * 101);
  const page = figma.createPage();
  page.name = PREFIX + T.id + ' ' + T.name;
  const comps = makeComponents(compPage, T, idx);
  const ctx = { fig: 0, tab: 0, figs: [], tabs: [], secs: [], overflow: [] };
  TX(page, T.id + ' · ' + T.name, 0, -120, { size: 36, font: F.bold });
  TX(page, T.short + '   Font: ' + F.fam + '.   Header/footer: components “' + T.id + ' / Header” and “' + T.id + ' / Footer” on the Components page.', 0, -70, { size: 14, color: '#555555', w: 2400 });
  const frames = [];
  for (let i = 0; i < 13; i++) {
    const row = i < 7 ? 0 : 1, col = i < 7 ? i : i - 7;
    const f = figma.createFrame();
    page.appendChild(f);
    f.resize(A4W, A4H); f.x = col * (A4W + 48); f.y = row * (A4H + 110);
    f.fills = [paint(T.c.page || '#FFFFFF')]; f.clipsContent = true;
    const nm = i === 0 ? 'Cover' : (i === 1 ? 'Contents' : (i === 12 ? 'References & Declarations' : OUTLINE[i - 2].run));
    f.name = T.id + ' / ' + pad2(i + 1) + ' ' + nm;
    TX(page, pad2(i + 1) + '  ' + nm, f.x, f.y - 26, { size: 13, color: '#777777' });
    frames.push(f);
  }
  // cover
  T.cover(frames[0], T);
  // body pages first (to collect figure/table numbers for contents)
  for (let i = 2; i < 12; i++) {
    const pf = frames[i], spec = OUTLINE[i - 2];
    if (T.deco) T.deco(pf, T, i + 1);
    bodyPage(pf, T, spec, i + 1, ctx);
  }
  if (T.deco) T.deco(frames[12], T, 13);
  referencesPage(frames[12], T, 13, ctx);
  if (T.deco) T.deco(frames[1], T, 2);
  contentsPage(frames[1], T, ctx);
  // header + footer instances
  for (let i = 1; i < 13; i++) {
    const nm = i === 1 ? 'Contents' : (i === 12 ? 'References & Declarations' : OUTLINE[i - 2].run);
    const h = comps.hc.createInstance(); frames[i].appendChild(h); h.x = 0; h.y = 0;
    const p1 = {}; p1[comps.sKey] = nm; h.setProperties(p1);
    const f = comps.fc.createInstance(); frames[i].appendChild(f); f.x = 0; f.y = A4H - T.fh;
    const p2 = {}; p2[comps.pKey] = pfmt(T, i + 1); f.setProperties(p2);
  }
  // QA
  const qa = { pages: 13, clipped: [], overlaps: [], overflow: ctx.overflow, figs: ctx.fig, tabs: ctx.tab };
  frames.forEach(function (f, i) {
    const r = qaFrame(f);
    if (r.clipped.length) qa.clipped.push('p' + (i + 1) + ': ' + r.clipped.length + ' text layer(s) cross the page edge');
    if (r.overlaps) qa.overlaps.push('p' + (i + 1) + ': ' + r.overlaps + ' (' + r.samples.join('; ') + ')');
  });
  return qa;
}

function errorNote(board, where, e) {
  try {
    const msg = 'ERROR in ' + where + ': ' + String(e && e.message ? e.message : e) + (e && e.stack ? '  |  ' + String(e.stack).split('\n').slice(0, 3).join(' / ') : '');
    const y = board.height + 20;
    TX(board, msg, 80, y, { size: 18, font: F.bold, color: RED, w: 3000 });
    board.resize(board.width, y + 120);
  } catch (e2) { }
}

async function main() {
  await pickFonts();
  const research = figma.createPage();
  research.name = PREFIX + '00 Design Research';
  await figma.setCurrentPageAsync(research);
  const old = figma.root.children.filter(function (p) { return p !== research && p.name.indexOf(PREFIX) === 0; });
  old.forEach(function (p) { try { p.remove(); } catch (e) { } });
  const rb = buildResearch(research), board = rb.board;
  TX(board, 'Build started — if this line is the last thing on the board, the build stopped. Look for a red ERROR line below.', 84, 206, { size: 13, color: '#888888' });
  let compPage;
  try {
    compPage = figma.createPage();
    compPage.name = PREFIX + '01 Components (header + footer)';
    TX(compPage, 'Header and footer components — one pair per design. Each has a text property: Header: “Section”, Footer: “Page”.', -260, -80, { size: 20, font: F.bold });
  } catch (e) { errorNote(board, 'components page', e); figma.closePlugin('Error (components page): ' + e.message); return; }
  const report = [];
  for (let i = 0; i < THEMES.length; i++) {
    const T = THEMES[i];
    try {
      const qa = await buildDesign(T, i, compPage);
      report.push({ T: T, qa: qa });
    } catch (e) {
      report.push({ T: T, err: String(e && e.message || e) });
      errorNote(board, T.id + ' ' + T.name, e);
    }
  }
  try {
    const c = card(board, 80, rb.qaY, 3000, 'Build & QA report', '08 · Generated by the plugin');
    let y = 96;
    report.forEach(function (r) {
      TX(c, r.T.id + ' ' + r.T.name, 28, y, { size: 15, font: F.bold, w: 300 });
      let msg;
      if (r.err) msg = 'FAILED — ' + r.err;
      else {
        const q = r.qa;
        msg = '13 / 13 pages built · ' + q.figs + ' figures · ' + q.tabs + ' tables · overflow: ' + (q.overflow.length ? q.overflow.join('; ') : 'none') + ' · text past page edge: ' + (q.clipped.length ? q.clipped.join('; ') : 'none') + ' · overlapping text: ' + (q.overlaps.length ? q.overlaps.join('; ') : 'none');
      }
      const t = para(c, msg, 340, y, 2630, { size: 13, lh: 19, color: r.err ? RED : '#222222' });
      y += Math.max(t.height, 20) + 12;
      if (r.T._card) TX(r.T._card, r.err ? 'Build failed — see QA report' : 'Built: 13 pages', 400, 290, { size: 12, font: F.bold, color: r.err ? RED : '#1A7F37' });
    });
    cardBody(c, y);
    board.resize(3160, Math.max(board.height, rb.qaY + c.height + 80));
  } catch (e) { errorNote(board, 'QA report', e); }
  try { figma.viewport.scrollAndZoomIntoView([board]); } catch (e) { }
  const fails = report.filter(function (r) { return r.err; }).length;
  figma.closePlugin('v3: built research board + ' + (THEMES.length - fails) + ' / ' + THEMES.length + ' designs. Font: ' + F.fam + '. See “Build & QA report” on the research page.');
}

main().catch(function (e) {
  try { const p = figma.root.children.find(function (pg) { return pg.name === PREFIX + '00 Design Research'; }); const b = p && p.children.find(function (n) { return n.name === 'DESIGN RESEARCH BOARD'; }); if (b) errorNote(b, 'main', e); } catch (e2) { }
  figma.closePlugin('Error: ' + (e && e.message ? e.message : e));
});
