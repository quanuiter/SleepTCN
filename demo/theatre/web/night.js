/* One night, one time axis: EEG page, spectrogram, the expert's hypnogram and both models'.
   Three views answer three questions; moving between them only rearranges the same drawing. */
"use strict";
(function () {
  const { RATE, INK, PAGE, clamp, mix, ease, rgb, css, blend, shade, fit, text, signal } = Draw;
  const { t } = Words, $ = (id) => document.getElementById(id);
  const CODES = ["W", "N1", "N2", "N3", "REM"];
  const WIDTHS = ["82%", "90%", "100%", "125%", "88%"]; /* slower waves, wider word */
  const ORDER = [0, 4, 1, 2, 3], LEVEL = [0, 2, 3, 4, 1], EPOCH = 30, NONE = "#B9C1D6";
  const HOT = "#FF5430", CALM = "#8390B8", PALE = "#E3E9F5", SOFT = "#55608A", RULE = "#D6DDEC";
  const CHANNEL = { hot: rgb(HOT), calm: rgb(CALM), pale: rgb(PALE), page: rgb(PAGE), ink: rgb(INK), white: [255, 255, 255] };
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches, canvas = $("board");
  const SPEEDS = [[6, 30], [60, 180], [0, 600]]; /* seconds per second, page width in seconds */

  let night = null, models = [], labels = null, focus = 0, colors = [], tones = [], ids = {}, cum = [];
  let time = 0, playing = false, speed = 2, view = 0, waiting = false, dirty = true, last = 0, hover = null, find = 0, pair = null;
  const page = { from: 0, span: EPOCH }, cover = { v: 0, to: 0 }, slide = { from: null, t: 1 }, held = { at: -1e9, epoch: 0 };
  let heard = "vi", nights = [], opened = false, telling = false, rate = 0;
  let intro = -1, ignite = -1e9, flood = null, lay = null, spectrum = null;

  const vn = Words.number;
  const percent = (v) => v > 0 && v < 0.001 ? `<${vn(0.1, 1)}%` : v > 0.999 && v < 1 ? `>${vn(99.9, 1)}%` : vn(v * 100, 1) + "%";
  const full = (s) => s < 0 ? t("unscored") : CODES[s];
  const current = () => clamp(Math.floor(time / EPOCH + 1e-6), 0, night.count - 1);
  const wrong = (m, i) => !!labels && labels[i] >= 0 && models[m].stage[i] >= 0 && labels[i] !== models[m].stage[i];
  const tone = (s) => s < 0 ? rgb(NONE) : tones[s];
  const readable = (c) => c[0] * 0.3 + c[1] * 0.59 + c[2] * 0.11 < 118 ? "#FFFFFF" : INK;
  function clockAt(seconds) {
    const i = clamp(Math.floor(seconds / EPOCH), 0, night.count - 1);
    return (night.clock === null ? 0 : night.clock) + night.epochs[i] * EPOCH + (seconds - i * EPOCH);
  }
  function clockText(seconds, long) {
    const s = Math.floor(clockAt(seconds) + 1e-6), two = (v) => String(v).padStart(2, "0"), hours = Math.floor(s / 3600);
    return `${two(night.clock === null ? hours : hours % 24)}:${two(Math.floor(s / 60) % 60)}${long ? ":" + two(s % 60) : ""}`;
  }
  const duration = (epochs, long) => { const m = epochs / 2; return m >= 60 ? t("duration", Math.floor(m / 60), String(Math.floor(m % 60)).padStart(2, "0"), long) : t("duration", null, vn(m, m % 1 ? 1 : 0)); };

  /* ---------- Data from Streamlit ---------- */
  function reader(directory, bytes) {
    const copy = bytes.slice(), types = { float32: Float32Array, int32: Int32Array, int8: Int8Array, uint8: Uint8Array };
    return (name) => {
      const d = directory[name];
      return d ? new types[d.type](copy.buffer, copy.byteOffset + d.at, d.shape.reduce((a, b) => a * b, 1)) : null;
    };
  }
  const send = (type, body) => window.parent.postMessage({ isStreamlitMessage: true, type, ...body }, "*");
  /* Python keeps one answer: which night the browser holds, and what the viewer last chose. */
  const ask = (value) => send("streamlit:setComponentValue", { dataType: "json", value: { night: ids.night || null, at: Date.now(), ...value } });

  function receive(a) {
    if (!a.night) return;
    const fresh = a.night_id !== ids.night;
    if (fresh && !(a.night_bytes && a.night_bytes.length)) return ask({ night: null });
    if (a.lang !== heard) { heard = a.lang; if (a.lang !== Words.lang) speak(a.lang); }
    nights = a.nights || []; rate = a.rate; $("nights").hidden = true;
    if (fresh) loadNight(a);
    if (fresh || a.result_id !== ids.result) loadResult(a, fresh);
    if (a.focus !== ids.focus) { ids.focus = a.focus; setFocus(models.findIndex((m) => m.key === a.focus)); }
    if (a.traces && a.traces.length) {
      const id = [a.result_id, a.traces[0].position, a.traces.length].join();
      if (view === 2 && id !== ids.trace && a.traces[0].position === current()) {
        ids.trace = id; waiting = false; $("wait").hidden = true; $("heads").hidden = false;
        inside.load(a.traces, a.traces.map((t, i) => reader(t.directory, a["trace_bytes_" + i])), performance.now());
      }
    } else if (a.trace_error && view === 2) { waiting = false; $("wait").hidden = false; $("wait").textContent = t("traceError") + a.trace_error; }
    drawPicker(a);
    if (!opened) { opened = true; if (a.opening && labels && models.length) tell(0); }
    window.nightReady = true; dirty = true;
  }

  function loadNight(a) {
    const get = reader(a.night.directory, a.night_bytes);
    night = { count: a.night.count, clock: a.night.clock, signal: get("signal"), spectrum: get("spectrum"), hz: get("frequencies"), epochs: get("epochs"), name: a.record_name };
    ids = { night: a.night_id };
    const n = night.spectrum.length, sample = [];
    for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 60000))) sample.push(night.spectrum[i]);
    sample.sort((x, y) => x - y);
    night.low = Math.round(sample[Math.floor(sample.length * 0.03)]); night.high = Math.max(night.low + 1, Math.round(sample[Math.floor(sample.length * 0.995)]));
    /* One amplitude scale for the whole recording; samples beyond it are marked, never squeezed. */
    const size = [];
    for (let i = 0; i < night.signal.length; i += 7) size.push(Math.abs(night.signal[i]));
    size.sort((x, y) => x - y);
    const top = size[Math.floor((size.length - 1) * 0.999)];
    night.limit = [25, 50, 75, 100, 150, 200, 300, 400, 600, 800].find((v) => v >= top) || Math.ceil(top / 100) * 100 || 100;
    SPEEDS[2][0] = Math.max(60, night.count * EPOCH / 60); setSpeed(speed);
    time = 0; play(false); cover.v = cover.to = 0; spectrum = null; slide.t = 1; slide.from = null; flood = null;
    if (view === 2) showView(0);
    intro = calm ? -1 : performance.now();
  }

  /* Contiguous epochs that share the same value of key(i), skipping those where it is null. */
  function runs(key, make) {
    const out = [];
    for (let i = 0; i < night.count;) { const k = key(i); let j = i + 1; while (j < night.count && key(j) === k) j++; if (k !== null) out.push({ a: i, b: j, ...make(i) }); i = j; }
    return out;
  }
  function loadResult(a, fresh) {
    colors = a.stage_colors; tones = colors.map(rgb); labels = null;
    models = a.models.map((m, i) => {
      const get = reader(m.directory, a["result_bytes_" + i]); if (get("labels")) labels = get("labels");
      return { key: m.key, get name() { return t("models")[m.key]; }, get summary() { return t("summaries")[m.key]; }, agreement: m.agreement, stage: get("predicted"), odds: get("probabilities") };
    });
    ids.result = a.result_id; ids.trace = null;
    const segment = (stage) => runs((i) => stage[i] < 0 ? null : stage[i], (i) => ({ s: stage[i] }));
    models.forEach((m, k) => {
      m.runs = segment(m.stage); m.errors = runs((i) => wrong(k, i) ? labels[i] * 5 + m.stage[i] : null, (i) => ({ l: labels[i], p: m.stage[i] }));
      m.right = new Int32Array(night.count + 1); m.counts = [0, 0, 0, 0, 0]; const pairs = {};
      for (let i = 0; i < night.count; i++) {
        if (m.stage[i] >= 0) m.counts[m.stage[i]]++;
        m.right[i + 1] = m.right[i] + (labels && labels[i] >= 0 && labels[i] === m.stage[i] ? 1 : 0);
        if (wrong(k, i)) { const key = labels[i] * 5 + m.stage[i]; pairs[key] = (pairs[key] || 0) + 1; }
      }
      m.pairs = Object.entries(pairs).map(([key, count]) => ({ l: Math.floor(key / 5), p: key % 5, count })).sort((x, y) => y.count - x.count);
    });
    cum = new Int32Array(night.count + 1);
    for (let i = 0; i < night.count; i++) cum[i + 1] = cum[i] + (labels && labels[i] >= 0 ? 1 : 0);
    night.expert = labels ? segment(labels) : [];
    focus = clamp(focus, 0, models.length - 1); pair = null;
    if (fresh) {
      const asleep = Array.prototype.findIndex.call(models[focus].stage, (s) => s > 0);
      time = Math.max(0, asleep) * EPOCH; page.from = time; page.span = EPOCH;
    }
    if (!labels && view === 1) showView(0);
    buildStatic(); if (view === 2) requestTrace();
  }

  /* ---------- Views ---------- */
  function rearrange() { if (lay && !calm) { slide.from = lay; slide.t = 0; } dirty = true; }
  function setFocus(k) { if (k < 0 || k >= models.length || k === focus) return; focus = k; pair = null; rearrange(); buildStatic(); }
  function showView(v) {
    if (v === view && ids.shown === v) return;
    const was = view; view = v; ids.shown = v; rearrange();
    if (v === 1 && was !== 1) ignite = calm ? -1e9 : performance.now() + 500;
    $("inside").hidden = v !== 2;
    if (v === 2) { play(false); time = current() * EPOCH; reveal(); requestTrace(); } else { inside.clear(); waiting = false; }
    buildStatic();
  }
  function reveal() { cover.to = 0; }
  function play(on) {
    if (on && night) {
      if (view === 2) showView(ids.back || 0);
      if (time >= night.count * EPOCH - 0.02) time = 0;
      cover.to = 1; intro = -1; ignite = -1e9;
    }
    playing = on; $("play").lastChild.textContent = t(on ? "pause" : "play"); $("play").classList.toggle("on", on); dirty = true;
  }
  function seek(epoch) { time = clamp(epoch, 0, night.count - 1) * EPOCH; held.at = -1e9; reveal(); dirty = true; if (view === 2) requestTrace(); }

  /* Which epochs the "previous / next" buttons walk through. */
  function finds() {
    if (view !== 1) return null;
    const list = [[t("disagree"), (i) => models.length > 1 && models[0].stage[i] !== models[1].stage[i]]];
    models.forEach((m, k) => list.splice(k, 0, [t("errors", m.name), (i) => wrong(k, i) && (!pair || k !== focus || (labels[i] === pair.l && m.stage[i] === pair.p))]));
    return models.length > 1 ? list : list.slice(0, 1);
  }
  function walk(way) {
    const list = finds(), test = list ? list[Math.min(find, list.length - 1)][1] : () => true;
    if (playing) play(false);
    for (let i = current() + way; i >= 0 && i < night.count; i += way) if (test(i)) return seek(i);
  }
  function choosePair(k, p) {
    if (playing) play(false);
    const same = pair && focus === k && pair.l === p.l && pair.p === p.p;
    if (focus !== k) { focus = k; rearrange(); }
    pair = same ? null : { l: p.l, p: p.p }; find = k;
    if (pair) { const hit = (i) => labels[i] === p.l && models[k].stage[i] === p.p; let i = current(); if (!hit(i)) { for (let d = 1; d < night.count; d++) { if (i + d < night.count && hit(i + d)) { i += d; break; } if (i - d >= 0 && hit(i - d)) { i -= d; break; } } seek(i); } }
    buildStatic();
  }

  const inside = Inside.create($("layers"), $("heads"), {
    full, codes: CODES, order: ORDER, percent,
    get colors() { return colors; }, model: (i) => models[i], label: (i) => labels ? labels[i] : -1, changed: () => { dirty = true; },
    raw: (i) => night.signal.subarray(i * 3000, i * 3000 + 3000),
    ribbon(c, m, x, y, w, h, first, count) { for (let i = 0; i < count; i++) { c.fillStyle = css(tone(models[m].stage[first + i])); c.fillRect(x + w * i / count, y, w / count + 0.6, h); } },
  });
  function requestTrace() {
    waiting = true; ids.trace = null; inside.clear(); $("heads").hidden = true;
    $("wait").hidden = false; $("wait").textContent = t("running", clockText(current() * EPOCH, true));
    clearTimeout(requestTrace.timer);
    requestTrace.timer = setTimeout(() => ask({ inspect: current() }), 220);
  }

  /* ---------- Layout ---------- */
  function gutters(w) { return { left: Math.round(clamp(w * 0.175, 120, 340)), right: Math.round(clamp(w * 0.155, 60, 300)) }; }
  /* Every number here is eased when the view changes. */
  function target(h) {
    const many = models.length, axis = 26, out = { rows: [] };
    if (view === 2) {
      const each = clamp(h * 0.032, 15, 24), gap = 6, count = many + (labels ? 1 : 0), top = h - axis - count * (each + gap) - 4;
      Object.assign(out, { panel: 0, wedge: 0, st: top - 30, sh: 0, drain: 0, flat: 1, odds: 0, oddsH: 0, inside: top - 14, focusOnly: 0 });
      out.expert = [top, each, labels ? 1 : 0];
      for (let k = 0; k < many; k++) out.rows.push([top + (k + (labels ? 1 : 0)) * (each + gap), each, 1]);
    } else if (view === 1) {
      const panel = h * 0.27, wedge = h * 0.036, sh = h * 0.115, gap = clamp(h * 0.024, 9, 20), st = panel + wedge, first = st + sh + gap, each = (h - axis - first - gap * many) / (many + 1);
      Object.assign(out, { panel, wedge, st, sh, drain: 1, flat: 0, odds: 0, oddsH: 0, inside: 0, focusOnly: 0 });
      out.expert = [first, each, 1];
      for (let k = 0; k < many; k++) out.rows.push([first + (k + 1) * (each + gap), each, 1]);
    } else {
      const panel = h * 0.355, wedge = h * 0.045, sh = h * 0.215, gap = clamp(h * 0.026, 10, 22), st = panel + wedge, first = st + sh + gap, oddsH = h * 0.055, each = h - axis - first - oddsH - 14;
      Object.assign(out, { panel, wedge, st, sh, drain: 0, flat: 0, odds: 1, oddsH, inside: 0, focusOnly: 1 });
      out.expert = [first, each * 0.5, 0];
      for (let k = 0; k < many; k++) out.rows.push([k === focus ? first : k < focus ? first - each * 0.4 : first + each * 0.8, k === focus ? each : each * 0.5, k === focus ? 1 : 0]);
    }
    return out;
  }
  function between(a, b, t) {
    if (typeof b === "number") return mix(a, b, t);
    if (Array.isArray(b)) return b.map((v, i) => a[i] === undefined ? v : between(a[i], v, t));
    const out = {}; for (const k in b) out[k] = between(a[k], b[k], t); return out;
  }

  /* ---------- Drawing ---------- */
  /* Mean dB of the epochs under each screen column; no other smoothing along time. */
  function buildSpectrum(columns) {
    const bins = night.hz.length, image = document.createElement("canvas"); image.width = columns; image.height = bins; image.key = columns;
    const c = image.getContext("2d"), data = c.createImageData(columns, bins);
    for (let x = 0; x < columns; x++) {
      const a = Math.floor(x / columns * night.count), b = Math.max(a + 1, Math.floor((x + 1) / columns * night.count));
      for (let j = 0; j < bins; j++) {
        let sum = 0; for (let i = a; i < b; i++) sum += night.spectrum[i * bins + j];
        const t = shade((sum / (b - a) - night.low) / (night.high - night.low)), at = ((bins - 1 - j) * columns + x) * 4;
        for (let k = 0; k < 3; k++) data.data[at + k] = t[k]; data.data[at + 3] = 255;
      }
    }
    c.putImageData(data, 0, 0); return image;
  }

  function draw(now) {
    const { context: c, w, h } = fit(canvas), g = gutters(w), plot = w - g.left - g.right, n = night.count, end = n * EPOCH;
    const goal = target(h); lay = slide.from && slide.t < 1 ? between(slide.from, goal, ease(slide.t)) : goal;
    const L = lay, x = (epoch) => g.left + plot * epoch / n, ratio = canvas.width / w;
    c.clearRect(0, 0, w, h); c.fillStyle = PAGE; c.fillRect(0, 0, w, h);
    const introAt = intro < 0 ? 1 : clamp((now - intro) / 3000, 0, 1), sweep = ease(introAt) * n;
    const shown = introAt < 1 ? sweep : cover.v > 0.001 ? mix(n, time / EPOCH, ease(cover.v)) : n;

    /* The EEG page. Its ground is the predicted stage; when comparing, only disagreement keeps a colour. */
    const seen = held.epoch, stageNow = models[focus].stage[seen], aim = tone(stageNow);
    if (!flood) flood = aim.slice();
    const ground = (i) => blend(tone(models[focus].stage[i]), wrong(focus, i) ? CHANNEL.hot : CHANNEL.pale, L.drain);
    if (L.panel > 2) {
      const base = blend(flood, CHANNEL.page, L.drain); c.fillStyle = css(base); c.fillRect(0, 0, w, L.panel);
      drawPage(c, g.left, plot, L.panel, ground, playing ? time : end, L);
      if (L.drain < 0.5) $("now").style.color = $("odds").style.color = readable(flood);
    }
    /* The page sits here in the night: straight lines from its edges to its place on the time axis. */
    if (L.wedge > 1) {
      const a = clamp(x(page.from / EPOCH), g.left, g.left + plot), b = clamp(x((page.from + page.span) / EPOCH), g.left, g.left + plot);
      c.fillStyle = css(blend(ground(current()), CHANNEL.page, 0.45)); c.beginPath(); c.moveTo(g.left, L.panel); c.lineTo(g.left + plot, L.panel); c.lineTo(Math.max(b, a + 1.5), L.st); c.lineTo(a, L.st); c.fill();
    }
    if (L.sh > 4) {
      const columns = Math.round(plot * ratio); if (!spectrum || spectrum.key !== columns) spectrum = buildSpectrum(columns);
      c.imageSmoothingEnabled = true; c.drawImage(spectrum, g.left, L.st, plot, L.sh); frequencies(c, g, plot, L);
    }

    /* Hypnograms. */
    const level = (row, s) => { const size = row[1] / 5; return { y: mix(row[0] + (LEVEL[s] + 0.2) * size, row[0], L.flat), h: mix(size * 0.6, row[1], L.flat) }; };
    const rowFrame = (row) => {
      if (row[2] < 0.01 || L.flat > 0.98) return;
      c.globalAlpha = row[2] * (1 - L.flat); c.strokeStyle = RULE; c.lineWidth = 1; c.beginPath();
      const size = row[1] / 5, letter = clamp(size * 0.72, 9, 17);
      for (const s of ORDER) { const y = Math.round(row[0] + (LEVEL[s] + 0.5) * size) + 0.5; c.moveTo(g.left, y); c.lineTo(g.left + plot, y); }
      c.stroke();
      if (size > 9) for (const s of ORDER) text(c, CODES[s], g.left - 10, row[0] + (LEVEL[s] + 0.5) * size + letter * 0.35, { size: letter, weight: 620, align: "right", color: SOFT });
      c.globalAlpha = 1;
    };
    const steps = (row, list, quiet) => {
      if (row[2] < 0.01) return;
      const inks = tones.map((t) => css(blend(t, quiet, L.drain)));
      c.globalAlpha = row[2]; let before = null;
      if (L.flat < 0.98) {
        c.strokeStyle = css(blend(rgb("#8D98BD"), quiet, L.drain * 0.6), 1 - L.flat); c.lineWidth = 1.1; c.beginPath();
        for (const r of list) { if (r.a >= shown) break; if (before && before.b === r.a) { const a = level(row, before.s), b = level(row, r.s); c.moveTo(x(r.a), a.y + a.h / 2); c.lineTo(x(r.a), b.y + b.h / 2); } before = r; }
        c.stroke();
      }
      for (const r of list) { if (r.a >= shown) break; const p = level(row, r.s), to = Math.min(r.b, shown); c.fillStyle = inks[r.s]; c.fillRect(x(r.a), p.y, Math.max(1.2, x(to) - x(r.a)), p.h); }
      c.globalAlpha = 1;
    };
    if (labels) { rowFrame(L.expert); steps(L.expert, night.expert, CHANNEL.ink); }
    let glowing = false;
    models.forEach((m, k) => {
      const row = L.rows[k]; rowFrame(row); steps(row, m.runs, CHANNEL.calm);
      if (L.drain < 0.02 || row[2] < 0.02) return;
      /* Disagreements: from the expert's level (ink) to the model's level (bright). They light as the front passes. */
      const front = clamp((now - ignite) / 1700, 0, 1) * n;
      for (const e of m.errors) {
        if (e.a >= shown) break;
        if (e.a > front) break;
        const at = x(e.a), wide = Math.max(1.6, x(Math.min(e.b, shown)) - at), p = level(row, e.p), l = level(row, e.l), off = pair && k === focus && (pair.l !== e.l || pair.p !== e.p) ? 0.16 : 1;
        const age = playing ? (time / EPOCH - e.b) * EPOCH / SPEEDS[speed][0] / 0.7 : front < n ? (front - e.a) / n * 1.7 / 0.6 : 1;
        c.globalAlpha = L.drain * row[2] * off;
        if (age < 1) { glowing = true; const q = 1 - Math.max(0, age); c.fillStyle = `rgba(255,84,48,${0.45 * q})`; c.fillRect(at - 5 * q, row[0] - 3, wide + 10 * q, row[1] + 6); }
        c.fillStyle = "rgba(255,84,48,.42)"; const y0 = Math.min(p.y, l.y) + p.h / 2, y1 = Math.max(p.y, l.y) + p.h / 2; c.fillRect(at, y0, wide, y1 - y0);
        c.fillStyle = INK; c.fillRect(at, l.y + l.h / 2 - 1, wide, 2); c.fillStyle = HOT; c.fillRect(at, p.y - 0.5, wide, p.h + 1);
      }
      c.globalAlpha = 1;
    });
    if (front(now) < 1) glowing = true;

    if (L.odds > 0.02) drawOdds(c, g, plot, h, L, x, shown, ratio);
    rowTitles(c, L, g, w);
    /* Time axis. */
    let hour = Math.ceil(clockAt(0) / 3600 - 1e-6);
    for (let i = 0; i < n; i++) if (clockAt(i * EPOCH) >= hour * 3600) { text(c, night.clock === null ? t("hour", hour) : `${hour % 24}:00`, x(i), h - 8, { size: 13.5, align: "center", color: SOFT }); hour = Math.floor(clockAt(i * EPOCH) / 3600) + 1; }
    /* Playhead. */
    const at = introAt < 1 ? x(sweep) : x(time / EPOCH + (playing ? 0 : 0.5)), up = L.sh > 4 ? L.st : (labels ? L.expert[0] : L.rows[0][0]) - 6;
    c.fillStyle = INK; c.fillRect(at - 1, up, 2, h - 24 - up);
    c.beginPath(); c.moveTo(at - 6, h - 20); c.lineTo(at + 6, h - 20); c.lineTo(at, h - 27); c.fill();

    place($("score-expert"), labels ? L.expert : null); models.forEach((_, k) => place($("score-" + k), L.rows[k]));
    const box = $("inside"); if (view === 2) box.style.height = Math.max(0, L.inside) + "px";
    return glowing;
  }
  const front = (now) => clamp((now - ignite) / 1700, 0, 1);
  function place(e, row) { if (!row) return; e.style.top = row[0] + "px"; e.style.height = row[1] + "px"; e.querySelectorAll("button").forEach((b, i) => { b.hidden = 38 + (i + 1) * 23 > row[1] + 6; }); e.classList.toggle("off", view !== 1 || slide.t < 0.75); }

  function drawPage(c, left, plot, h, ground, limit, L) {
    const x = (s) => left + (s - page.from) / page.span * plot, per = plot / page.span, end = night.count * EPOCH, wide = per * EPOCH;
    const top = 30, foot = h - 8, mid = (top + foot) / 2, y = (v) => mid - v / night.limit * (foot - top) / 2;
    c.save(); c.beginPath(); c.rect(left, 0, plot, h); c.clip();
    c.fillStyle = css(blend(flood, CHANNEL.page, L.drain)); c.fillRect(left, 0, plot, h);
    const first = clamp(Math.floor(page.from / EPOCH), 0, night.count - 1), final = clamp(Math.ceil((page.from + page.span) / EPOCH), 1, night.count);
    for (let i = first; i < final; i++) {
      if (i * EPOCH > limit) break;
      const back = ground(i), ink = readable(back), a = x(i * EPOCH), b = Math.min(x((i + 1) * EPOCH), x(limit)), s = models[focus].stage[i];
      c.fillStyle = css(back); c.fillRect(a, 0, b - a + 0.6, h);
      const line = ink === INK ? "rgba(18,26,58,.13)" : "rgba(255,255,255,.17)";
      if (wide > 260) { c.fillStyle = line; for (let k = 1; k < 30; k++) if (i * EPOCH + k <= limit) c.fillRect(Math.round(x(i * EPOCH + k)), top - 4, k % 5 ? 1 : 2, h); }
      else { c.fillStyle = line; c.fillRect(Math.round(a), 0, 1, h); }
      if (wide > 30) text(c, s < 0 ? "–" : CODES[s], a + 8, 19, { size: wide > 60 ? 14.5 : 12, weight: 700, color: ink });
      if (wide > 260) {
        const note = L.drain > 0.5 && wrong(focus, i) ? t("note", models[focus].name, full(s), full(labels[i])) : clockText(i * EPOCH, true);
        text(c, note, a + 48, 19, { size: 14.5, weight: 560, color: ink });
        const free = a + 48 + c.measureText(note).width + 36;
        if (wide > 700) for (let k = 5; k < 30; k += 5) if (x(i * EPOCH + k) > free) text(c, `${k} s`, x(i * EPOCH + k), 19, { size: 13, align: "center", color: ink });
      }
      signal(c, night.signal, Math.max(i * 3000, page.from * RATE - 40), Math.min((i + 1) * 3000 + 1, limit * RATE, (page.from + page.span) * RATE + 40), (v) => x(v / RATE), y, ink, wide > 500 ? 1.5 : wide > 120 ? 1.1 : 0.9);
      /* Samples off the scale get a mark at the edge instead of being bent to fit. */
      c.fillStyle = ink;
      for (let v = i * 3000, stop = Math.min((i + 1) * 3000, limit * RATE), jump = Math.max(1, Math.floor(RATE / per / 2)); v < stop; v += jump) { const u = night.signal[v]; if (Math.abs(u) > night.limit) c.fillRect(x(v / RATE) - 1, u > 0 ? top - 5 : h - 5, 2, 5); }
    }
    const value = night.limit >= 100 ? 50 : 25, bar = value / night.limit * (foot - top) / 2, back = ground(clamp(Math.floor(page.from / EPOCH + 0.05), 0, night.count - 1)), ink = readable(back);
    c.fillStyle = css(back, 0.88); c.fillRect(left + 6, h - bar - 14, 66, bar + 11); c.fillStyle = ink; c.fillRect(left + 12, h - 9 - bar, 2.5, bar);
    text(c, `${value} µV`, left + 21, h - 9 - bar / 2 + 5, { size: 13.5, weight: 640, color: ink });
    if (hover && !playing && view !== 2 && hover.y < h && hover.x > left && hover.x < left + plot) {
      const v = Math.round((page.from + (hover.x - left) / plot * page.span) * RATE);
      if (v >= 0 && v < night.signal.length && page.span < 60) {
        const tint = readable(ground(Math.floor(v / 3000))); c.fillStyle = tint; c.fillRect(x(v / RATE) - 0.75, top, 1.5, h - top); c.beginPath(); c.arc(x(v / RATE), y(night.signal[v]), 4.5, 0, 7); c.fill();
        tip(hover.px, hover.py - 42, `${vn(night.signal[v], 1)} µV, t = ${vn((v % 3000) / RATE, 2)} s`);
      }
    }
    c.restore();
  }

  function frequencies(c, g, plot, L) {
    const bins = night.hz.length, root = Math.sqrt, y = (hz) => L.st + L.sh * (1 - (root(hz) - root(night.hz[0])) / (root(night.hz[bins - 1]) - root(night.hz[0])));
    const big = L.sh > 105, size = big ? 14 : 12;
    if (big && g.left > 255) for (const [name, a, b] of [["Delta", 0.5, 4], ["Theta", 4, 8], ["Alpha", 8, 12], ["Sigma", 12, 16], ["Beta", 16, 30]]) {
      text(c, name, g.left - 58, (y(a) + y(b)) / 2 + 5, { size, align: "right", weight: 560 });
    }
    for (const hz of big ? [4, 8, 12, 16, 30] : [4, 12, 30]) { const at = y(hz); c.fillStyle = "#8D98BD"; c.fillRect(g.left - 6, at - 0.5, 5, 1); text(c, `${hz} Hz`, g.left - 10, at + (hz === 30 ? 10 : 4.5), { size: size - 1, align: "right", color: SOFT }); }
    c.strokeStyle = "#B4BEDA"; c.lineWidth = 1; c.strokeRect(g.left + 0.5, L.st + 0.5, plot - 1, L.sh - 1);
    if (big && g.right > 170) {
      const a = g.left + plot + 18, wide = Math.min(150, g.right - 50), top = L.st + 26;
      text(c, t("power"), a, L.st + 14, { size: 14, weight: 620 });
      for (let i = 0; i < wide; i++) { c.fillStyle = css(shade(i / wide)); c.fillRect(a + i, top, 1.2, 12); }
      c.strokeRect(a - 0.5, top - 0.5, wide + 1, 13);
      text(c, `${vn(night.low, 0)}`.replace("-", "−"), a, top + 29, { size: 13, color: SOFT }); text(c, `${vn(night.high, 0)} dB`, a + wide, top + 29, { size: 13, align: "right", color: SOFT });
    }
  }
  function drawOdds(c, g, plot, h, L, x, shown, ratio) {
    const m = models[focus], top = h - 26 - L.oddsH - 2, columns = Math.round(plot * ratio); c.globalAlpha = L.odds;
    /* All five probabilities, averaged where several epochs share a pixel. */
    if (!m.band || m.band.width !== columns) {
      m.band = document.createElement("canvas"); m.band.width = columns; m.band.height = 60; const b = m.band.getContext("2d");
      for (let p = 0; p < columns; p++) {
        const a = Math.floor(p / columns * night.count), z = Math.max(a + 1, Math.floor((p + 1) / columns * night.count)), mean = [0, 0, 0, 0, 0]; let used = 0, yy = 0;
        for (let i = a; i < z; i++) if (m.stage[i] >= 0) { used++; for (let s = 0; s < 5; s++) mean[s] += m.odds[i * 5 + s]; }
        if (used) for (const s of ORDER) { const hh = mean[s] / used * 60; b.fillStyle = colors[s]; b.fillRect(p, yy, 1, hh); yy += hh; }
      }
    }
    const wide = (x(shown) - g.left) / plot; if (wide > 0) c.drawImage(m.band, 0, 0, columns * wide, 60, g.left, top, plot * wide, L.oddsH);
    text(c, t("probability"), g.left - 10, top + L.oddsH / 2 + 5, { size: 13.5, align: "right", color: SOFT });
    /* Time in each stage, up to the playhead while the night is being drawn. */
    const row = L.rows[focus], size = row[1] / 5, stop = Math.min(night.count, Math.floor(shown)), counts = stop >= night.count ? m.counts : [0, 0, 0, 0, 0];
    if (stop < night.count) for (let i = 0; i < stop; i++) if (m.stage[i] >= 0) counts[m.stage[i]]++;
    const total = counts.reduce((a, b) => a + b, 0), letter = clamp(size * 0.6, 12, 19), a = g.left + plot + 18;
    if (g.right > 170) ORDER.forEach((s) => {
      const y = row[0] + (LEVEL[s] + 0.5) * size + letter * 0.35; text(c, duration(counts[s]), a, y, { size: letter, weight: 660 });
      text(c, total ? vn(counts[s] / total * 100, 1) + "%" : "0%", a + g.right - 46, y, { size: letter, color: SOFT, align: "right" });
    });
    c.globalAlpha = 1;
  }
  function rowTitles(c, L, g, w) {
    const put = (row, name, on, note) => {
      if (row[2] < 0.02 || g.left < 170) return; c.globalAlpha = row[2];
      const size = mix(clamp(g.left * 0.075, 16, 24), 14, L.flat), y = mix(row[0] + size * 0.95, row[0] + row[1] / 2 + 5, L.flat);
      text(c, name, 28, y, { size, weight: on ? 720 : 560 });
      if (note && L.flat < 0.5 && row[1] > 62) { c.globalAlpha = row[2] * (1 - L.flat * 2); note.split(", ").forEach((v, i) => { if (row[1] > 62 + i * 18) text(c, v, 28, y + 20 + i * 18, { size: 14, color: SOFT }); }); }
      c.globalAlpha = 1;
    };
    if (labels) put(L.expert, t("expert"), true, t("expertNote"));
    models.forEach((m, k) => put(L.rows[k], m.name, k === focus, m.summary));
    if (L.sh > 60 && g.left > 170) { text(c, t("spectrogram"), 28, L.st + 17, { size: clamp(g.left * 0.075, 16, 24), weight: 720 }); if (L.sh > 70) text(c, t("spectrogramNote"), 28, L.st + 38, { size: 14, color: SOFT }); }
  }
  function tip(x, y, value) {
    const e = $("tip"); e.hidden = !value; if (!value) return;
    e.textContent = value; e.style.left = clamp(x + 12, 4, innerWidth - e.offsetWidth - 4) + "px"; e.style.top = Math.max(4, y) + "px";
  }

  /* ---------- Words and numbers around the drawing ---------- */
  const make = (tag, value, name) => { const e = document.createElement(tag); if (value !== undefined) e.textContent = value; if (name) e.className = name; return e; };
  const pairText = (p, count) => t("pair", CODES[p.l], CODES[p.p], count, gutters(canvas.clientWidth).right < 225);
  function buildStatic() {
    if (!models.length) return;
    if ($("tabs").lang !== Words.lang) $("tabs").replaceChildren(...t("tabs").map((name, i) => {
      const b = make("button"); b.type = "button"; b.setAttribute("role", "tab"); b.append(make("span", name), document.createElement("canvas"));
      b.addEventListener("click", () => { if (view !== 2) ids.back = view; showView(i); }); return b;
    })); $("tabs").lang = Words.lang;
    [...$("tabs").children].forEach((b, i) => { b.setAttribute("aria-selected", i === view); b.disabled = i === 1 && !labels; b.title = b.disabled ? t("needLabels") : ""; });
    choices($("models"), models.map((m) => [m.name, m.summary]), focus, (i) => { const other = i !== focus; setFocus(i); find = i; buildStatic(); if (other) ask({ model: models[i].key }); });
    drawTabs();
    const list = finds();
    $("finds").hidden = !list; find = list ? Math.min(find, list.length - 1) : 0;
    choices($("finds"), (list || []).map(([name]) => [name]), find, (i) => { find = i; pair = null; if (i < models.length && i !== focus) { focus = i; rearrange(); } buildStatic(); });
    [$("now"), $("odds")].forEach((e) => e.classList.toggle("off", view !== 0)); [$("verdict"), $("pair")].forEach((e) => e.classList.toggle("off", view !== 1));
    $("score-1").hidden = models.length < 2; $("score-expert").hidden = !labels;
    if (labels) {
      const key = (name, kind) => { const p = make("p", undefined, "key " + kind); p.append(make("i"), name); return p; };
      $("score-expert").replaceChildren(key(t("keyWrong"), ""), key(t("keyLevel"), "level"), make("p", t("caution")));
    }
    models.forEach((m, k) => {
      if (!labels) return;
      const line = make("p"); line.append(make("strong", "", "rate"), make("span", "", "until"));
      $("score-" + k).replaceChildren(line, ...m.pairs.slice(0, 3).map((p) => {
        const b = make("button", pairText(p, p.count)); b.pair = p; b.type = "button"; b.setAttribute("aria-pressed", !!pair && focus === k && pair.l === p.l && pair.p === p.p);
        b.title = t("pairTitle", m.name, full(p.l), full(p.p)); b.addEventListener("click", () => choosePair(k, p)); return b;
      }));
    });
    $("odds").replaceChildren(...ORDER.flatMap((s) => {
      const bar = make("span", undefined, "bar"), fill = make("i"); bar.append(fill); fill.dataset.s = s;
      const name = make("span", CODES[s]), value = make("span", "", "value"); name.dataset.s = value.dataset.s = s; return [name, bar, value];
    }));
    drawWords.key = null; dirty = true;
  }
  function setSpeed(i) { speed = i; choices($("speeds"), SPEEDS.map(([v]) => [`${Math.round(v)}×`, t("speed", Math.round(v))]), i, setSpeed); dirty = true; }
  /* A switch keeps its buttons so that the block can slide from one to the other. */
  function choices(box, items, chosen, pick) {
    const id = items.map((v) => v[0]).join("|");
    if (box.dataset.id !== id) {
      box.dataset.id = id; box.replaceChildren(...items.map(([name, title], i) => { const b = make("button", name); b.type = "button"; if (title) b.title = title; b.addEventListener("click", () => box.pick(i)); return b; }));
    }
    box.pick = pick; box.chosen = chosen; [...box.children].forEach((b, i) => b.setAttribute("aria-pressed", i === chosen)); slideBlock(box);
  }
  function slideBlock(box) { const b = box.children[box.chosen]; if (b && b.offsetWidth) { box.style.setProperty("--x", b.offsetLeft + "px"); box.style.setProperty("--w", b.offsetWidth + "px"); } }
  /* Under each tab: the night's stages, the night's disagreements, the five probabilities of this epoch. */
  function ribbon(canvas, n, paint) {
    const { context: c, w, h } = fit(canvas); c.clearRect(0, 0, w, h); if (!w) return;
    for (let i = 0; i < n;) { const tint = paint(i); let j = i + 1; while (j < n && paint(j) === tint) j++; if (tint) { c.fillStyle = tint; c.fillRect(w * i / n, 0, Math.max(w * (j - i) / n, 0.8) + 0.2, h); } i = j; }
  }
  function drawTabs() {
    if (!night || !models.length) return; const m = models[focus], at = [...$("tabs").querySelectorAll("canvas")]; if (at.length < 3) return;
    ribbon(at[0], night.count, (i) => m.stage[i] < 0 ? NONE : colors[m.stage[i]]);
    ribbon(at[1], night.count, () => "#C3CCE2"); const { context: c, w, h } = fit(at[1]); c.fillStyle = HOT; for (const e of m.errors) c.fillRect(w * e.a / night.count, 0, Math.max(1, w * (e.b - e.a) / night.count), h);
    drawOddsTab(at[2]);
  }
  function drawOddsTab(canvas) {
    const m = models[focus], i = held.epoch, { context: c, w, h } = fit(canvas); let x = 0; c.clearRect(0, 0, w, h);
    if (m.stage[i] >= 0) for (const s of ORDER) { const v = m.odds[i * 5 + s] * w; c.fillStyle = colors[s]; c.fillRect(x, 0, v + 0.3, h); x += v; }
  }
  function drawPicker(a) {
    const mine = nights.find((v) => v.key === a.record_name), span = duration(night.count, true);
    $("picker-name").textContent = mine ? t("recording", mine.key) : t("uploaded"); $("picker-note").textContent = `${night.clock === null ? "" : clockText(0) + ", "}${span}`;
    const stage = labels || models[focus].stage; ribbon($("picker").querySelector("canvas"), night.count, (i) => stage[i] < 0 ? NONE : colors[stage[i]]);
  }
  /* The nights are told apart by how they look: the expert's stages on one common time scale. */
  function openNights() {
    const box = $("nights"), open = box.hidden; box.hidden = !open; $("picker").setAttribute("aria-expanded", open); if (!open) return;
    const most = Math.max(...nights.map((v) => v.stages.length)), items = nights.map((v, k) => {
      const b = make("button"), name = make("span"), image = document.createElement("canvas"); b.type = "button"; b.setAttribute("aria-current", v.key === night.name && ids.night.startsWith("sample"));
      const title = make("b", v.key); title.dataset.open = t("open"); name.append(title, make("small", `${v.start || ""}${v.start ? ", " : ""}${duration(v.stages.length, true)}`)); image.style.width = `${v.stages.length / most * 100}%`; image.style.animationDelay = k * 0.07 + "s"; b.append(name, image);
      b.addEventListener("click", () => { closeNights(); if (b.getAttribute("aria-current") !== "true") ask({ source: "sample", record: v.key }); }); return b;
    });
    const own = make("button", undefined, "own"), words = make("span"); own.type = "button"; words.append(make("b", t("upload"))); own.append(words, make("small", t("uploadNote"))); own.addEventListener("click", () => { closeNights(); ask({ source: "upload" }); });
    box.replaceChildren(...items, own); nights.forEach((v, k) => ribbon(items[k].querySelector("canvas"), v.stages.length, (i) => v.stages[i] === "-" ? NONE : colors[+v.stages[i]]));
  }
  function closeNights() { $("nights").hidden = true; $("picker").setAttribute("aria-expanded", false); }

  function drawWords() {
    const i = held.epoch, m = models[focus], s = m.stage[i], partly = cover.v > 0.5 || cover.to === 1;
    if (view === 0) $("clock").textContent = (night.clock === null ? "t = " : "") + clockText(playing ? time : i * EPOCH, !playing || speed === 0);
    $("whole").hidden = !(partly && !playing);
    const key = [ids.result, i, view, focus, find, Words.lang, pair && pair.l * 5 + pair.p, partly].join(); if (drawWords.key === key) return; drawWords.key = key;
    drawOddsTab($("tabs").lastChild.querySelector("canvas")); if (view !== 1) $("place").textContent = `${vn(i + 1, 0)} / ${vn(night.count, 0)}`;
    canvas.setAttribute("aria-valuemin", 1); canvas.setAttribute("aria-valuemax", night.count); canvas.setAttribute("aria-valuenow", i + 1); canvas.setAttribute("aria-valuetext", `${clockText(i * EPOCH)}, ${full(s)}`);
    if (view === 0) {
      $("word").innerHTML = ""; (s < 0 ? t("noLabel") : t("stages")[s]).split("\n").forEach((v, k) => { if (k) $("word").append(document.createElement("br")); $("word").append(v); });
      $("word").style.fontStretch = s < 0 ? "100%" : WIDTHS[s];
      $("detail").textContent = t("epoch", vn(i + 1, 0), vn(night.count, 0));
      for (const e of $("odds").querySelectorAll("[data-s]")) { const k = +e.dataset.s, v = s < 0 ? 0 : m.odds[i * 5 + k]; if (e.tagName === "I") e.style.width = v * 100 + "%"; else if (e.className.includes("value")) e.textContent = s < 0 ? "" : percent(v); e.classList.toggle("top", k === s); }
    } else if (view === 1) {
      const entry = (name, stage, note, bad) => { const d = make("div", undefined, bad ? "bad" : ""), b = make("b", stage < 0 ? t("noLabel").replace("\n", " ") : t("stages")[stage]); d.append(make("span", name), b); if (note) d.append(make("em", note)); return d; };
      $("verdict").replaceChildren(entry(`${t("expert")}, ${clockText(i * EPOCH, true)}`, labels[i]), ...models.map((q, k) => entry(q.name, q.stage[i], wrong(k, i) ? t("mismatch") : labels[i] < 0 ? "" : t("match"), wrong(k, i))));
      const head = make("tr"); head.append(make("th", gutters(canvas.clientWidth).right < 225 ? "" : t("probability")), ...models.map((q) => make("th", q.name)));
      $("pair").replaceChildren(head, ...ORDER.map((k) => { const r = make("tr", undefined, labels[i] === k ? "truth" : ""); r.append(make("td", CODES[k]), ...models.map((q) => make("td", q.stage[i] < 0 ? "" : percent(q.odds[i * 5 + k]), q.stage[i] === k ? "chosen" : ""))); return r; }));
      const stop = partly ? i + 1 : night.count;
      models.forEach((q, k) => { const e = $("score-" + k); e.querySelector(".rate").textContent = cum[stop] ? percent(q.right[stop] / cum[stop]) : "–"; e.querySelector(".until").textContent = partly && gutters(canvas.clientWidth).right >= 260 ? t("accuracySoFar") : t("accuracy");
        for (const b of e.querySelectorAll("button")) b.textContent = pairText(b.pair, partly ? q.errors.reduce((sum, r) => sum + (r.l === b.pair.l && r.p === b.pair.p ? clamp(stop - r.a, 0, r.b - r.a) : 0), 0) : b.pair.count);
      });
      const test = finds()[find][1]; let at = 0, total = 0; for (let k = 0; k < night.count; k++) if (test(k)) { total++; if (k <= i) at++; }
      $("place").textContent = `${test(i) ? at : "–"} / ${total}`;
    }
  }

  /* ---------- Loop ---------- */
  function frame(now) {
    requestAnimationFrame(frame);
    if (!night || !models.length) return;
    if (telling) { if (film.draw(now) === "gone") { telling = false; $("story").hidden = true; dirty = true; } if (!film.leaving && telling) { last = now; return; } }
    const dt = Math.min(0.1, (now - last) / 1000 || 0); last = now;
    let busy = dirty; dirty = false;
    if (intro > 0) { busy = true; if (now - intro > 3000) intro = -1; }
    if (slide.t < 1) { slide.t = Math.min(1, slide.t + dt / 0.9); busy = true; if (slide.t === 1) slide.from = null; }
    if (cover.v !== cover.to) { const s = calm ? 1 : dt / 0.8; cover.v = cover.v < cover.to ? Math.min(cover.to, cover.v + s) : Math.max(cover.to, cover.v - s); busy = true; }
    if (playing) {
      time += dt * SPEEDS[speed][0] * (cover.v < 1 ? ease(cover.v) : 1); busy = true;
      if (time >= night.count * EPOCH) { time = night.count * EPOCH - 0.01; play(false); reveal(); }
    }
    /* The page feeds past the right edge; when stopped it settles on exactly one epoch. */
    const span = playing ? SPEEDS[speed][1] : EPOCH, from = playing ? time - span : current() * EPOCH, pull = calm ? 1 : 1 - Math.exp(-dt * 8);
    if (page.span !== span || Math.abs(page.from - from) > 1e-6) {
      const far = !playing && Math.abs(page.from - from) > 900;
      page.span = far || Math.abs(page.span - span) < 0.05 ? span : Math.exp(mix(Math.log(page.span), Math.log(span), pull));
      const lag = playing ? (page.from + page.lastSpan - time) * (1 - pull) : 0;
      page.from = playing ? time - page.span + (Math.abs(lag) < 0.05 ? 0 : lag) : far || Math.abs(page.from - from) < 0.01 ? from : mix(page.from, from, pull);
      busy = true;
    }
    page.lastSpan = page.span;
    /* Words change at most five times a second, always to a true value of that moment. */
    if (!playing || now - held.at > 200) { if (held.epoch !== current()) busy = true; held.epoch = current(); held.at = now; }
    const aim = tone(models[focus].stage[held.epoch]);
    if (flood && flood.some((v, i) => Math.abs(v - aim[i]) > 0.5)) { flood = blend(flood, aim, calm ? 1 : 1 - Math.exp(-dt * (playing ? 7 : 14))); busy = true; } else flood = aim.slice();
    if (view === 2 && inside.traces.length && inside.draw(now, calm, gutters(canvas.clientWidth).left)) dirty = true;
    if (!busy) return;
    if (draw(now)) dirty = true;
    drawWords();
  }

  /* ---------- Input ---------- */
  $("play").addEventListener("click", () => play(!playing));
  $("restart").addEventListener("click", () => { time = 0; play(true); });
  $("whole").addEventListener("click", () => { reveal(); dirty = true; });
  $("before").addEventListener("click", () => walk(-1)); $("after").addEventListener("click", () => walk(1));
  $("picker").addEventListener("click", openNights);
  addEventListener("pointerdown", (e) => { if (!$("nights").hidden && !e.target.closest("#nights, #picker")) closeNights(); });

  /* ---------- The opening ---------- */
  const film = Story.create($("film"), {
    get night() { return night; }, get models() { return models; }, get labels() { return labels; }, get stage() { return models[focus].stage; }, get tones() { return tones; }, get rate() { return rate[models[focus].key]; },
    wrong: (i) => wrong(focus, i), block: { w: 0, h: 0, top: 0 },
    opening(s) { const c = readable(tone(s)); if ($("beats").firstChild) $("beats").firstChild.style.color = c; },
  });
  function beats() {
    const m = models[focus], bad = m.errors.reduce((a, e) => a + e.b - e.a, 0);
    return t("beats", {
      name: night.name, model: m.name, network: m.summary.split(", ")[0], count: vn(night.count, 0), long: duration(night.count, true),
      seconds: vn(night.count / rate[m.key], 1), rate: vn(Math.round(rate[m.key]), 0), bad: vn(bad, 0), accuracy: percent(m.agreement),
    });
  }
  function writeBeats() {
    $("beats").replaceChildren(...beats().map(([title, body], i) => { const d = make("div", undefined, "beat"); d.append(make(i ? "h2" : "h1", title), make("p", body)); return d; }));
    $("ticks").replaceChildren(...[0, 1, 2, 3, 4].map((i) => { const b = make("button"); b.type = "button"; b.setAttribute("aria-label", t("part", i + 1)); b.addEventListener("click", () => beat(i)); return b; }));
  }
  function tell(k) {
    if (!labels || !night) return; telling = true; play(false); intro = -1; closeNights(); writeBeats();
    $("story").hidden = false; $("story").classList.remove("leaving"); $("film").style.opacity = 1; film.load(); beat(k); $("beats").children[k].offsetWidth; $("story").focus({ preventScroll: true });
  }
  function beat(k) {
    const back = k < film.scene; film.go(k, performance.now(), back || calm);
    requestAnimationFrame(() => [...$("beats").children].forEach((e, i) => e.classList.toggle("on", i === film.scene))); fitBeat(k);
  }
  /* The tiles leave room for the words; the buttons follow the scene. */
  function fitBeat(k) {
    const list = [...$("beats").children];
    const text = list[Math.max(2, k)].getBoundingClientRect(); film.block({ w: text.width, h: text.height, top: list[1].offsetTop + list[1].offsetHeight + 22 });
    [...$("ticks").children].forEach((b, i) => { b.classList.toggle("done", i < k); if (i === k) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
    $("next").firstChild.textContent = t(k === 0 ? "begin" : k === 4 ? "enter" : "next"); $("other").hidden = k !== 4; $("skip").hidden = k === 4;
  }
  /* Changing the language only rewrites the words: the scene, the place in the night and the view stay. */
  function speak(lang) {
    Words.lang = lang;
    document.querySelectorAll(".language").forEach((b) => { b.textContent = lang === "en" ? "VI" : "EN"; b.title = t("language"); });
    $("home").title = t("home"); $("play").lastChild.textContent = t(playing ? "pause" : "play");
    $("restart").textContent = t("restart"); $("whole").textContent = t("whole"); $("skip").textContent = t("skip"); $("other").textContent = t("toErrors");
    $("before").setAttribute("aria-label", t("before")); $("after").setAttribute("aria-label", t("after"));
    for (const [id, value] of Object.entries(t("aria"))) $(id).setAttribute("aria-label", value);
    setSpeed(speed); inside.relabel(); closeNights();
    if (!night || !models.length) return;
    buildStatic(); drawPicker({ record_name: night.name }); if (waiting) $("wait").textContent = t("running", clockText(current() * EPOCH, true));
    if (telling && !film.leaving) { writeBeats(); $("beats").children[film.scene].classList.add("on"); fitBeat(film.scene); }
  }
  const translate = () => { speak(Words.lang === "en" ? "vi" : "en"); heard = Words.lang; ask({ lang: Words.lang }); };
  document.querySelectorAll(".language").forEach((b) => b.addEventListener("click", translate));
  /* The tiles land exactly where the chosen view draws each epoch. */
  function enter(v) {
    if (!telling || film.leaving) return; if (v === view) buildStatic(); else showView(v);
    slide.t = 1; slide.from = null; ignite = -1e9; intro = film.scene < 2 && !calm ? performance.now() + 300 : -1; cover.v = cover.to = 0;
    const w = canvas.clientWidth, h = canvas.clientHeight, g = gutters(w), L = target(h), row = L.rows[focus], size = row[1] / 5, wide = (w - g.left - g.right) / night.count, top = $("body").offsetTop, stage = models[focus].stage;
    $("story").classList.add("leaving");
    film.leave(performance.now(), v, (i) => stage[i] < 0 ? null : { x: g.left + wide * i, y: top + row[0] + (LEVEL[stage[i]] + 0.2) * size, w: Math.max(wide, 0.6), h: size * 0.6, tone: v === 1 ? (wrong(focus, i) ? CHANNEL.hot : CHANNEL.calm) : tone(stage[i]) });
    dirty = true;
  }
  $("home").addEventListener("click", () => labels ? tell(0) : showView(0));
  $("skip").addEventListener("click", () => enter(0)); $("other").addEventListener("click", () => enter(1));
  const onward = (way) => { if (film.leaving) return; if (way > 0 && film.scene === 4) enter(0); else if (film.scene + way >= 0) beat(film.scene + way); };
  $("next").addEventListener("click", () => onward(1));
  let turned = 0;
  $("story").addEventListener("wheel", (e) => { e.preventDefault(); if (Math.abs(e.deltaY) < 12 || performance.now() - turned < 1100) return; turned = performance.now(); if (e.deltaY < 0 || film.scene < 4) onward(Math.sign(e.deltaY)); }, { passive: false });
  $("story").addEventListener("pointermove", (e) => film.point(e.clientY));

  const pick = (e) => { const w = canvas.clientWidth, g = gutters(w), v = Math.floor((e.offsetX - g.left) / (w - g.left - g.right) * night.count); return { epoch: clamp(v, 0, night.count - 1), inside: v >= 0 && v < night.count }; };
  const rowAt = (y) => view === 0 ? focus : lay.rows.findIndex((r) => r[2] > 0.5 && y >= r[0] - 4 && y <= r[0] + r[1] + 4);
  let drag = false;
  canvas.addEventListener("pointerdown", (e) => {
    if (!night || !lay || e.offsetY < lay.panel) return;
    const k = rowAt(e.offsetY), p = pick(e); if (view === 1 && k >= 0 && k !== focus) { focus = find = k; pair = null; rearrange(); buildStatic(); }
    if (!p.inside) return; drag = true; canvas.setPointerCapture(e.pointerId); if (playing) play(false); seek(p.epoch);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!night || !lay) return;
    hover = { x: e.offsetX, y: e.offsetY, px: e.clientX, py: e.clientY };
    if (drag) seek(pick(e).epoch);
    if (e.offsetY < lay.panel) { canvas.style.cursor = "crosshair"; dirty = true; if (playing) tip(); return; }
    const p = pick(e), k = rowAt(e.offsetY); canvas.style.cursor = p.inside ? "ew-resize" : "default"; if (!p.inside) return tip();
    const i = p.epoch, m = k >= 0 ? models[k] : null, expert = labels && e.offsetY >= lay.expert[0] && e.offsetY <= lay.expert[0] + lay.expert[1] && view !== 0;
    tip(e.clientX, e.clientY - 42, `${clockText(i * EPOCH)}  ${m ? `${m.name}: ${full(m.stage[i])}${m.stage[i] < 0 ? "" : " " + percent(m.odds[i * 5 + m.stage[i]])}` : expert ? `${t("expert")}: ${full(labels[i])}` : ""}`);
  });
  for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, () => { drag = false; });
  canvas.addEventListener("pointerleave", () => { hover = null; tip(); dirty = true; });
  addEventListener("keydown", (e) => {
    if (!night || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "l" || e.key === "L") return translate();
    if (telling) {
      if (e.key === "Escape") enter(0);
      else if (["ArrowRight", "ArrowDown", "PageDown", " "].includes(e.key)) { if (e.key === " " && e.target.tagName === "BUTTON" && e.target.id !== "next") return; e.preventDefault(); onward(1); }
      else if (["ArrowLeft", "ArrowUp", "PageUp"].includes(e.key)) { e.preventDefault(); onward(-1); }
      return;
    }
    if (e.key === "Escape" && !$("nights").hidden) return closeNights();
    if (e.key === " " && e.target.tagName !== "BUTTON") { e.preventDefault(); play(!playing); }
    else if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); if (playing) play(false); seek(current() + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 20 : 1)); }
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); walk(e.key === "ArrowDown" ? 1 : -1); }
    else if ("123".includes(e.key) && !$("tabs").children[+e.key - 1].disabled) $("tabs").children[+e.key - 1].click();
    else if (e.key === "Escape" && view === 2) showView(ids.back || 0);
  });
  function measure() { if (models.length) { buildStatic(); } const g = gutters(canvas.clientWidth); document.documentElement.style.setProperty("--left", g.left + "px"); document.documentElement.style.setProperty("--right", g.right + "px"); slide.t = 1; slide.from = null; dirty = true; ["models", "finds", "speeds"].forEach((e) => slideBlock($(e))); if (telling && !film.leaving) beat(film.scene); }
  addEventListener("resize", measure);
  addEventListener("message", (e) => { if (e.source === window.parent && e.data && e.data.type === "streamlit:render") receive(e.data.args || {}); });
  /* Read-only state for automated checks of what is on screen. */
  window.nightState = () => ({ night, models, labels, focus, view, time, playing, waiting, pair, find, page: { ...page }, layout: lay, traces: inside.traces, telling, lang: Words.lang, scene: film.scene, samples: film.samples, grid: film.grid, nights, rate, epoch: night && current() });

  speak("vi");
  Promise.all(["500 16px Archivo", "700 16px Archivo"].map((f) => document.fonts.load(f, "Đêm ngủ ổn định"))).finally(() => {
    measure(); document.fonts.ready.then(() => dirty = true); window.focus(); send("streamlit:componentReady", { apiVersion: 1 }); send("streamlit:setFrameHeight", { height: 720 });
    requestAnimationFrame(frame);
  });
})();
