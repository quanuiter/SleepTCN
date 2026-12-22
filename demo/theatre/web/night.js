/* The night view: playback, camera, paper strip, hypnogram and controls. */
"use strict";
(function () {
  const { RATE, clamp, mix, ease, rgb, css, fit, text, signal } = Draw;
  const $ = (id) => document.getElementById(id);
  const CODES = ["W", "N1", "N2", "N3", "REM"], NAMES = ["Thức", "Ngủ nông", "Ngủ ổn định", "Ngủ sâu", "REM"];
  const WIDTHS = ["78%", "88%", "100%", "125%", "84%"]; /* slower waves, wider word */
  const ORDER = [0, 4, 1, 2, 3], NONE = "#7480A8", EPOCH = 30;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const canvas = { sky: $("sky"), terrain: $("terrain"), marks: $("marks"), strip: $("strip"), hypnogram: $("hypnogram") };
  const landscape = Terrain.create(canvas.terrain);

  let night = null, result = null, colors = [], ids = {};
  let time = 0, playing = false, speed = 1, compare = false, inside = false, waiting = false;
  /* Eased quantities: value and target. flight 0 = whole night, 1 = travelling along it. */
  const flight = { v: 0, to: 0 }, wave = { v: 1e9, to: 1e9 }, paper = { from: 0, span: 36 };
  let introAt = -1, before = null, dirty = true, last = 0, base = null, hover = null;
  const SPEEDS = [["Chậm", 6, 34], ["Vừa", 60, 240], ["Cả đêm trong 1 phút", 0, 1500]]; /* label, seconds per second, paper width in seconds */

  const vn = (v, d) => v.toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });
  const percent = (v) => v > 0 && v < 0.001 ? "<0,1%" : v > 0.999 && v < 1 ? ">99,9%" : vn(v * 100, 1) + "%";
  const current = () => clamp(Math.floor(time / EPOCH), 0, night.count - 1);
  const color = (s) => (s < 0 ? NONE : colors[s]);
  function clockAt(seconds) {
    const i = clamp(Math.floor(seconds / EPOCH), 0, night.count - 1);
    return (night.clock === null ? 0 : night.clock) + night.epochs[i] * EPOCH + (seconds - i * EPOCH);
  }
  function clockText(seconds, long) {
    const s = Math.floor(clockAt(seconds) + 1e-6), two = (v) => String(v).padStart(2, "0");
    const hours = Math.floor(s / 3600);
    return `${two(night.clock === null ? hours : hours % 24)}:${two(Math.floor(s / 60) % 60)}${long ? ":" + two(s % 60) : ""}`;
  }

  /* ---------- Data from Streamlit ---------- */
  function reader(directory, bytes) {
    const copy = bytes.slice(), types = { float32: Float32Array, int32: Int32Array, int8: Int8Array, uint8: Uint8Array };
    return (name) => {
      const d = directory[name];
      return d ? new types[d.type](copy.buffer, copy.byteOffset + d.at, d.shape.reduce((a, b) => a * b, 1)) : null;
    };
  }
  const send = (type, body) => window.parent.postMessage({ isStreamlitMessage: true, type, ...body }, "*");
  const ask = (value) => send("streamlit:setComponentValue", { dataType: "json", value });

  function receive(a) {
    if (!a.night) return;
    const fresh = a.night_id !== ids.night;
    if (fresh && !(a.night_bytes && a.night_bytes.length)) return ask({ night: null, at: Date.now() });
    if (fresh) loadNight(a);
    if (fresh || a.prediction_id !== ids.prediction) loadResult(a, fresh);
    $("look").disabled = false;
    if (a.trace) {
      const id = a.prediction_id + ":" + a.trace.position;
      if (inside && id !== ids.trace && a.trace.position === current()) {
        ids.trace = id; waiting = false; $("wait").hidden = true;
        a.trace.directory && model.load({ ...a.trace }, reader(a.trace.directory, a.trace_bytes));
        model.go(0, performance.now()); listSteps(0);
      }
    } else if (a.trace_error && inside) {
      waiting = false; $("wait").hidden = false; $("wait").textContent = "Không mở được mô hình. " + a.trace_error;
    }
    window.nightReady = true; dirty = true;
  }

  function loadNight(a) {
    const get = reader(a.night.directory, a.night_bytes);
    night = { count: a.night.count, clock: a.night.clock, signal: get("signal"), spectrum: get("spectrum"), hz: get("frequencies"), epochs: get("epochs"), name: a.record_name };
    ids = { night: a.night_id };
    const n = night.spectrum.length, sample = [];
    for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 60000))) sample.push(night.spectrum[i]);
    sample.sort((x, y) => x - y);
    night.low = sample[Math.floor(sample.length * 0.02)]; night.high = Math.max(night.low + 1, sample[Math.floor(sample.length * 0.998)]);
    /* Always rising with power; the exponent only spreads the strong end so that peaks read as peaks. */
    night.heights = night.spectrum.map((v) => Math.pow(clamp((v - night.low) / (night.high - night.low), 0, 1.15), 1.9));
    /* One amplitude scale for the whole recording; samples beyond it are marked, never squeezed. */
    const size = [];
    for (let i = 0; i < night.signal.length; i += 7) size.push(Math.abs(night.signal[i]));
    size.sort((x, y) => x - y);
    const top = size[Math.floor((size.length - 1) * 0.999)];
    night.limit = [25, 50, 75, 100, 150, 200, 300, 400, 600, 800].find((v) => v >= top) || Math.ceil(top / 100) * 100 || 100;
    if (landscape) landscape.load(night.heights, night.count, night.hz.length);
    SPEEDS[2][1] = Math.max(60, night.count * EPOCH / 60);
    playing = false; closeInside(false);
    flight.v = flight.to = 0; introAt = calm ? -1e9 : performance.now();
  }

  function loadResult(a, fresh) {
    const get = reader(a.prediction.directory, a.prediction_bytes), old = result;
    result = { stage: get("predicted"), odds: get("probabilities"), labels: get("labels"), agreement: a.prediction.agreement, model: a.model_name, summary: a.model_summary };
    ids.prediction = a.prediction_id; ids.trace = null; colors = a.stage_colors;
    const same = !fresh && old && old.stage.length === result.stage.length;
    before = same ? old : null;
    if (landscape) landscape.paint(same ? old.stage : result.stage, result.stage);
    /* A new model repaints the same night from left to right. */
    wave.v = same && !calm ? 0 : night.count + 1; wave.to = night.count + 1;
    if (fresh) {
      const asleep = Array.prototype.findIndex.call(result.stage, (s) => s > 0);
      time = Math.max(0, (asleep < 0 ? 0 : asleep)) * EPOCH;
      paper.from = time - 3; paper.span = 36;
    }
    $("compare-label").hidden = !result.labels;
    if (!result.labels) compare = $("compare").checked = false;
    showCompare(); base = null; buildOdds();
    if (inside && !fresh) requestTrace();
  }

  /* ---------- Playback ---------- */
  function play(on) {
    if (!night) return;
    if (on && time >= night.count * EPOCH - 0.02) time = 0;
    if (on) { closeInside(true); flight.to = 1; }
    playing = on; $("play").textContent = on ? "Dừng" : "Phát"; dirty = true;
  }
  function seek(epoch) {
    time = clamp(epoch, 0, night.count - 1) * EPOCH; dirty = true;
    if (inside) requestTrace();
  }
  function findWrong(way) {
    if (!result.labels) return;
    for (let i = current() + way; i >= 0 && i < night.count; i += way)
      if (result.labels[i] >= 0 && result.stage[i] >= 0 && result.labels[i] !== result.stage[i]) { play(false); return seek(i); }
  }
  function showCompare() { $("wrong-prev").hidden = $("wrong-next").hidden = !compare; }

  /* ---------- Inside the model ---------- */
  const model = Inside.create($("layers"), {
    names: NAMES.map((n, i) => n === CODES[i] ? n : `${n} (${CODES[i]})`), codes: CODES, order: ORDER, percent,
    get colors() { return colors; }, predicted: (i) => result.stage[i],
    raw: (i) => night.signal.subarray(i * 3000, i * 3000 + 3000),
    stepped: (s) => listSteps(s),
    ribbon(c, x, y, w, h, first, count) {
      for (let i = 0; i < count; i++) { c.fillStyle = color(result.stage[first + i]); c.fillRect(x + w * i / count, y, w / count + 0.6, h); }
    },
  });
  function listSteps(active) {
    const steps = model.steps();
    $("steps").replaceChildren(...steps.map(([name], i) => {
      const item = document.createElement("li"), button = document.createElement("button");
      button.type = "button"; button.textContent = name;
      if (i === active) button.setAttribute("aria-current", "step");
      button.addEventListener("click", () => { model.go(i, performance.now(), true); listSteps(i); dirty = true; });
      item.append(button); return item;
    }));
    $("step-title").textContent = steps[active][0]; $("step-body").textContent = steps[active][1];
  }
  function requestTrace() {
    waiting = true; ids.trace = null; model.clear(); $("steps").replaceChildren(); $("step-body").textContent = "";
    $("step-title").textContent = `Đoạn lúc ${clockText(current() * EPOCH)}`;
    $("wait").hidden = false; $("wait").textContent = "Đang chạy mô hình cho đoạn này…";
    clearTimeout(requestTrace.timer);
    requestTrace.timer = setTimeout(() => ask({ night: ids.night, inspect: current(), at: Date.now() }), 180);
  }
  function openInside() {
    play(false); time = current() * EPOCH; inside = true; $("inside").hidden = false; $("look").textContent = "Trở lại đêm ngủ"; requestTrace(); dirty = true;
  }
  function closeInside() {
    if (!inside) return;
    inside = false; waiting = false; $("inside").hidden = true; $("look").textContent = "Vào trong mô hình"; model.clear(); dirty = true;
  }

  /* ---------- Scene ---------- */
  function margins(w) { return { left: clamp(w * 0.068, 62, 118), right: clamp(w * 0.135, 118, 236) }; }
  function drawScene(now) {
    const f = ease(flight.v), { context: c, w, h } = fit(canvas.sky), m = margins(w);
    /* Whole night: the sky runs from the first clock hour to the last. In flight: the current hour. */
    const [top, low] = Draw.sky(clockAt(time) / 3600), dark = rgb("#0F1636");
    if (f < 1) {
      const across = c.createLinearGradient(m.left, 0, w - m.right, 0), glow = c.createLinearGradient(m.left, 0, w - m.right, 0);
      for (let k = 0; k <= 16; k++) {
        const s = Draw.sky(clockAt(night.count * EPOCH * k / 16 - (k === 16 ? 0.01 : 0)) / 3600);
        across.addColorStop(k / 16, css(s[0])); glow.addColorStop(k / 16, css(s[1]));
      }
      c.fillStyle = across; c.fillRect(0, 0, w, h);
      if (!drawScene.layer) drawScene.layer = document.createElement("canvas");
      const layer = drawScene.layer; layer.width = Math.ceil(w / 4); layer.height = Math.ceil(h / 4);
      const l = layer.getContext("2d"); l.setTransform(0.25, 0, 0, 0.25, 0, 0); l.fillStyle = glow; l.fillRect(0, 0, w, h);
      const mask = l.createLinearGradient(0, h * 0.34, 0, h * 0.95); mask.addColorStop(0, "rgba(0,0,0,0)"); mask.addColorStop(1, "rgba(0,0,0,1)");
      l.globalCompositeOperation = "destination-in"; l.fillStyle = mask; l.fillRect(0, 0, w, h);
      c.drawImage(layer, 0, 0, w, h);
    }
    const horizon = h * 0.42;
    if (f > 0) {
      const g = c.createLinearGradient(0, 0, 0, horizon);
      g.addColorStop(0, css(top)); g.addColorStop(1, css(low));
      const ground = c.createLinearGradient(0, horizon, 0, h);
      ground.addColorStop(0, css(low)); ground.addColorStop(0.75, css(low.map((v, i) => mix(v, dark[i], 0.86)))); ground.addColorStop(1, css(dark));
      c.globalAlpha = f; c.fillStyle = g; c.fillRect(0, 0, w, horizon + 1); c.fillStyle = ground; c.fillRect(0, horizon, w, h - horizon); c.globalAlpha = 1;
    }
    if (!landscape) { text(c, "Trình duyệt này không hỗ trợ WebGL 2 nên không vẽ được cảnh 3D.", w / 2, h / 2, { align: "center", size: 17 }); return; }

    const t = canvas.terrain, ratio = Math.min(devicePixelRatio || 1, 2), pw = Math.round(w * ratio), ph = Math.round(h * ratio);
    if (t.width !== pw || t.height !== ph) { t.width = pw; t.height = ph; }
    const plot = w - m.left - m.right, perPixel = night.count / plot, e0 = 0.86;
    const front = time / EPOCH;
    const flat = { sx: 1, wide: 0.40 * h * perPixel / Math.sin(e0), tall: 0.30 * h * perPixel / Math.cos(e0), width: w * perPixel, fov: 0.05, azimuth: 0, elevation: e0 };
    const low4 = Math.min(1, 4 * h / w); /* a wide, low scene needs lower peaks to keep its horizon */
    const deep = { sx: 3.4, wide: 100, tall: 25 * low4, width: 178, fov: 1.3, azimuth: Math.PI / 2, elevation: 0.2 * low4 };
    /* Sizes blend by ratio, angles linearly. */
    const g = (k) => Math.exp(mix(Math.log(flat[k]), Math.log(deep[k]), f));
    const sx = g("sx"), wide = g("wide"), tall = g("tall");
    const origin = front; /* world x = 0 is the playhead */
    /* Centre on the night, then close in on the playhead at the same rate as the zoom, so it never leaves the frame. */
    const zoom = (g("width") - deep.width) / (flat.width - deep.width || 1);
    const target = [mix(-20, night.count / 2 - front, zoom), 0, -wide / 2];
    const view = Terrain.camera({ target, azimuth: mix(flat.azimuth, deep.azimuth, f), elevation: mix(e0, deep.elevation, f), width: g("width"), fov: Math.exp(mix(Math.log(flat.fov), Math.log(deep.fov), f)), range: mix(night.count * 3, 900, f) }, w / h);
    const shift = [mix((m.left - m.right) / w, 0.19, f), mix(-0.50, -0.46 * Math.min(1, w / h / 4), f)];
    const reveal = f > 0.02 ? mix(night.count, front, ease(f * 2.2)) : night.count;
    const intro = introAt < 0 ? 1 : clamp((now - introAt) / 2600, 0, 1);
    const scale = [sx, wide, tall, origin];
    const palette = new Float32Array([...colors, NONE].flatMap((v) => rgb(v).map((x) => x / 255)));
    landscape.draw({
      matrix: view.matrix, eye: view.eye, scale, shift, reveal, intro, wave: wave.v, palette, fog: low.map((v) => v / 255),
      fogRange: f < 0.02 ? [1e8, 2e8] : [mix(night.count * 40, view.distance + 170, Math.min(1, f * 1.4)), mix(night.count * 80, view.distance + 560, Math.min(1, f * 1.4))],
      lineAlpha: mix(0.3, 0.95, f), glow: mix(0.4, 0.14, f), first: f > 0.98 ? front - 230 : 0,
    });

    /* Marks over the landscape: the current epoch's own ridge and the frequency axis. */
    const { context: o } = fit(canvas.marks); o.clearRect(0, 0, w, h);
    const place = (epoch, bin, lift) => {
      const b = night.hz.length - 1, i = clamp(Math.floor(epoch), 0, night.count - 1), j = clamp(Math.round(bin * b), 0, b);
      const p = [(epoch - origin) * sx, lift ? night.heights[i * (b + 1) + j] * tall : 0, -bin * wide, 1], q = [0, 0, 0, 0];
      for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) q[r] += view.matrix[k * 4 + r] * p[k];
      return [((q[0] / q[3] + shift[0]) * 0.5 + 0.5) * w, (0.5 - (q[1] / q[3] + shift[1]) * 0.5) * h];
    };
    const at = f < 0.5 ? current() : Math.max(0, Math.floor(front - 1)), bins = night.hz.length;
    if (intro >= 1) {
      o.beginPath();
      for (let j = 0; j < bins; j++) { const [x, y] = place(at, j / (bins - 1), true); j ? o.lineTo(x, y) : o.moveTo(x, y); }
      o.strokeStyle = "#FFFFFF"; o.lineWidth = mix(2, 2.6, f); o.lineJoin = "round"; o.stroke();
    }
    const root = Math.sqrt, where = (hz) => (root(hz) - root(night.hz[0])) / (root(night.hz[bins - 1]) - root(night.hz[0]));
    if (f > 0.85) {
      o.globalAlpha = (f - 0.85) / 0.15;
      for (const [name, from, to] of [["Delta", 0.5, 4], ["Theta", 4, 8], ["Alpha", 8, 12], ["Sigma", 12, 16], ["Beta", 16, 30]]) {
        const a = place(front, where(from), false), b = place(front, where(to), false), mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        o.strokeStyle = "rgba(243,246,255,.75)"; o.lineWidth = 1.5; o.beginPath(); o.moveTo(a[0], a[1] + 4); o.lineTo(a[0], a[1] + 13); o.stroke();
        if (name === "Beta") { o.beginPath(); o.moveTo(b[0], b[1] + 4); o.lineTo(b[0], b[1] + 13); o.stroke(); text(o, "30 Hz", b[0], b[1] + 28, { size: 13, align: "center", color: "#DDE4F8" }); }
        text(o, from === 0.5 ? "0,5" : String(from), a[0], a[1] + 28, { size: 13, align: "center", color: "#DDE4F8" });
        text(o, name, mid[0], mid[1] + 28, { size: 15, weight: 650, align: "center" });
      }
      o.globalAlpha = 1;
    } else if (f < 0.15) {
      o.globalAlpha = 1 - f / 0.15;
      for (const hz of [0.5, 4, 8, 16, 30]) { const [x, y] = place(0, where(hz), false); text(o, hz === 0.5 ? "0,5 Hz" : `${hz} Hz`, x - 10, y + 5, { size: 13, align: "right", color: "#E4EAFB" }); }
      o.globalAlpha = 1;
    }
  }

  function buildOdds() {
    $("odds").replaceChildren(...ORDER.flatMap((s) => {
      const name = document.createElement("span"), bar = document.createElement("span"), value = document.createElement("span"), fill = document.createElement("i");
      name.textContent = NAMES[s]; bar.className = "bar"; value.className = "value"; fill.style.background = colors[s]; bar.append(fill);
      name.dataset.s = value.dataset.s = fill.dataset.s = s;
      return [name, bar, value];
    }));
    drawNow.key = null;
  }
  function drawNow() {
    const i = current(), s = result.stage[i], known = s >= 0;
    $("clock").textContent = (night.clock === null ? "Sau " : "") + clockText(time, true);
    const key = [ids.prediction, i, compare].join();
    if (drawNow.key === key) return;
    drawNow.key = key;
    $("word").textContent = known ? NAMES[s] : "Không có nhãn"; $("word").style.fontStretch = known ? WIDTHS[s] : "100%";
    $("detail").textContent = known ? `${CODES[s] === NAMES[s] ? "" : CODES[s] + ". "}Xác suất ${percent(result.odds[i * 5 + s])}, đoạn ${i + 1} trên ${night.count}` : `Đoạn ${i + 1} trên ${night.count}`;
    const label = result.labels ? result.labels[i] : -1, expert = $("expert");
    expert.hidden = !compare;
    if (compare) expert.replaceChildren(...(label < 0 ? ["Chuyên gia không chấm đoạn này"] : (() => {
      const b = document.createElement("b"); b.textContent = `${NAMES[label]}${NAMES[label] === CODES[label] ? "" : ` (${CODES[label]})`}`;
      return ["Chuyên gia chấm ", b, label === s ? ", khớp" : ", khác mô hình"];
    })()));
    $("odds").style.visibility = known ? "visible" : "hidden";
    for (const e of $("odds").querySelectorAll("[data-s]")) {
      const k = +e.dataset.s, v = result.odds[i * 5 + k];
      if (e.tagName === "I") e.style.width = v * 100 + "%"; else if (e.className.includes("value")) e.textContent = percent(v);
      e.classList.toggle("top", k === s);
    }
    canvas.hypnogram.setAttribute("aria-valuemin", 1); canvas.hypnogram.setAttribute("aria-valuemax", night.count); canvas.hypnogram.setAttribute("aria-valuenow", i + 1);
    canvas.hypnogram.setAttribute("aria-valuetext", `${clockText(i * EPOCH)}, ${known ? NAMES[s] : "không có nhãn"}`);
  }

  /* ---------- Paper strip ---------- */
  function drawPaper() {
    const { context: c, w, h } = fit(canvas.strip), end = night.count * EPOCH, f = ease(flight.v);
    c.fillStyle = "#E9EEF7"; c.fillRect(0, 0, w, h);
    const x = (s) => (s - paper.from) / paper.span * w, per = w / paper.span, limit = playing || (f > 0.5 && time % EPOCH > 0.01) ? time : end;
    const top = 26, foot = h - 6, mid = (top + foot) / 2, y = (v) => mid - v / night.limit * (foot - top) / 2;
    for (const [step, shade, need] of [[1, "#D6DEEF", 8], [5, "#BFCAE4", 16], [60, "#BFCAE4", 16]]) {
      if (per * step < need) continue;
      c.strokeStyle = shade; c.lineWidth = 1; c.beginPath();
      for (let s = Math.ceil(Math.max(0, paper.from) / step) * step; s <= Math.min(end, paper.from + paper.span); s += step) { const px = Math.round(x(s)) + 0.5; c.moveTo(px, top); c.lineTo(px, h); }
      c.stroke();
    }
    const first = clamp(Math.floor(paper.from / EPOCH), 0, night.count - 1), final = clamp(Math.ceil((paper.from + paper.span) / EPOCH), 1, night.count), page = per * EPOCH;
    for (let i = first; i < final; i++) {
      if (i * EPOCH > limit || (limit !== end && (i + 1) * EPOCH > limit + 0.01 && playing)) continue;
      const a = x(i * EPOCH), s = result.stage[i];
      c.fillStyle = color(s); c.fillRect(a, 0, page + 0.6, page > 70 ? 20 : 12);
      if (page > 70) {
        const light = s === 2 || s === 3 || s < 0;
        text(c, `${s < 0 ? "Không nhãn" : CODES[s]}${page > 190 ? "  " + clockText(i * EPOCH, true) : ""}`, Math.max(a, 0) + 8, 15, { size: 13.5, weight: 680, color: light ? "#FFFFFF" : "#17204A" });
        c.strokeStyle = "#7E8BB4"; c.beginPath(); c.moveTo(Math.round(a) + 0.5, 0); c.lineTo(Math.round(a) + 0.5, h); c.stroke();
      }
    }
    c.save(); c.beginPath(); c.rect(0, top - 4, w, h - top + 4); c.clip();
    const from = Math.max(0, paper.from) * RATE, to = Math.min(limit, end, paper.from + paper.span) * RATE;
    signal(c, night.signal, from, to, (n) => x(n / RATE), y, "#17204A", page > 300 ? 1.35 : 1);
    c.restore();
    /* Samples off the scale get a red tick at the edge instead of being bent to fit. */
    c.fillStyle = "#C2364F";
    for (let n = Math.max(0, Math.floor(from)), jump = Math.max(1, Math.floor(RATE / per / 2)); n < to; n += jump) { const v = night.signal[n]; if (Math.abs(v) > night.limit) c.fillRect(x(n / RATE) - 1, v > 0 ? top - 4 : h - 4, 2, 4); }
    if (playing) { c.fillStyle = "#C2364F"; c.fillRect(x(time) - 1, 0, 2, h); }
    else if (page > 300 && paper.span < 40 && Math.abs(paper.from + 3 - current() * EPOCH) < 2) { /* the neighbours step back so that one page stands out */
      c.fillStyle = "rgba(15,22,54,.34)"; const a = x(current() * EPOCH); c.fillRect(0, 0, a, h); c.fillRect(a + page, 0, w, h);
    }
    const value = night.limit >= 100 ? 50 : 25, bar = value / night.limit * (foot - top) / 2, bx = playing || page < 300 ? 14 : x(current() * EPOCH) + 12;
    c.fillStyle = "rgba(233,238,247,.86)"; c.fillRect(bx - 6, h - bar - 14, 66, bar + 12);
    c.strokeStyle = "#17204A"; c.lineWidth = 2; c.beginPath(); c.moveTo(bx, h - 8); c.lineTo(bx, h - 8 - bar); c.stroke();
    text(c, `${value} µV`, bx + 7, h - 8 - bar / 2 + 5, { size: 13, weight: 640, color: "#17204A" });
    if (hover && !playing && !inside) {
      const s = paper.from + hover.x / w * paper.span, n = Math.round(s * RATE);
      if (n >= 0 && n < night.signal.length && paper.span < 60) {
        c.fillStyle = "#C2364F"; c.fillRect(x(n / RATE) - 0.75, top, 1.5, h - top); c.beginPath(); c.arc(x(n / RATE), y(night.signal[n]), 4, 0, 7); c.fill();
        tip(hover.px, hover.py - 38, `${vn(night.signal[n], 1)} µV tại ${vn((n % 3000) / RATE, 2)} giây`);
      }
    }
  }
  function tip(x, y, value) {
    const e = $("tip"); e.hidden = !value; if (!value) return;
    e.textContent = value; e.style.left = clamp(x + 12, 4, innerWidth - e.offsetWidth - 4) + "px"; e.style.top = Math.max(4, y) + "px";
  }

  /* ---------- Hypnogram ---------- */
  function layout(w, h) {
    const m = margins(w), odds = clamp(h * 0.19, 26, 48), axis = 24, wrong = compare ? 10 : 0;
    return { ...m, top: 12, row: (h - 12 - axis - odds - wrong - 12) / 5, odds, axis, wrong, plot: w - m.left - m.right, oddsTop: h - axis - odds };
  }
  function buildBase(w, h, ratio) {
    const g = layout(w, h), c0 = document.createElement("canvas"); c0.width = Math.round(w * ratio); c0.height = Math.round(h * ratio);
    const c = c0.getContext("2d"); c.scale(ratio, ratio);
    const n = night.count, x = (i) => g.left + g.plot * i / n, rowOf = (s) => ORDER.indexOf(s), y = (s) => g.top + (rowOf(s) + 0.5) * g.row;
    const size = clamp(g.row * 0.62, 12, 17);
    const counts = [0, 0, 0, 0, 0]; let valid = 0;
    for (const s of result.stage) if (s >= 0) { counts[s]++; valid++; }
    ORDER.forEach((s) => {
      c.strokeStyle = "#222D5E"; c.lineWidth = 1; c.beginPath(); c.moveTo(g.left, Math.round(y(s)) + 0.5); c.lineTo(g.left + g.plot, Math.round(y(s)) + 0.5); c.stroke();
      text(c, CODES[s], g.left - 12, y(s) + size * 0.35, { size, weight: 680, align: "right" });
      const minutes = counts[s] / 2, time = minutes >= 60 ? `${Math.floor(minutes / 60)} giờ ${String(Math.floor(minutes % 60)).padStart(2, "0")}` : `${vn(minutes, minutes % 1 ? 1 : 0)} phút`;
      const a = g.left + g.plot + 14;
      c.fillStyle = colors[s]; c.fillRect(a, y(s) - 5, 10, 10);
      text(c, valid ? vn(counts[s] / valid * 100, 1) + "%" : "0%", a + 72, y(s) + size * 0.35, { size, weight: 680, align: "right" });
      if (g.right > 176) text(c, time, a + 84, y(s) + size * 0.35, { size: size - 1, color: "#B7C2E4" });
    });
    /* Predicted stages: one bar per run, joined by thin risers. */
    const steps = (stage, thick, paint, riser) => {
      for (let i = 0; i < n;) {
        let j = i; while (j < n && stage[j] === stage[i]) j++;
        if (stage[i] >= 0) {
          if (i && stage[i - 1] >= 0) { c.strokeStyle = riser; c.lineWidth = 1.2; c.beginPath(); c.moveTo(x(i), y(stage[i - 1])); c.lineTo(x(i), y(stage[i])); c.stroke(); }
          c.fillStyle = paint(stage[i]); c.fillRect(x(i), y(stage[i]) - thick / 2, Math.max(1.2, x(j) - x(i)), thick);
        }
        i = j;
      }
    };
    steps(result.stage, g.row * 0.52, color, "#6673A6");
    if (compare) {
      steps(result.labels, 2, () => "#FFFFFF", "rgba(255,255,255,.55)");
      c.fillStyle = "#FF8F7A"; const at = g.oddsTop - 13;
      for (let i = 0; i < n; i++) if (result.labels[i] >= 0 && result.stage[i] >= 0 && result.labels[i] !== result.stage[i]) c.fillRect(x(i), at, Math.max(1, g.plot / n), 7);
      text(c, "Khác nhau", g.left - 12, at + 8, { size: 13, align: "right", color: "#FF8F7A", weight: 620 });
      if (result.agreement !== null) text(c, `Khớp ${vn(result.agreement * 100, 1)}%`, g.left + g.plot + 14, at + 8, { size: 14, weight: 680, color: "#F3F6FF" });
    }
    /* All five probabilities over the night, averaged where several epochs share a pixel. */
    const columns = Math.round(g.plot * ratio);
    for (let p = 0; p < columns; p++) {
      const a = Math.floor(p / columns * n), b = Math.max(a + 1, Math.floor((p + 1) / columns * n)), mean = [0, 0, 0, 0, 0]; let used = 0;
      for (let i = a; i < b; i++) if (result.stage[i] >= 0) { used++; for (let s = 0; s < 5; s++) mean[s] += result.odds[i * 5 + s]; }
      if (!used) continue;
      let yy = g.oddsTop;
      for (const s of ORDER) { const hh = mean[s] / used * g.odds; c.fillStyle = colors[s]; c.fillRect(g.left + p / ratio, yy, 1 / ratio + 0.05, hh); yy += hh; }
    }
    text(c, "Xác suất", g.left - 12, g.oddsTop + g.odds / 2 + 5, { size: 13, align: "right", color: "#B7C2E4" });
    text(c, result.model, g.left + g.plot + 14, g.oddsTop + g.odds / 2 + 5, { size: 14.5, weight: 650 });
    let hour = Math.ceil(clockAt(0) / 3600 - 1e-6);
    for (let i = 0; i < n; i++) if (clockAt(i * EPOCH) >= hour * 3600) { text(c, night.clock === null ? `${hour} giờ` : `${hour % 24}:00`, x(i), h - 7, { size: 13, align: "center", color: "#B7C2E4" }); hour = Math.floor(clockAt(i * EPOCH) / 3600) + 1; }
    return c0;
  }
  function drawHypnogram(now) {
    const { context: c, w, h } = fit(canvas.hypnogram), ratio = canvas.hypnogram.width / w, key = [w, h, ratio, compare, ids.prediction].join();
    if (!base || base.key !== key) {
      const keep = base && before && wave.v < night.count ? base.image : base && base.old; base = { key, image: buildBase(w, h, ratio), old: keep };
    }
    const g = layout(w, h), x = (i) => g.left + g.plot * i / night.count;
    c.clearRect(0, 0, w, h);
    const f = inside ? 0 : ease(flight.v), intro = introAt < 0 ? 1 : clamp((now - introAt) / 2600, 0, 1);
    const shown = Math.min(intro < 1 ? intro * 1.02 * night.count : night.count, f > 0.02 ? mix(night.count, time / EPOCH, ease(f * 2.2)) : night.count);
    const part = (image, a, b) => { if (b > a) c.drawImage(image, a * ratio, 0, (b - a) * ratio, h * ratio, a, 0, b - a, h); };
    if (base.old && base.old.width === base.image.width && wave.v < night.count) {
      const at = clamp(x(wave.v), g.left, g.left + g.plot);
      part(base.image, 0, at); part(base.old, at, g.left + g.plot); part(base.image, g.left + g.plot, w); c.fillStyle = "#FFFFFF"; c.fillRect(at - 1, g.top, 2, h - g.top - g.axis);
    } else part(base.image, 0, w);
    if (shown < night.count) { c.fillStyle = "rgba(15,22,54,.93)"; c.fillRect(x(shown), 0, g.left + g.plot - x(shown), h - g.axis); }
    if (intro >= 1) {
      const a = x(time / EPOCH + (playing ? 0 : 0.5));
      c.fillStyle = "#FFFFFF"; c.fillRect(a - 1, 2, 2, h - g.axis); c.beginPath(); c.arc(a, 6, 5.5, 0, 7); c.fill();
    }
  }

  /* ---------- Loop ---------- */
  function frame(now) {
    requestAnimationFrame(frame);
    if (!night || !result) return;
    const dt = Math.min(0.1, (now - last) / 1000 || 0); last = now;
    let busy = dirty; dirty = false;
    if (introAt > 0) { busy = true; if (now - introAt > 2700) introAt = -1; }
    if (flight.v !== flight.to) { const s = calm ? 1 : dt / 2.4; flight.v = flight.v < flight.to ? Math.min(flight.to, flight.v + s) : Math.max(flight.to, flight.v - s); busy = true; }
    if (wave.v < wave.to) { wave.v = Math.min(wave.to, wave.v + dt * night.count / 1.5); busy = true; if (wave.v >= wave.to) { before = null; base = base && { ...base, old: null }; } }
    if (playing) {
      time += dt * SPEEDS[speed][1] * (flight.v < 1 ? ease(flight.v) : 1); busy = true;
      if (time >= night.count * EPOCH) { time = night.count * EPOCH - 0.01; play(false); flight.to = 0; }
    }
    /* The paper feeds past a fixed pen; when stopped it settles on the current page. */
    const span = playing ? SPEEDS[speed][2] : 36, from = playing ? time - span * 0.8 : current() * EPOCH - 3, pull = calm ? 1 : 1 - Math.exp(-dt * 7);
    if (Math.abs(paper.span - span) > 0.02 || Math.abs(paper.from - from) > 0.005) {
      const edge = playing ? (time - paper.from) / paper.span : null;
      paper.span = Math.abs(paper.span - span) < 0.05 ? span : Math.exp(mix(Math.log(paper.span), Math.log(span), pull));
      if (playing) { const e = mix(clamp(edge, -1, 2), 0.8, pull); paper.from = time - paper.span * (Math.abs(e - 0.8) < 0.001 ? 0.8 : e); }
      else paper.from = Math.abs(paper.from - from) < 0.01 || Math.abs(paper.from - from) > 4000 ? from : mix(paper.from, from, pull);
      busy = true;
    }
    if (inside && model.trace) { if (model.draw(now, calm)) dirty = true; }
    if (!busy) return;
    if (!inside) { drawScene(now); drawPaper(); drawNow(); }
    drawHypnogram(now);
    $("legend").classList.toggle("aside", flight.to === 1); $("legend").innerHTML = flight.to ? "<span>Mỗi đường núi là phổ của 30 giây EEG gốc, càng cao càng mạnh.</span> Đây là bản phát lại dự đoán đã tính trên cả đêm." : "Mỗi lát dọc là phổ của 30 giây EEG gốc, càng cao càng mạnh. Màu là giai đoạn mô hình dự đoán.";
  }

  /* ---------- Input ---------- */
  $("play").addEventListener("click", () => play(!playing));
  $("restart").addEventListener("click", () => { time = 0; play(true); });
  $("look").addEventListener("click", () => inside ? closeInside() : openInside());
  $("compare").addEventListener("change", (e) => { compare = e.target.checked; showCompare(); dirty = true; });
  $("wrong-prev").addEventListener("click", () => findWrong(-1)); $("wrong-next").addEventListener("click", () => findWrong(1));
  SPEEDS.forEach(([name], i) => {
    const b = document.createElement("button"); b.type = "button"; b.textContent = name; b.setAttribute("aria-pressed", i === speed);
    b.addEventListener("click", () => { speed = i; [...$("speeds").children].forEach((e, k) => e.setAttribute("aria-pressed", k === i)); dirty = true; });
    $("speeds").append(b);
  });
  const view = document.createElement("button"); view.type = "button"; view.id = "view"; view.textContent = "Xem cả đêm";
  view.addEventListener("click", () => { closeInside(); if (flight.to) { play(false); flight.to = 0; } else flight.to = 1; dirty = true; });
  $("speeds").after(view);
  setInterval(() => { view.textContent = flight.to ? "Xem cả đêm" : "Bay dọc đêm"; }, 150);

  const pick = (e) => { const g = layout(canvas.hypnogram.clientWidth, canvas.hypnogram.clientHeight); return clamp(Math.floor((e.offsetX - g.left) / g.plot * night.count), 0, night.count - 1); };
  let drag = false;
  canvas.hypnogram.addEventListener("pointerdown", (e) => { if (!night) return; drag = true; canvas.hypnogram.setPointerCapture(e.pointerId); if (!playing) play(false); seek(pick(e)); });
  canvas.hypnogram.addEventListener("pointermove", (e) => {
    if (!night) return;
    const i = pick(e), s = result.stage[i];
    if (drag) seek(i);
    tip(e.clientX, e.clientY - 40, `${clockText(i * EPOCH)}  ${s < 0 ? "không có nhãn" : NAMES[s] + " " + percent(result.odds[i * 5 + s])}`);
  });
  for (const type of ["pointerup", "pointercancel"]) canvas.hypnogram.addEventListener(type, () => { drag = false; });
  canvas.hypnogram.addEventListener("pointerleave", () => tip());
  canvas.strip.addEventListener("pointermove", (e) => { hover = { x: e.offsetX, px: e.clientX, py: e.clientY }; dirty = true; });
  canvas.strip.addEventListener("pointerleave", () => { hover = null; tip(); dirty = true; });
  addEventListener("keydown", (e) => {
    if (!night || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === " " && e.target.tagName !== "BUTTON" && e.target.tagName !== "INPUT") { e.preventDefault(); play(!playing); }
    else if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); if (playing) play(false); seek(current() + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 20 : 1)); }
    else if (e.key === "Escape" && inside) closeInside();
  });
  addEventListener("resize", () => { base = null; dirty = true; });
  addEventListener("message", (e) => { if (e.source === window.parent && e.data && e.data.type === "streamlit:render") receive(e.data.args || {}); });
  /* Read-only state for automated checks of what is on screen. */
  window.nightState = () => ({ night, result, time, playing, flight: flight.v, inside, waiting, paper: { ...paper }, step: model.step, trace: model.trace, epoch: night && current() });

  Promise.all(["500 16px Archivo", "700 16px Archivo"].map((f) => document.fonts.load(f, "Đêm ngủ ổn định"))).finally(() => {
    send("streamlit:componentReady", { apiVersion: 1 }); send("streamlit:setFrameHeight", { height: 720 });
    requestAnimationFrame(frame);
  });
})();
