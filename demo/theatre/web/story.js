/* The opening: why scoring sleep is work, what the model does, and where it is wrong.
   Every wave, tile and count comes from the night that the demo opens on. */
"use strict";
window.Story = (function () {
  const { RATE, INK, PAGE, clamp, mix, ease, rgb, css, blend, fit, text, signal } = Draw;
  const PALE = rgb("#E3E9F5"), CALM = rgb("#C3CCE2"), HOT = rgb("#FF5430"), BAR = 84, STAGES = [0, 1, 2, 3, 4];
  const ABOUT = ["Sóng nhanh, biên độ thấp", "Nhịp alpha nhường chỗ cho sóng 4 đến 7 Hz", "Xuất hiện thoi ngủ và phức hợp K", "Sóng chậm, biên độ lớn", "Biên độ thấp, tần số hỗn hợp"];
  const STRETCH = ["semi-condensed", "semi-condensed", "normal", "expanded", "semi-condensed"], SECONDS = 15;
  const out = (t) => 1 - Math.pow(1 - clamp(t, 0, 1), 3);

  function create(canvas, app) {
    let scene = 0, since = 0, leaving = null, grid = null, atlas = null, samples = [], start = 0, tones = [], hover = -1, grow = [1, 1, 1, 1, 1], last = 0;

    /* One example per stage, among the epochs that the expert and both models score the same. It is the one with
       the highest mean probability. For wakefulness, large movements are left out. For N2, it is the clearest
       K-complex: the largest swing within one second, among the epochs that both models are sure of. */
    function load() {
      const { night, models, labels } = app; tones = app.tones; atlas = grid = null;
      samples = STAGES.map((s) => {
        let best = -1, top = -1;
        for (let i = 0; i < night.count; i++) {
          if ((labels && labels[i] !== s) || models.some((m) => m.stage[i] !== s)) continue;
          let p = 0; for (const m of models) p += m.odds[i * 5 + s];
          let peak = 0; for (let k = i * 3000; k < (i + 1) * 3000; k++) peak = Math.max(peak, Math.abs(night.signal[k]));
          if (peak > (s === 0 ? 0.5 : 1) * night.limit) continue;
          if (s === 2) { if (p < 0.9 * models.length) continue; p = swing(night.signal, i * 3000, SECONDS * RATE); }
          if (p > top) { top = p; best = i; }
        }
        return { s, i: best };
      }).filter((v) => v.i >= 0);
      const asleep = Array.prototype.findIndex.call(app.stage, (s) => s > 0); start = Math.max(0, asleep - 1) * 30;
    }
    function swing(data, from, length) {
      let most = 0;
      for (let a = from; a + RATE <= from + length; a += 25) { let low = Infinity, high = -Infinity; for (let k = a; k < a + RATE; k++) { low = Math.min(low, data[k]); high = Math.max(high, data[k]); } most = Math.max(most, high - low); }
      return most;
    }
    function go(k, now, settled) { scene = clamp(k, 0, 4); since = settled ? now - 1e7 : now; hover = -1; }
    function leave(now, view, place) { leaving = { now, view, place, from: scene, short: scene < 2 }; }

    /* Tiles fill the screen row by row and leave room for the words at the bottom left. */
    function measure(w, h) {
      const n = app.night.count, high = h - BAR, block = app.block;
      if (grid && grid.w === w && grid.h === h && grid.n === n && grid.bw === block.w && grid.bh === block.h) return;
      let cols = 8;
      for (;; cols++) {
        const tw = w / cols, rows = Math.max(1, Math.round(high / (tw / 1.45))), th = high / rows, c0 = Math.ceil(block.w / tw), r0 = Math.ceil(block.h / th);
        if (cols * rows - c0 * r0 >= n) { grid = { w, h, n, cols, rows, tw, th, c0, r0, bw: block.w, bh: block.h, cell: [] }; break; }
      }
      for (let r = 0; r < grid.rows; r++) for (let c = r >= grid.rows - grid.r0 ? grid.c0 : 0; c < cols && grid.cell.length < n; c++) grid.cell.push([c * grid.tw, r * grid.th]);
      atlas = null;
    }
    /* Each tile shows its whole 30 s: the true minimum and maximum under every pixel column. */
    function buildAtlas(ratio) {
      const cw = Math.max(4, Math.round(grid.tw * ratio)), ch = Math.max(4, Math.round(grid.th * ratio)), ink = document.createElement("canvas");
      ink.width = grid.cols * cw; ink.height = Math.ceil(grid.n / grid.cols) * ch; const c = ink.getContext("2d"), { signal: data, limit } = app.night, step = 3000 / cw;
      c.strokeStyle = INK; c.lineWidth = Math.max(1, ratio * 0.7);
      for (let i = 0; i < grid.n; i++) {
        const x0 = (i % grid.cols) * cw, y0 = Math.floor(i / grid.cols) * ch, mid = y0 + ch / 2;
        c.save(); c.beginPath(); c.rect(x0, y0, cw, ch); c.clip(); c.beginPath();
        for (let x = 0; x < cw; x++) {
          let low = Infinity, high = -Infinity;
          for (let k = i * 3000 + Math.floor(x * step), end = i * 3000 + Math.floor((x + 1) * step); k < end; k++) { const v = data[k]; if (v < low) low = v; if (v > high) high = v; }
          c.lineTo(x0 + x + 0.5, mid - high / limit * ch / 2); c.lineTo(x0 + x + 0.5, mid - low / limit * ch / 2);
        }
        c.stroke(); c.restore();
      }
      const white = document.createElement("canvas"); white.width = ink.width; white.height = ink.height;
      const d = white.getContext("2d"); d.drawImage(ink, 0, 0); d.globalCompositeOperation = "source-in"; d.fillStyle = "#FFFFFF"; d.fillRect(0, 0, white.width, white.height);
      atlas = { ink, white, cw, ch, ratio };
    }
    const dark = (c) => c[0] * 0.3 + c[1] * 0.59 + c[2] * 0.11 < 118;
    function tile(c, i, x, y, w, h, colour, wave) {
      c.fillStyle = css(colour); c.fillRect(x, y, w, h);
      if (wave > 0.02) { c.globalAlpha *= wave; c.drawImage(dark(colour) ? atlas.white : atlas.ink, (i % grid.cols) * atlas.cw, Math.floor(i / grid.cols) * atlas.ch, atlas.cw, atlas.ch, x, y, w, h); }
    }

    /* 0. The recording runs past at the speed at which it was made: one second takes one second. */
    function opening(c, w, h, e) {
      const { night } = app, span = 12, from = Math.min(start + e, night.count * 30 - span), x = (s) => (s - from) / span * w, mid = h * 0.67, half = h * 0.24, y = (v) => mid - v / night.limit * half;
      const written = from + span * ease(e / 1.8);
      for (let i = Math.floor(from / 30); i * 30 < from + span; i++) {
        const tone = tones[app.stage[i]] || PALE, a = Math.max(0, x(i * 30)); c.fillStyle = css(tone); c.fillRect(a, 0, w - a, h);
        c.fillStyle = dark(tone) ? "rgba(255,255,255,.16)" : "rgba(18,26,58,.1)";
        for (let s = Math.max(i * 30, Math.ceil(from)); s < (i + 1) * 30 && s < from + span; s++) c.fillRect(Math.round(x(s)), 0, s % 5 ? 1 : 2, h);
        signal(c, night.signal, Math.max(i * 3000, from * RATE - 2), Math.min((i + 1) * 3000 + 1, written * RATE), (v) => x(v / RATE), y, dark(tone) ? "#FFFFFF" : INK, 2.6);
      }
      if (e < 1.8) { c.fillStyle = INK; c.fillRect(x(written) - 1.5, mid - half * 1.1, 3, half * 2.2); }
      app.opening(app.stage[clamp(Math.floor(from / 30), 0, night.count - 1)], from);
      return true;
    }
    function stripes(w, h, e, dt) {
      const top = app.block.top, room = h - BAR - top, open = ease(e / 0.9);
      grow = grow.map((v, k) => mix(v, hover < 0 ? 1 : k === hover ? 1.9 : 0.775, 1 - Math.exp(-dt * 9)));
      const total = samples.reduce((a, _, k) => a + grow[k], 0); let y = top;
      return samples.map((v, k) => { const hh = room * grow[k] / total, r = { y, h: hh }; y += hh; return k === 0 ? { y: mix(0, r.y, open), h: mix(h, r.h, open) } : { y: mix(h, r.y, open), h: r.h }; });
    }
    /* 1. One real epoch of each stage, all on the same scale. */
    function stages(c, w, h, e, dt) {
      const { night } = app, rows = stripes(w, h, e, dt), left = w * 0.36, wide = w - left, per = wide / SECONDS;
      const unit = Math.min(...rows.map((r) => r.h)) / 2 / night.limit * 1.25;
      rows.forEach((r, k) => {
        const { s, i } = samples[k], tone = tones[s], ink = dark(tone) ? "#FFFFFF" : INK, mid = r.y + r.h / 2, from = i * 3000;
        c.save(); c.beginPath(); c.rect(0, r.y, w, r.h + 1); c.clip(); c.fillStyle = css(tone); c.fillRect(0, r.y, w, r.h + 1);
        c.globalAlpha = ease((e - 0.35 - k * 0.1) / 0.4);
        const size = clamp(Math.min(r.h * 0.42, w * 0.036), 18, 64);
        text(c, app.names[s], w * 0.04, mid + (r.h > 74 ? 2 : size * 0.35), { size, weight: 720, color: ink, stretch: STRETCH[s] });
        if (r.h > 74) text(c, ABOUT[s], w * 0.04, mid + 2 + clamp(size * 0.62, 18, 30), { size: clamp(w * 0.0105, 13, 18), color: ink });
        c.globalAlpha = 1;
        signal(c, night.signal, from, from + SECONDS * RATE * ease((e - 0.45 - k * 0.16) / 1.5), (v) => left + (v - from) / RATE * per, (v) => mid - v * unit, ink, 1.7);
        if (k === rows.length - 1 && e > 2) { c.fillStyle = ink; c.fillRect(w - 40 - per, mid + r.h * 0.32, per, 2.5); c.fillRect(w - 40, mid + r.h * 0.32 - 50 * unit + 2.5, 2.5, 50 * unit); text(c, "1 giây, 50 µV", w - 50 - per, mid + r.h * 0.32 + 3, { size: 13, align: "right", color: ink, weight: 600 }); }
        c.restore();
      });
      return e < 3 || grow.some((v, k) => Math.abs(v - (hover < 0 ? 1 : k === hover ? 1.9 : 0.775)) > 0.003);
    }
    /* 2 to 4. The whole night as tiles: unscored, scored, then only the disagreements. */
    function colourAt(i, k, e) {
      const s = app.stage[i], tone = tones[s] || PALE, n = grid.n;
      if (k === 2) return PALE;
      if (k === 3) { const age = e - 0.5 - i / app.rate; return age < 0 ? PALE : blend([255, 255, 255], tone, clamp(age / 0.22, 0, 1)); }
      const age = clamp((e - 0.2 - i / n * 0.9) / 0.45, 0, 1), bad = app.wrong(i); return blend(tone, bad ? HOT : CALM, ease(age));
    }
    function tiles(c, w, h, e) {
      const n = grid.n, g = 0.7;
      if (scene === 2 && e < 1.2) stripes(w, h, 10, 0).forEach((r, k) => { samples[k].rect = r; });
      const first = scene === 2 ? new Set(samples.map((v) => v.i)) : null;
      for (let i = 0; i < n; i++) {
        if (first && first.has(i) && e < 1.1) continue;
        const [x, y] = grid.cell[i], q = scene === 2 ? out((e - 0.45 - i / n * 1.1) / 0.3) : 1; if (q <= 0) continue;
        let pop = 0;
        if (scene === 3) { const age = e - 0.5 - i / app.rate; pop = age > 0 && age < 0.25 ? 1 - age / 0.25 : 0; }
        if (scene === 4 && app.wrong(i)) { const age = (e - 0.2 - i / n * 0.9) / 0.5; pop = age > 0 && age < 1 ? 1 - age : 0; }
        const s = g + (1 - q) * grid.tw * 0.35 - pop * 4; c.globalAlpha = q;
        tile(c, i, x + s, y + s * (grid.th / grid.tw), grid.tw - s * 2, grid.th - s * 2 * (grid.th / grid.tw), colourAt(i, scene, e), scene === 4 && !app.wrong(i) ? mix(1, 0.45, ease(e - 0.5)) : 1); c.globalAlpha = 1;
      }
      /* The five examples shrink to their own places in the night. */
      if (first && e < 1.1) samples.forEach((v, k) => {
        const q = ease(e / 1.05), [x, y] = grid.cell[v.i], r = v.rect; if (!r) return;
        const bx = mix(0, x + g, q), by = mix(r.y, y + g, q), bw = mix(w, grid.tw - g * 2, q), bh = mix(r.h, grid.th - g * 2, q), colour = blend(tones[v.s], PALE, ease((q - 0.6) / 0.4));
        const x0 = bx + bw * mix(0.36, 0, q), per = (bx + bw - x0) / mix(SECONDS, 30, q) / RATE, unit = bh / 2 / app.night.limit * mix(1.25, 1, q), from = v.i * 3000;
        c.save(); c.beginPath(); c.rect(bx, by, bw, bh); c.clip(); c.fillStyle = css(colour); c.fillRect(bx, by, bw, bh);
        signal(c, app.night.signal, from, from + 3000, (n) => x0 + (n - from) * per, (u) => by + bh / 2 - u * unit, dark(colour) ? "#FFFFFF" : INK, mix(1.7, 0.7, q)); c.restore();
      });
      return scene === 2 ? e < 2 : scene === 3 ? e < n / app.rate + 1.2 : e < 2.2;
    }
    /* Leaving: every tile flies to its epoch in the hypnogram underneath. */
    function flight(c, w, h, now) {
      const t = (now - leaving.now) / 1000, n = grid.n;
      if (leaving.short) { const q = ease(t / 0.55); canvas.style.opacity = 1 - q; return q < 1; }
      const veil = 1 - ease((t - 1.25) / 0.5); c.clearRect(0, 0, w, h); c.globalAlpha = veil; c.fillStyle = PAGE; c.fillRect(0, 0, w, h);
      for (let i = 0; i < n; i++) {
        const goal = leaving.place(i); if (!goal) continue;
        const q = ease((t - i / n * 0.55) / 0.85), [x, y] = grid.cell[i];
        c.globalAlpha = veil; tile(c, i, mix(x, goal.x, q), mix(y, goal.y, q) - Math.sin(q * Math.PI) * 30, mix(grid.tw - 1.4, goal.w, q), mix(grid.th - 1.4, goal.h, q), blend(colourAt(i, leaving.from, 1e6), goal.tone, q), clamp(1 - q * 1.8, 0, 1));
      }
      c.globalAlpha = 1; return t < 1.8;
    }
    /* Returns "busy", "still" or "gone". */
    function draw(now) {
      const { context: c, w, h } = fit(canvas), e = (now - since) / 1000, dt = Math.min(0.1, (now - last) / 1000 || 0); last = now;
      measure(w, h); if ((scene > 1 || leaving) && !atlas) buildAtlas(canvas.width / w);
      if (leaving && !leaving.short) { if (flight(c, w, h, now)) return "busy"; leaving = null; return "gone"; }
      c.globalAlpha = 1; c.fillStyle = PAGE; c.fillRect(0, 0, w, h);
      const busy = scene === 0 ? opening(c, w, h, e) : scene === 1 ? stages(c, w, h, e, dt) : tiles(c, w, h, e);
      if (leaving) { if (flight(c, w, h, now)) return "busy"; leaving = null; canvas.style.opacity = 1; return "gone"; }
      return busy ? "busy" : "still";
    }
    function point(y) {
      const high = canvas.clientHeight, top = app.block.top; if (scene !== 1) return;
      let at = top, k = -1; const total = samples.reduce((a, _, i) => a + grow[i], 0); samples.forEach((_, i) => { const hh = (high - BAR - top) * grow[i] / total; if (y >= at && y < at + hh) k = i; at += hh; }); hover = k;
    }
    return { load, go, leave, draw, point, block: (b) => { app.block = b; }, get scene() { return scene; }, get leaving() { return !!leaving; }, get samples() { return samples; }, get grid() { return grid; } };
  }
  return { create };
})();
