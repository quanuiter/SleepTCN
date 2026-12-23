/* The same 30 s epoch followed through both models, side by side. Every picture is a real activation,
   captured while the model ran; darkness is scaled per layer. */
"use strict";
window.Inside = (function () {
  const { INK, clamp, mix, ease, text, signal, heat } = Draw;
  const SOFT = "#55608A", RULE = "#CBD3E7", FAINT = "#9AA6C9", MARK = "#121A3A";
  const COLUMNS = [
    ["Tín hiệu vào", "Cùng 30 giây EEG, hai cách đưa vào."],
    ["Rút đặc trưng", "Nén sóng thành dãy số. Càng đậm càng mạnh, mỗi lớp một thang."],
    ["Nhìn ngữ cảnh", "Ghép với các đoạn xung quanh."],
    ["Chọn giai đoạn", "Năm xác suất, lấy số lớn nhất."],
  ];
  const LONG = 6200, SPANS = [[0, 0.24], [0.2, 0.5], [0.46, 0.82], [0.8, 1]];

  function create(canvas, heads, app) {
    let lanes = [], since = 0, open = -1, open_at = 0, shares = [1, 1, 1, 1], from = [1, 1, 1, 1];

    const buttons = COLUMNS.map(([name, note], i) => {
      const b = document.createElement("button"), title = document.createElement("b"), line = document.createElement("span");
      b.type = "button"; title.textContent = name; line.textContent = note; b.append(title, line); b.title = "Phóng to cột này";
      b.addEventListener("click", () => { from = shares.slice(); open = open === i ? -1 : i; open_at = performance.now(); buttons.forEach((e, k) => e.setAttribute("aria-expanded", k === open)); app.changed(); });
      b.setAttribute("aria-expanded", false); heads.append(b); return b;
    });

    function load(traces, readers, now) {
      lanes = traces.map((trace, n) => {
        const t = { ...trace }, get = readers[n];
        t.input = get("input"); t.feature = get("feature"); t.odds = get("probabilities");
        t.around = t.kind === "cnn15" ? get("neighbours") : null;
        t.maps = [];
        for (let i = 0; t.directory["encoder" + i]; i++) { const [rows, columns] = t.directory["encoder" + i].shape; t.maps.push({ rows, columns, image: heat(get("encoder" + i), rows, columns) }); }
        t.bands = [];
        for (let i = 0; i < t.layers; i++) {
          const [rows, columns] = t.directory["sequence" + i].shape, values = get("sequence" + i);
          t.bands.push({ rows, columns, image: heat(values, rows, columns) });
          if (i === 0) { const own = new Uint8Array(rows); for (let r = 0; r < rows; r++) own[r] = values[r * columns + t.position - t.first]; t.vector = heat(own, rows, 1); }
        }
        return t;
      });
      since = now;
    }

    /* Returns true while something still moves. */
    function draw(now, still, left) {
      if (!lanes.length) return false;
      const { context: c, w, h } = Draw.fit(canvas), p = still ? 1 : clamp((now - since) / LONG, 0, 1), q = still ? 1 : ease((now - open_at) / 550);
      const goal = [0, 1, 2, 3].map((i) => open < 0 ? 1 : i === open ? 2.6 : 0.62);
      shares = goal.map((v, i) => mix(from[i], v, q));
      const gap = 40, area = w - left - 28 - gap * 3, total = shares.reduce((a, b) => a + b, 0);
      const wide = shares.map((v) => area * v / total);
      heads.style.gridTemplateColumns = wide.map((v) => `${v}px`).join(" "); heads.style.columnGap = gap + "px";
      c.clearRect(0, 0, w, h);
      const top = heads.offsetHeight + 8, foot = 24, between = 26, each = (h - top - foot * lanes.length - between * (lanes.length - 1)) / lanes.length;
      lanes.forEach((t, n) => {
        const y = top + n * (each + foot + between);
        label(c, t, n, y, each, left, p);
        let x = left;
        wide.forEach((cw, k) => {
          const s = clamp((p - SPANS[k][0]) / (SPANS[k][1] - SPANS[k][0]), 0, 1), r = { x, y, w: cw, h: each };
          c.save(); c.globalAlpha = ease(s * 5);
          const kind = t.kind === "resnet" ? [filter, encoder, context, decide] : [around, fifteen, bothWays, decide];
          if (s > 0) kind[k](c, t, r, s);
          c.restore();
          if (k < 3) link(c, x + cw + 8, y + each / 2, gap - 16, clamp((p - SPANS[k][1] + 0.04) / 0.05, 0, 1));
          x += cw + gap;
        });
      });
      return p < 1 || q < 1;
    }
    function link(c, x, y, w, q) {
      if (q <= 0) return;
      c.strokeStyle = c.fillStyle = MARK; c.lineWidth = 2; c.beginPath(); c.moveTo(x, y); c.lineTo(x + (w - 7) * q, y); c.stroke();
      if (q === 1) { c.beginPath(); c.moveTo(x + w, y); c.lineTo(x + w - 9, y - 5); c.lineTo(x + w - 9, y + 5); c.fill(); }
    }
    function label(c, t, n, y, h, left, p) {
      const info = app.model(t.index), best = t.odds.indexOf(Math.max(...t.odds)), size = clamp(left * 0.085, 17, 27);
      text(c, info.name, 28, y + size * 0.8, { size, weight: 720 });
      const lines = info.summary.split(", ");
      lines.forEach((v, i) => text(c, v, 28, y + size * 0.8 + 22 + i * 19, { size: 14.5, color: SOFT }));
      if (p > 0.92) {
        const at = y + Math.min(h - 26, size * 0.8 + 22 + lines.length * 19 + 28), wrong = app.label(t.position) >= 0 && app.label(t.position) !== best;
        text(c, app.names[best], 28, at, { size: size * 0.92, weight: 680 });
        if (app.label(t.position) >= 0) text(c, wrong ? `Lệch, chuyên gia chấm ${app.codes[app.label(t.position)]}` : "Khớp chuyên gia", 28, at + 21, { size: 14.5, weight: 600, color: wrong ? "#C2320F" : SOFT });
      }
    }

    function sheet(c, r) { c.fillStyle = "#FFFFFF"; c.fillRect(r.x, r.y, r.w, r.h); }
    function grid(c, r) {
      c.strokeStyle = "#E3E8F4"; c.lineWidth = 1; c.beginPath();
      for (let s = r.w > 420 ? 1 : 5; s < 30; s += r.w > 420 ? 1 : 5) { const x = Math.round(r.x + r.w * s / 30) + 0.5; c.moveTo(x, r.y); c.lineTo(x, r.y + r.h); }
      c.stroke();
    }
    function caption(c, r, value, side) { text(c, value, side === "right" ? r.x + r.w : r.x, r.y + r.h + 18, { size: 14, color: SOFT, align: side || "left" }); }
    function limit(...arrays) {
      let top = 0;
      for (const a of arrays) for (let i = 0; i < a.length; i++) top = Math.max(top, Math.abs(a[i]));
      return [25, 50, 75, 100, 150, 200, 300, 400, 600, 800].find((v) => v >= top) || Math.ceil(top / 100) * 100;
    }
    function scaleBar(c, r, top) {
      const value = top >= 100 ? 50 : top >= 50 ? 25 : 10, size = value / top * r.h / 2, y = r.y + r.h - 8;
      c.fillStyle = "rgba(255,255,255,.85)"; c.fillRect(r.x + 4, y - Math.max(size, 14) - 3, 62, Math.max(size, 14) + 6);
      c.strokeStyle = INK; c.lineWidth = 2; c.beginPath(); c.moveTo(r.x + 9, y); c.lineTo(r.x + 9, y - size); c.stroke();
      text(c, `${value} µV`, r.x + 15, y - size / 2 + 5, { size: 13, weight: 600 });
    }

    /* Raw (pale) and filtered (ink) on the same axes. */
    function filter(c, t, r, p) {
      const raw = app.raw(t.position), top = limit(raw, t.input), x = (i) => r.x + i / 3000 * r.w, y = (v) => r.y + r.h / 2 - v / top * r.h / 2 * 0.96;
      sheet(c, r); grid(c, r);
      const cut = Math.round(ease(p) * 3000);
      signal(c, raw, 0, 3000, x, y, "#AEB9D8", 1.2); signal(c, t.input, 0, cut, x, y, INK, r.w > 500 ? 1.6 : 1.2);
      scaleBar(c, r, top); caption(c, r, r.w > 330 ? "Nhạt: EEG gốc. Đậm: đã lọc 0,5–30 Hz" : "Đã lọc 0,5–30 Hz");
    }
    /* The baseline receives three raw epochs. */
    function around(c, t, r, p) {
      const parts = [0, 1, 2].map((i) => t.around.subarray(i * 3000, i * 3000 + 3000)), top = limit(...parts), each = (r.h - 12) / 3;
      parts.forEach((part, i) => {
        const a = { x: r.x, y: r.y + i * (each + 6), w: r.w, h: each };
        sheet(c, a); grid(c, a);
        signal(c, part, 0, Math.round(ease(p) * 3000), (n) => a.x + n / 3000 * a.w, (v) => a.y + a.h / 2 - v / top * a.h / 2 * 0.95, i === 1 ? INK : FAINT, 1.1);
        if (r.w > 330) { c.fillStyle = "rgba(255,255,255,.85)"; c.fillRect(a.x + 4, a.y + 4, 82, 18); text(c, ["Đoạn trước", "Đoạn này", "Đoạn sau"][i], a.x + 8, a.y + 18, { size: 13, weight: i === 1 ? 700 : 520 }); }
      });
      caption(c, r, r.w > 230 ? "Đoạn trước, này, sau, không lọc" : "Ba đoạn, không lọc");
    }

    /* Four ResNet stages to scale: width is time steps, height is channels. */
    function encoder(c, t, r, p) {
      const maps = t.maps, gap = clamp(r.w * 0.03, 5, 18), slim = clamp(r.w * 0.05, 9, 26), steps = maps.reduce((s, m) => s + m.columns, 0);
      const unit = (r.w - gap * maps.length - slim) / steps, most = Math.max(...maps.map((m) => m.rows)), big = r.w > 480, high = r.h - (big ? 22 : 0);
      let x = r.x;
      c.imageSmoothingEnabled = true;
      maps.forEach((m, i) => {
        const w = m.columns * unit, hh = high * m.rows / most, y = r.y + high - hh, q = ease(p * 5.2 - i);
        if (q > 0) {
          c.drawImage(m.image, 0, 0, Math.max(1, m.columns * q), m.rows, x, y, w * q, hh); c.strokeStyle = RULE; c.lineWidth = 1; c.strokeRect(x, y, w * q, hh);
          if (big) text(c, w > 118 ? `${m.rows} kênh × ${m.columns}` : `${m.rows} × ${m.columns}`, x, r.y + high + 17, { size: 13, color: SOFT });
        }
        x += w + gap;
      });
      const q = ease(p * 5.2 - 4);
      if (q > 0) { c.globalAlpha *= q; c.imageSmoothingEnabled = false; c.drawImage(t.vector, x, r.y, slim, high); c.strokeStyle = MARK; c.lineWidth = 2; c.strokeRect(x, r.y, slim, high); }
      caption(c, r, r.w > 230 ? "ResNet-1D, ra 128 đặc trưng" : "128 đặc trưng");
    }
    /* Fifteen small networks, five probabilities each. Features are ordered current, previous, next. */
    function fifteen(c, t, r, p) {
      const rows = [1, 0, 2], cw = r.w / 5, ch = r.h / 3, g = clamp(cw * 0.1, 3, 12);
      rows.forEach((source, i) => {
        for (let n = 0; n < 5; n++) {
          const x = r.x + n * cw, y = r.y + i * ch, w = cw - (n < 4 ? g : 0), h = ch - (i < 2 ? g : 0), q = ease(p * 4 - (i * 5 + n) * 0.18);
          c.fillStyle = "#FFFFFF"; c.fillRect(x, y, w, h);
          for (let k = 0; k < 5; k++) {
            const v = t.feature[source * 25 + n * 5 + k], b = (w - 8) / 5;
            c.fillStyle = app.colors[k]; c.fillRect(x + 4 + k * b + 1, y + h - 3 - (h - 8) * v * q, b - 2, Math.max(1, (h - 8) * v * q));
          }
          if (r.w > 480) text(c, `CNN ${app.codes[n]}`, x + 6, y + 16, { size: 12.5, color: SOFT });
        }
      });
      caption(c, r, r.w > 230 ? "15 CNN × 5 xác suất = 75 số" : "15 CNN, 75 số");
    }

    /* TCN: features below, six blocks above. The dark region is the exact receptive field of this epoch. */
    function context(c, t, r, p) {
      const bands = t.bands, count = bands.length, gap = 3, ribbon = 12, each = (r.h - ribbon - 5 - gap * (count - 1)) / count, span = t.reach * 2 + 1, cell = r.w / span;
      const first = t.first - t.position + t.reach, centre = r.x + (t.reach + 0.5) * cell, halves = [];
      for (let k = count - 1, half = 0; k >= 0; k--) { halves[k] = half; half += 2 * Math.pow(2, k - 1); }
      const base = c.globalAlpha, fade = ease((p - 0.72) * 4), edge = (k) => (halves[k] + 0.5) * cell;
      c.imageSmoothingEnabled = true;
      bands.forEach((b, k) => {
        const y = r.y + (count - 1 - k) * (each + gap), q = ease(p * (count + 2.4) - k);
        if (q <= 0) return;
        c.globalAlpha = base * q * mix(1, 0.22, fade); c.drawImage(b.image, r.x + first * cell, y, b.columns * cell, each);
        c.save(); c.beginPath(); c.rect(Math.max(r.x, centre - edge(k)), y, Math.min(edge(k) * 2, r.w), each); c.clip(); c.globalAlpha = base * q;
        c.drawImage(b.image, r.x + first * cell, y, b.columns * cell, each); c.restore();
        if (r.w > 480) { c.globalAlpha = base * q; const name = k ? `Khối ${k}` : "Đặc trưng", wide = k ? 48 : 68; c.fillStyle = "rgba(245,247,252,.9)"; c.fillRect(r.x + 2, y + each / 2 - 9, wide + 6, 18); text(c, name, r.x + 6, y + each / 2 + 5, { size: 13 }); }
      });
      c.globalAlpha = base * fade; c.strokeStyle = MARK; c.lineWidth = 1.8;
      for (const s of [-1, 1]) {
        c.beginPath();
        for (let k = 0; k < count; k++) {
          const y = r.y + (count - 1 - k) * (each + gap), x = clamp(centre + s * edge(k), r.x + first * cell, r.x + (first + bands[0].columns) * cell);
          if (k === 0) c.moveTo(x, y + each); else c.lineTo(x, y + each);
          c.lineTo(x, y);
        }
        c.stroke();
      }
      c.globalAlpha = base;
      app.ribbon(c, t.index, r.x + first * cell, r.y + r.h - ribbon, bands[0].columns * cell, ribbon, t.first, bands[0].columns);
      c.fillStyle = MARK; c.fillRect(centre - 1, r.y + r.h - ribbon - 4, 2, ribbon + 8);
      const minutes = Math.round(t.reach / 2);
      caption(c, r, r.w > 230 ? `TCN nhìn ${minutes} phút mỗi phía` : `TCN, ±${minutes} phút`);
    }
    /* BiLSTM: hidden states of both directions over the whole night, meeting at this epoch. */
    function bothWays(c, t, r, p) {
      const gap = 5, ribbon = 12, each = (r.h - ribbon - 5 - gap * 2) / 3, cell = r.w / t.bands[0].columns, centre = r.x + (t.position + 0.5) * cell, q = ease(p * 1.15), base = c.globalAlpha;
      c.imageSmoothingEnabled = true;
      [2, 1, 0].forEach((k, i) => {
        const y = r.y + i * (each + gap), b = t.bands[k];
        c.save(); c.globalAlpha = base * (k ? 0.16 : 1); c.drawImage(b.image, r.x, y, r.w, each); c.globalAlpha = base; c.beginPath();
        if (k === 1) c.rect(r.x, y, (centre + cell / 2 - r.x) * q, each);
        else { const w = (r.x + r.w - centre + cell / 2) * q; c.rect(r.x + r.w - w, y, w, each); }
        c.clip(); c.drawImage(b.image, r.x, y, r.w, each); c.restore();
        if (r.w > 480) { const name = ["75 số mỗi đoạn", "Đọc từ đầu đêm", "Đọc ngược từ cuối"][k]; c.fillStyle = "rgba(245,247,252,.9)"; c.fillRect(r.x + 2, y + 4, 132, 19); text(c, name, r.x + 7, y + 18, { size: 13 }); }
      });
      c.fillStyle = MARK; c.fillRect(centre - 1, r.y - 3, 2, r.h + 7);
      app.ribbon(c, t.index, r.x, r.y + r.h - ribbon, r.w, ribbon, 0, t.bands[0].columns);
      caption(c, r, r.w > 230 ? "BiLSTM đọc cả đêm, hai chiều" : "BiLSTM, cả đêm");
    }

    /* The five softmax outputs. */
    function decide(c, t, r, p) {
      const row = r.h / 5, size = clamp(row * 0.42, 13, 20), side = size * 2.6 + 4, end = size * 3.1 + 8, wide = r.w - side - end, best = t.odds.indexOf(Math.max(...t.odds));
      app.order.forEach((s, i) => {
        const y = r.y + row * i, q = ease(p * 1.6 - i * 0.08), strong = s === best;
        text(c, app.codes[s], r.x, y + row / 2 + size * 0.35, { size, weight: strong ? 760 : 520, color: strong ? INK : SOFT });
        c.fillStyle = "#E6EBF6"; c.fillRect(r.x + side, y + row * 0.2, wide, row * 0.6);
        c.fillStyle = app.colors[s]; c.fillRect(r.x + side, y + row * 0.2, Math.max(1.5, wide * t.odds[s] * q), row * 0.6);
        text(c, app.percent(t.odds[s]), r.x + r.w, y + row / 2 + size * 0.35, { size: size * 0.95, weight: strong ? 760 : 520, color: strong ? INK : SOFT, align: "right" });
      });
    }
    return { load, draw, replay: (now) => { since = now; }, get traces() { return lanes; }, clear() { lanes = []; } };
  }
  return { create };
})();
