/* Follow one 30 s epoch through the model. Every picture is a real activation of this epoch,
   captured while the model ran; colours are scaled per layer. */
"use strict";
window.Inside = (function () {
  const { clamp, mix, ease, text, signal, heat } = Draw;
  const INK = "#17204A", PAPER = "#E9EEF7", SOFT = "#B7C2E4";
  const LONG = [3600, 4600, 5200, 2200];

  function steps(t, app) {
    const near = t.reach ? `${t.reach} đoạn mỗi phía, tức ${Math.round(t.reach / 2)} phút trước và sau` : "cả đêm theo hai chiều";
    const chosen = app.names[app.predicted(t.position)];
    if (t.kind === "resnet") return [
      ["Lọc tín hiệu", "Bộ lọc 0,5–30 Hz bỏ dao động quá chậm và quá nhanh. Nét nhạt là tín hiệu gốc, nét đậm là tín hiệu mô hình nhận."],
      ["Mã hóa hình dạng sóng", "Bốn tầng ResNet-1D rút 3.000 mẫu thành 128 đặc trưng. Càng vào sâu, trục thời gian càng ngắn. Ô sáng là kênh phản ứng mạnh."],
      ["Nhìn sang các đoạn lân cận", `Sáu khối TCN ghép đặc trưng của đoạn này với ${near}. Phần sáng là vùng có thể ảnh hưởng tới kết quả.`],
      ["Chọn giai đoạn", `Năm xác suất cộng lại bằng 100%. Mô hình chọn giai đoạn cao nhất: ${chosen}.`]];
    return [
      ["Ba đoạn tín hiệu gốc", "Mô hình đối chứng nhận tín hiệu không lọc của đoạn liền trước, đoạn này và đoạn liền sau."],
      ["Mười lăm mạng CNN", "Mỗi mạng chuyên về một giai đoạn và trả ra năm xác suất. Tổng cộng 75 số mô tả đoạn này."],
      ["Đọc cả đêm hai chiều", "BiLSTM đọc chuỗi 75 số từ đầu đêm tới và từ cuối đêm lui, rồi gặp nhau ở đoạn đang xem."],
      ["Chọn giai đoạn", `Năm xác suất cộng lại bằng 100%. Mô hình chọn giai đoạn cao nhất: ${chosen}.`]];
  }

  function create(canvas, app) {
    let t = null, maps = [], bands = [], vector = null, step = 0, since = 0, held = false;

    function load(trace, get) {
      t = trace;
      t.input = get("input"); t.feature = get("feature"); t.odds = get("probabilities");
      t.around = t.kind === "cnn15" ? get("neighbours") : null;
      maps = [];
      for (let i = 0; t.directory["encoder" + i]; i++) {
        const [rows, columns] = t.directory["encoder" + i].shape;
        maps.push({ rows, columns, image: heat(get("encoder" + i), rows, columns) });
      }
      bands = [];
      for (let i = 0; i < t.layers; i++) {
        const [rows, columns] = t.directory["sequence" + i].shape, values = get("sequence" + i);
        bands.push({ rows, columns, image: heat(values, rows, columns) });
        if (i === 0) {
          const own = new Uint8Array(rows);
          for (let r = 0; r < rows; r++) own[r] = values[r * columns + t.position - t.first];
          vector = heat(own, rows, 1);
        }
      }
    }
    function go(index, now, hold) { step = clamp(index, 0, 3); since = now; held = !!hold; }
    /* Returns true while something still moves. */
    function draw(now, still) {
      if (!t) return false;
      const { context: c, w, h } = Draw.fit(canvas);
      c.clearRect(0, 0, w, h);
      let p = still ? 1 : clamp((now - since) / LONG[step], 0, 1);
      const area = { x: 30, y: Math.max(18, h * 0.06), w: w - 74, h: h - Math.max(36, h * 0.12) };
      (t.kind === "resnet" ? [filter, encoder, context, decide] : [around, fifteen, bothWays, decide])[step](c, area, p);
      if (p >= 1 && !held && !still && step < 3 && now - since > LONG[step] + 1500) { go(step + 1, now); app.stepped(step); return true; }
      return p < 1 || (!held && !still && step < 3);
    }

    function sheet(c, r) { c.fillStyle = PAPER; c.fillRect(r.x, r.y, r.w, r.h); }
    function secondsAxis(c, r, color) {
      for (let s = 0; s <= 30; s += 5) text(c, s === 30 ? "30 giây" : String(s), r.x + r.w * s / 30, r.y + r.h + 18, { size: 13, color, align: s === 0 ? "left" : s === 30 ? "right" : "center" });
    }
    function limit(...arrays) {
      let top = 0;
      for (const a of arrays) for (let i = 0; i < a.length; i++) top = Math.max(top, Math.abs(a[i]));
      return [25, 50, 75, 100, 150, 200, 300, 400, 600, 800].find((v) => v >= top) || Math.ceil(top / 100) * 100;
    }
    function scaleBar(c, r, top, color) {
      const value = top >= 100 ? 50 : top >= 50 ? 25 : 10, size = value / top * r.h / 2, y = r.y + r.h - 12;
      c.strokeStyle = color; c.lineWidth = 2; c.beginPath(); c.moveTo(r.x + 12, y); c.lineTo(r.x + 12, y - size); c.stroke();
      text(c, `${value} µV`, r.x + 19, y - size / 2 + 5, { size: 13, color, weight: 600 });
    }

    /* 1. Raw and filtered on the same axes; the filtered line follows the sweep. */
    function filter(c, a, p) {
      const raw = app.raw(t.position), top = limit(raw, t.input), r = { x: a.x, y: a.y, w: a.w, h: a.h - 24 };
      sheet(c, r); grid(c, r);
      const x = (i) => r.x + i / 3000 * r.w, y = (v) => r.y + r.h / 2 - v / top * r.h / 2 * 0.96;
      const cut = Math.round(ease(p) * 3000);
      signal(c, raw, 0, 3000, x, y, "#8C97BC", 1.1);
      signal(c, t.input, 0, cut, x, y, INK, 1.7);
      if (p < 1) { c.fillStyle = "#F2B84B"; c.fillRect(x(cut) - 1.5, r.y, 3, r.h); }
      scaleBar(c, r, top, INK); secondsAxis(c, r, SOFT);
    }
    function grid(c, r) {
      c.strokeStyle = "#CBD5EA"; c.lineWidth = 1; c.beginPath();
      for (let s = 1; s < 30; s++) { const x = Math.round(r.x + r.w * s / 30) + 0.5; c.moveTo(x, r.y); c.lineTo(x, r.y + r.h); }
      c.stroke();
    }

    /* 2. The four stages, drawn to scale: width is time steps, height is channels. */
    function encoder(c, a, p) {
      const strip = { x: a.x, y: a.y, w: a.w, h: Math.max(44, a.h * 0.17) };
      sheet(c, strip);
      const top = limit(t.input);
      signal(c, t.input, 0, 3000, (i) => strip.x + i / 3000 * strip.w, (v) => strip.y + strip.h / 2 - v / top * strip.h / 2 * 0.94, INK, 1.2);
      const y0 = strip.y + strip.h + 22, high = a.y + a.h - y0 - 44, gap = Math.max(16, a.w * 0.028), vectorWide = Math.max(16, a.w * 0.026);
      const steps = maps.reduce((s, m) => s + m.columns, 0), unit = (a.w - gap * maps.length - vectorWide) / steps, most = Math.max(...maps.map((m) => m.rows));
      let x = a.x;
      maps.forEach((m, i) => {
        const w = m.columns * unit, hh = high * m.rows / most, y = y0 + high - hh, q = ease(p * 5.4 - i);
        if (q <= 0) return void (x += w + gap);
        c.imageSmoothingEnabled = false;
        c.drawImage(m.image, 0, 0, Math.max(1, m.columns * q), m.rows, x, y, w * q, hh);
        if (q < 1) { c.fillStyle = "#F2B84B"; c.fillRect(x + w * q - 1, y - 4, 3, hh + 8); }
        c.globalAlpha = q;
        text(c, w > 105 ? `${m.rows} kênh, ${m.columns} bước` : `${m.rows} × ${m.columns}`, x, y0 + high + 20, { size: 13.5, color: SOFT });
        c.globalAlpha = 1; x += w + gap;
      });
      const q = ease(p * 5.4 - 4.2);
      if (q > 0) {
        c.globalAlpha = q; c.drawImage(vector, x, y0, vectorWide, high); c.strokeStyle = "#F2B84B"; c.lineWidth = 2; c.strokeRect(x - 2, y0 - 2, vectorWide + 4, high + 4);
        text(c, "128 số", x + vectorWide + 2, y0 + high + 20, { size: 13.5, color: "#F3F6FF", weight: 650, align: "right" }); c.globalAlpha = 1;
      }
    }

    /* 3. TCN: features below, six blocks above. The lit region is the exact receptive field. */
    function context(c, a, p) {
      const count = bands.length, foot = 44, side = 76, r = { x: a.x + side, y: a.y, w: a.w - side, h: a.h - foot }, gap = 5;
      const each = (r.h - gap * (count - 1)) / count, span = t.reach * 2 + 1, cell = r.w / span;
      const first = t.first - t.position + t.reach, centre = r.x + (t.reach + 0.5) * cell;
      const halves = [];
      for (let k = count - 1, half = 0; k >= 0; k--) { halves[k] = half; half += 2 * Math.pow(2, k - 1); }
      c.imageSmoothingEnabled = false;
      const fade = ease((p - 0.72) * 4);
      bands.forEach((b, k) => {
        const y = r.y + (count - 1 - k) * (each + gap), q = ease(p * (count + 2.4) - k);
        if (q <= 0) return;
        const wide = (halves[k] + 0.5) * cell;
        c.save(); c.globalAlpha = q * mix(1, 0.2, fade);
        c.drawImage(b.image, r.x + first * cell, y, b.columns * cell, each); c.restore();
        c.save(); c.beginPath(); c.rect(Math.max(r.x, centre - wide), y, Math.min(wide * 2, r.w), each); c.clip(); c.globalAlpha = q;
        c.drawImage(b.image, r.x + first * cell, y, b.columns * cell, each); c.restore();
        text(c, k ? `Khối ${k}` : "Đặc trưng", r.x - 10, y + each / 2 + 5, { size: 13.5, color: k ? SOFT : "#F3F6FF", align: "right" });
      });
      if (p > 0.72) {
        c.strokeStyle = `rgba(242,184,75,${fade})`; c.lineWidth = 2; c.beginPath();
        for (const s of [-1, 1]) for (let k = 0; k < count; k++) {
          const y = r.y + (count - 1 - k) * (each + gap), x = clamp(centre + s * (halves[k] + 0.5) * cell, r.x + first * cell, r.x + (first + bands[0].columns) * cell);
          if (k === 0) c.moveTo(x, y + each); else c.lineTo(x, y + each);
          c.lineTo(x, y);
        }
        c.stroke();
      }
      const y = r.y + r.h + 7;
      app.ribbon(c, r.x + first * cell, y, bands[0].columns * cell, 9, t.first, bands[0].columns);
      for (const m of [-60, -30, 0, 30, 60]) if (centre + m * 2 * cell >= r.x + first * cell - 1 && centre + m * 2 * cell <= r.x + (first + bands[0].columns) * cell + 1) text(c, m ? `${m > 0 ? "+" : "−"}${Math.abs(m)} phút` : "đoạn này", centre + m * 2 * cell, y + 29, { size: 13.5, color: m ? SOFT : "#F2B84B", align: "center", weight: m ? 500 : 700 });
    }

    /* 4. The five softmax outputs. */
    function decide(c, a, p) {
      const order = app.order, best = t.odds.indexOf(Math.max(...t.odds)), row = a.h / 5, label = Math.min(220, a.w * 0.3);
      order.forEach((s, i) => {
        const y = a.y + row * i, q = ease(p * 1.6 - i * 0.08), value = t.odds[s], size = clamp(row * 0.34, 15, 30);
        text(c, app.names[s], a.x + label - 18, y + row / 2 + size * 0.35, { size, align: "right", weight: s === best ? 720 : 500, color: s === best ? "#F3F6FF" : SOFT });
        const wide = a.w - label - 90;
        c.fillStyle = "#1B2550"; c.fillRect(a.x + label, y + row * 0.26, wide, row * 0.48);
        c.fillStyle = app.colors[s]; c.fillRect(a.x + label, y + row * 0.26, Math.max(1.5, wide * value * q), row * 0.48);
        c.globalAlpha = q; text(c, app.percent(value), a.x + label + wide + 14, y + row / 2 + size * 0.35, { size, weight: s === best ? 720 : 500 }); c.globalAlpha = 1;
      });
    }

    /* Baseline model, step 1: the three epochs it receives. */
    function around(c, a, p) {
      const parts = [0, 1, 2].map((i) => t.around.subarray(i * 3000, i * 3000 + 3000)), top = limit(...parts), each = (a.h - 24 - 20) / 3;
      parts.forEach((part, i) => {
        const r = { x: a.x + 94, y: a.y + i * (each + 10), w: a.w - 94, h: each };
        c.globalAlpha = i === 1 ? 1 : 0.72; sheet(c, r); grid(c, r); c.globalAlpha = 1;
        signal(c, part, 0, Math.round(ease(p) * 3000), (n) => r.x + n / 3000 * r.w, (v) => r.y + r.h / 2 - v / top * r.h / 2 * 0.95, INK, 1.4);
        text(c, ["Đoạn trước", "Đoạn này", "Đoạn sau"][i], r.x - 12, r.y + r.h / 2 + 5, { size: 14.5, align: "right", weight: i === 1 ? 700 : 500, color: i === 1 ? "#F3F6FF" : SOFT });
        if (i === 2) { scaleBar(c, r, top, INK); secondsAxis(c, r, SOFT); }
      });
    }
    /* Step 2: features are ordered current, previous, next; five networks each; five probabilities each. */
    function fifteen(c, a, p) {
      const rows = [1, 0, 2], side = 94, cw = (a.w - side) / 5, ch = (a.h - 30) / 3;
      rows.forEach((source, r) => {
        text(c, ["Đoạn trước", "Đoạn này", "Đoạn sau"][r], a.x + side - 12, a.y + 30 + ch * (r + 0.5), { size: 14.5, align: "right", weight: r === 1 ? 700 : 500, color: r === 1 ? "#F3F6FF" : SOFT });
        for (let n = 0; n < 5; n++) {
          const x = a.x + side + n * cw, y = a.y + 30 + r * ch, q = ease(p * 4 - (r * 5 + n) * 0.18), w = cw - 16, h = ch - 14;
          if (r === 0) text(c, `Mạng ${app.codes[n]}`, x + w / 2, a.y + 14, { size: 14, align: "center", color: SOFT });
          c.fillStyle = "#1B2550"; c.fillRect(x, y, w, h);
          for (let k = 0; k < 5; k++) {
            const v = t.feature[source * 25 + n * 5 + k], b = (w - 20) / 5;
            c.fillStyle = app.colors[k]; c.fillRect(x + 10 + k * b + 2, y + h - 6 - (h - 14) * v * q, b - 4, Math.max(1, (h - 14) * v * q));
          }
        }
      });
    }
    /* Step 3: hidden states of both directions over the whole night. */
    function bothWays(c, a, p) {
      const side = 94, r = { x: a.x + side, y: a.y, w: a.w - side, h: a.h - 40 }, gap = 8, each = (r.h - gap * 2) / 3;
      const cell = r.w / bands[0].columns, centre = r.x + (t.position + 0.5) * cell, q = ease(p * 1.15);
      c.imageSmoothingEnabled = true;
      const names = ["Chiều lui", "Chiều tới", "75 số"], source = [2, 1, 0];
      source.forEach((k, i) => {
        const y = r.y + i * (each + gap), b = bands[k];
        c.save(); c.beginPath();
        if (k === 1) c.rect(r.x, y, (centre + cell / 2 - r.x) * q, each);
        else if (k === 2) { const w = (r.x + r.w - centre + cell / 2) * q; c.rect(r.x + r.w - w, y, w, each); }
        else c.rect(r.x, y, r.w, each);
        c.save(); c.globalAlpha = k ? 0.14 : 1; c.drawImage(b.image, r.x, y, r.w, each); c.restore();
        c.clip(); c.drawImage(b.image, r.x, y, r.w, each); c.restore();
        text(c, names[i], r.x - 12, y + each / 2 + 5, { size: 14.5, align: "right", color: SOFT });
      });
      c.fillStyle = "#F2B84B"; c.fillRect(centre - 1, r.y - 6, 2, r.h + 14);
      app.ribbon(c, r.x, r.y + r.h + 9, r.w, 9, 0, bands[0].columns);
      text(c, "đoạn này", clamp(centre, r.x + 32, r.x + r.w - 32), r.y + r.h + 36, { size: 13.5, align: "center", color: "#F2B84B", weight: 700 });
    }
    return { load, go, draw, steps: () => steps(t, app), get step() { return step; }, get trace() { return t; }, clear() { t = null; } };
  }
  return { create };
})();
