/* Shared drawing helpers. Signals are drawn from the recorded samples only. */
"use strict";
window.Draw = (function () {
  const RATE = 100;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const mix = (a, b, t) => a + (b - a) * t;
  const ease = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
  const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const css = (c, a = 1) => `rgba(${c.map((v) => Math.round(v)).join(",")},${a})`;

  function fit(canvas) {
    const ratio = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
    const pw = Math.max(1, Math.round(w * ratio)), ph = Math.max(1, Math.round(h * ratio));
    if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    return { context, w, h };
  }
  function text(c, value, x, y, o = {}) {
    c.font = `${o.weight || 520} ${o.size || 14}px Archivo, sans-serif`;
    c.fillStyle = o.color || "#F3F6FF"; c.textAlign = o.align || "left"; c.textBaseline = o.base || "alphabetic";
    c.fillText(value, x, y);
  }

  /* Draw samples [from, to) of a signal. x(sample) and y(microvolt) are both linear.
     Close up, every sample is a vertex. Zoomed out, each column of a fixed sample grid shows its
     true minimum and maximum, so no peak is lost and nothing shimmers while the paper moves. */
  function signal(c, data, from, to, x, y, color, width) {
    from = Math.max(0, Math.floor(from)); to = Math.min(data.length, Math.ceil(to));
    if (to - from < 2) return;
    const perPixel = 1 / (x(1) - x(0));
    c.beginPath(); c.strokeStyle = color; c.lineWidth = width; c.lineJoin = "round";
    if (perPixel <= 4) {
      c.moveTo(x(from), y(data[from]));
      for (let i = from + 1; i < to; i++) c.lineTo(x(i), y(data[i]));
    } else {
      const step = Math.pow(2, Math.floor(Math.log2(perPixel)));
      let started = false;
      for (let start = Math.floor(from / step) * step; start < to; start += step) {
        let low = Infinity, high = -Infinity, lowAt = 0, highAt = 0;
        for (let i = Math.max(from, start), end = Math.min(to, start + step); i < end; i++) {
          const v = data[i];
          if (v < low) { low = v; lowAt = i; }
          if (v > high) { high = v; highAt = i; }
        }
        if (high === -Infinity) continue;
        const first = lowAt < highAt ? [lowAt, low] : [highAt, high], second = lowAt < highAt ? [highAt, high] : [lowAt, low];
        if (!started) { c.moveTo(x(first[0]), y(first[1])); started = true; } else c.lineTo(x(first[0]), y(first[1]));
        c.lineTo(x(second[0]), y(second[1]));
      }
    }
    c.stroke();
  }

  /* One layer as a picture: rows are channels, columns are time. One hue, dark to light. */
  const RAMP = [[23, 32, 78], [58, 84, 176], [126, 168, 236], [236, 245, 255]];
  function heat(values, rows, columns) {
    const canvas = document.createElement("canvas");
    canvas.width = columns; canvas.height = rows;
    const c = canvas.getContext("2d"), image = c.createImageData(columns, rows);
    for (let i = 0; i < rows * columns; i++) {
      const t = values[i] / 255 * 3, k = Math.min(2, Math.floor(t)), f = t - k;
      for (let j = 0; j < 3; j++) image.data[i * 4 + j] = mix(RAMP[k][j], RAMP[k + 1][j], f);
      image.data[i * 4 + 3] = 255;
    }
    c.putImageData(image, 0, 0);
    return canvas;
  }

  /* Colour of the sky at a clock time (hours). Top and horizon. */
  const SKY = [
    [0, "#0B1236", "#33459A"], [4, "#0D1640", "#3D50A6"], [5.3, "#16265E", "#7D6BB0"], [6.2, "#274079", "#D98E86"], [7, "#2F568F", "#F0BE8E"],
    [8.5, "#2C5C98", "#A9C8E2"], [16, "#2C5C98", "#A9C8E2"], [18, "#2B4785", "#E2A27C"], [19.5, "#1F2B66", "#B0607F"], [21, "#111A48", "#3B3A80"], [24, "#0B1236", "#33459A"],
  ].map(([h, a, b]) => [h, rgb(a), rgb(b)]);
  function sky(hour) {
    hour = ((hour % 24) + 24) % 24;
    let k = 0;
    while (SKY[k + 1][0] < hour) k++;
    const f = (hour - SKY[k][0]) / (SKY[k + 1][0] - SKY[k][0]);
    return [1, 2].map((s) => SKY[k][s].map((v, i) => mix(v, SKY[k + 1][s][i], f)));
  }
  return { RATE, clamp, mix, ease, rgb, css, fit, text, signal, heat, sky };
})();
