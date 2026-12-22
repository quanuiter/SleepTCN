/* Shared drawing helpers. Signals are drawn from the recorded samples only. */
"use strict";
window.Draw = (function () {
  const RATE = 100, INK = "#121A3A", PAGE = "#F5F7FC";
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const mix = (a, b, t) => a + (b - a) * t;
  const ease = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
  const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const blend = (a, b, t) => a.map((v, i) => mix(v, b[i], t));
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
    c.font = `${o.weight || 520} ${o.size || 14}px Archivo, sans-serif`; c.fontStretch = o.stretch || "normal";
    c.fillStyle = o.color || INK; c.textAlign = o.align || "left"; c.textBaseline = o.base || "alphabetic";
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

  /* One hue from paper to ink: darker always means more. Used for the spectrogram and activations. */
  const RAMP = ["#FFFFFF", "#D3DEF3", "#90A8DC", "#4A5EB0", "#121A3A"].map(rgb);
  function shade(t) {
    t = clamp(t, 0, 1) * (RAMP.length - 1);
    const k = Math.min(RAMP.length - 2, Math.floor(t));
    return blend(RAMP[k], RAMP[k + 1], t - k);
  }
  const TONES = Array.from({ length: 256 }, (_, i) => shade(i / 255));
  /* One layer as a picture: rows are channels, columns are time. */
  function heat(values, rows, columns) {
    const canvas = document.createElement("canvas");
    canvas.width = columns; canvas.height = rows;
    const c = canvas.getContext("2d"), image = c.createImageData(columns, rows);
    for (let i = 0; i < rows * columns; i++) {
      const tone = TONES[values[i]];
      for (let j = 0; j < 3; j++) image.data[i * 4 + j] = tone[j];
      image.data[i * 4 + 3] = 255;
    }
    c.putImageData(image, 0, 0);
    return canvas;
  }

  return { RATE, INK, PAGE, clamp, mix, ease, rgb, css, blend, shade, fit, text, signal, heat };
})();
