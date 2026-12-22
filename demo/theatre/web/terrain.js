/* The night as a landscape. Each ridge is the measured power spectrum of one 30 s epoch:
   time runs along the night, frequency (square-root scale) across it. Height grows with power in dB. */
"use strict";
window.Terrain = (function () {
  const COMMON = `#version 300 es
    precision highp float;
    uniform mat4 u_matrix; uniform vec4 u_scale; /* time, frequency, height, first time */
    uniform vec2 u_shift; uniform float u_reveal, u_intro, u_count, u_wave;
    uniform vec3 u_eye, u_palette[6];
    in vec3 a_point; in vec2 a_stage;
    out vec3 v_world, v_color; out float v_height, v_index, v_depth;
    void main() {
      float born = clamp(u_reveal - a_point.x, 0.0, 1.0);
      float rise = smoothstep(0.0, 1.0, clamp((u_intro * 1.35 - a_point.x / u_count) * 3.0, 0.0, 1.0));
      /* The newest epoch ends in a wall at the playhead, standing on the ground. */
      float along = min(a_point.x, u_reveal);
      vec3 p = vec3((along - u_scale.w) * u_scale.x, a_point.z * u_scale.z * born * rise, -a_point.y * u_scale.y);
      v_world = p; v_height = a_point.z * rise * born; v_index = along;
      v_color = a_point.x < u_wave ? u_palette[int(a_stage.y)] : u_palette[int(a_stage.x)];
      v_depth = distance(p, u_eye);
      gl_Position = u_matrix * vec4(p, 1.0);
      gl_Position.xy += u_shift * gl_Position.w;
    }`;
  const FRAGMENT = `#version 300 es
    precision highp float;
    uniform float u_reveal, u_lines, u_lineAlpha, u_glow; uniform vec3 u_fog; uniform vec2 u_fogRange;
    in vec3 v_world, v_color; in float v_height, v_index, v_depth;
    out vec4 color;
    void main() {
      if (v_index > u_reveal) discard;
      float fog = smoothstep(u_fogRange.x, u_fogRange.y, v_depth);
      float h = clamp(v_height, 0.0, 1.0);
      if (u_lines > 0.5) {
        vec3 c = mix(v_color, vec3(1.0), 0.55 * h * h);
        color = vec4(mix(c, u_fog, fog), u_lineAlpha * (0.25 + 0.75 * h) * (1.0 - fog));
      } else {
        vec3 n = normalize(cross(dFdx(v_world), dFdy(v_world)));
        if (n.y < 0.0) n = -n;
        float light = 0.62 + 0.5 * dot(n, normalize(vec3(0.55, 0.6, 0.35)));
        vec3 c = mix(vec3(0.050, 0.075, 0.185), v_color, min(1.0, u_glow + 0.80 * smoothstep(0.08, 0.85, h)));
        color = vec4(mix(c * light, u_fog, fog), 1.0);
      }
    }`;

  function multiply(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return o;
  }
  const minus = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const unit = (a) => { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; };

  /* A camera described by what it frames, so that a far, flat view and a close, deep one can be blended. */
  function camera(v, aspect) {
    const half = Math.tan(v.fov / 2), distance = v.width / 2 / half;
    const ce = Math.cos(v.elevation), eye = [
      v.target[0] + distance * ce * Math.sin(v.azimuth), v.target[1] + distance * Math.sin(v.elevation),
      v.target[2] + distance * ce * Math.cos(v.azimuth)];
    const z = unit(minus(eye, v.target)), x = unit(cross([0, 1, 0], z)), y = cross(z, x);
    const look = new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
    const near = Math.max(distance * 0.05, distance - v.range), far = distance + v.range;
    const projection = new Float32Array([1 / half, 0, 0, 0, 0, aspect / half, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0]);
    return { matrix: multiply(projection, look), eye, distance };
  }

  function create(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: false, preserveDrawingBuffer: true });
    if (!gl) return null;
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, COMMON], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source); gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.bindAttribLocation(program, 0, "a_point"); gl.bindAttribLocation(program, 1, "a_stage");
    gl.linkProgram(program); gl.useProgram(program);
    const at = {};
    for (const name of ["matrix", "scale", "shift", "reveal", "intro", "count", "wave", "eye", "palette", "lines", "lineAlpha", "glow", "fog", "fogRange"])
      at[name] = gl.getUniformLocation(program, "u_" + name);
    const points = gl.createBuffer(), stages = gl.createBuffer(), faces = gl.createBuffer(), lines = gl.createBuffer();
    let count = 0, bins = 0;

    return {
      camera,
      load(heights, n, f) {
        /* Both frequency edges get one extra vertex on the ground, which closes the sides. */
        const spectrum = f; f += 2; count = n; bins = f;
        const p = new Float32Array(n * f * 3), quad = new Uint32Array(Math.max(0, n - 1) * (f - 1) * 6), line = new Uint32Array(n * (spectrum - 1) * 2);
        let a = 0, b = 0, c = 0;
        for (let i = 0; i < n; i++) for (let j = 0; j < f; j++) {
          const k = i * f + j, own = Math.max(0, Math.min(spectrum - 1, j - 1)), ground = j === 0 || j === f - 1;
          p[a++] = i; p[a++] = own / (spectrum - 1); p[a++] = ground ? 0 : heights[i * spectrum + own];
          if (!ground && j < f - 2) { line[c++] = k; line[c++] = k + 1; }
          if (j + 1 < f && i + 1 < n) { quad.set([k, k + 1, k + f, k + 1, k + f + 1, k + f], b); b += 6; }
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, points); gl.bufferData(gl.ARRAY_BUFFER, p, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, faces); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, quad, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, lines); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, line, gl.STATIC_DRAW);
      },
      paint(before, after) {
        const s = new Uint8Array(count * bins * 2);
        for (let i = 0; i < count; i++) for (let j = 0; j < bins; j++) {
          const k = (i * bins + j) * 2;
          s[k] = before[i] < 0 ? 5 : before[i]; s[k + 1] = after[i] < 0 ? 5 : after[i];
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, stages); gl.bufferData(gl.ARRAY_BUFFER, s, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.UNSIGNED_BYTE, false, 0, 0);
      },
      draw(o) {
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        if (!count) return;
        gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
        gl.uniformMatrix4fv(at.matrix, false, o.matrix); gl.uniform4fv(at.scale, o.scale); gl.uniform2fv(at.shift, o.shift);
        gl.uniform1f(at.reveal, o.reveal); gl.uniform1f(at.intro, o.intro); gl.uniform1f(at.count, count); gl.uniform1f(at.wave, o.wave);
        gl.uniform3fv(at.eye, o.eye); gl.uniform1f(at.glow, o.glow); gl.uniform3fv(at.palette, o.palette); gl.uniform3fv(at.fog, o.fog); gl.uniform2fv(at.fogRange, o.fogRange);
        const first = Math.max(0, Math.min(count - 1, Math.floor(o.first))), last = Math.max(first, Math.min(count - 1, Math.ceil(o.reveal)));
        gl.disable(gl.BLEND); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 2);
        gl.uniform1f(at.lines, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, faces);
        if (last > first) gl.drawElements(gl.TRIANGLES, (last - first) * (bins - 1) * 6, gl.UNSIGNED_INT, first * (bins - 1) * 24);
        gl.disable(gl.POLYGON_OFFSET_FILL);
        gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniform1f(at.lines, 1); gl.uniform1f(at.lineAlpha, o.lineAlpha);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, lines);
        gl.drawElements(gl.LINES, (last - first + 1) * (bins - 3) * 2, gl.UNSIGNED_INT, first * (bins - 3) * 8);
      },
    };
  }
  return { create, camera };
})();
