/* In-browser MNIST CNN: preprocessing + inference in plain JS (no dependencies).
   Mirrors src/mnist_dl/preprocess.py and src/mnist_dl/models.py (CNN). */
(function (root) {
  const MEAN = 0.1307, STD = 0.3081;

  // ---- preprocessing: grayscale (size*size, 0..255, white-on-black) -> Float32Array(784) ----
  function resize(src, sw, sh, dw, dh) {            // bilinear (up) / area average (down)
    const out = new Float32Array(dw * dh), fx = sw / dw, fy = sh / dh;
    for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) {
      let sum = 0, wsum = 0;
      if (fx >= 1) {                                  // downscale: weighted box
        const x0 = x * fx, x1 = (x + 1) * fx, y0 = y * fy, y1 = (y + 1) * fy;
        for (let j = Math.floor(y0); j < Math.min(sh, Math.ceil(y1)); j++) {
          const wy = Math.min(j + 1, y1) - Math.max(j, y0);
          for (let i = Math.floor(x0); i < Math.min(sw, Math.ceil(x1)); i++) {
            const w = wy * (Math.min(i + 1, x1) - Math.max(i, x0));
            sum += w * src[j * sw + i]; wsum += w;
          }
        }
        out[y * dw + x] = sum / wsum;
      } else {                                        // upscale: bilinear
        const sx = Math.min(sw - 1, Math.max(0, (x + .5) * fx - .5)), sy = Math.min(sh - 1, Math.max(0, (y + .5) * fy - .5));
        const i = Math.floor(sx), j = Math.floor(sy), i2 = Math.min(sw - 1, i + 1), j2 = Math.min(sh - 1, j + 1);
        const ax = sx - i, ay = sy - j;
        out[y * dw + x] = (1 - ay) * ((1 - ax) * src[j * sw + i] + ax * src[j * sw + i2]) +
                          ay * ((1 - ax) * src[j2 * sw + i] + ax * src[j2 * sw + i2]);
      }
    }
    return out;
  }

  function preprocess(gray, size) {
    let x0 = size, x1 = -1, y0 = size, y1 = -1, count = 0;
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (gray[y * size + x] > 30) {
      count++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    if (count < 10) return null;                      // blank
    const w = x1 - x0 + 1, h = y1 - y0 + 1, crop = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) crop[y * w + x] = gray[(y0 + y) * size + x0 + x];
    const s = 20 / Math.max(w, h), nw = Math.max(1, Math.round(w * s)), nh = Math.max(1, Math.round(h * s));
    const small = resize(crop, w, h, nw, nh), c = new Float32Array(784);
    const ox = Math.floor((28 - nw) / 2), oy = Math.floor((28 - nh) / 2);
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) c[(oy + y) * 28 + ox + x] = small[y * nw + x];
    let m = 0, mx = 0, my = 0;                        // centre of mass -> shift to (14,14)
    for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) { const v = c[y * 28 + x]; m += v; mx += v * x; my += v * y; }
    const dx = 14 - mx / m, dy = 14 - my / m, out = new Float32Array(784);
    for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {   // bilinear shift (like scipy order=1)
      const sx = x - dx, sy = y - dy, i = Math.floor(sx), j = Math.floor(sy), ax = sx - i, ay = sy - j;
      const g = (a, b) => (a < 0 || b < 0 || a > 27 || b > 27) ? 0 : c[b * 28 + a];
      out[y * 28 + x] = (1 - ay) * ((1 - ax) * g(i, j) + ax * g(i + 1, j)) + ay * ((1 - ax) * g(i, j + 1) + ax * g(i + 1, j + 1));
    }
    for (let k = 0; k < 784; k++) out[k] = (Math.min(1, Math.max(0, out[k] / 255)) - MEAN) / STD;
    return out;
  }

  // ---- model ----
  function conv(inp, cin, h, w, W, B, cout) {         // 3x3 valid conv + ReLU
    const oh = h - 2, ow = w - 2, out = new Float32Array(cout * oh * ow);
    for (let o = 0; o < cout; o++) for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
      let s = B[o];
      for (let c = 0; c < cin; c++) for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++)
        s += W[((o * cin + c) * 3 + ky) * 3 + kx] * inp[(c * h + y + ky) * w + x + kx];
      out[(o * oh + y) * ow + x] = s > 0 ? s : 0;
    }
    return out;
  }
  function pool(inp, c, h, w) {                       // 2x2 max pool (floor)
    const oh = h >> 1, ow = w >> 1, out = new Float32Array(c * oh * ow);
    for (let k = 0; k < c; k++) for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
      const b = (k * h + 2 * y) * w + 2 * x;
      out[(k * oh + y) * ow + x] = Math.max(inp[b], inp[b + 1], inp[b + w], inp[b + w + 1]);
    }
    return out;
  }
  function linear(inp, W, B, nin, nout, relu) {
    const out = new Float32Array(nout);
    for (let o = 0; o < nout; o++) { let s = B[o]; for (let i = 0; i < nin; i++) s += W[o * nin + i] * inp[i]; out[o] = relu && s < 0 ? 0 : s; }
    return out;
  }
  function loadWeights(buf) {
    const f = new Float32Array(buf); let p = 0;
    const take = n => f.subarray(p, p += n);
    return { c1w: take(288), c1b: take(32), c2w: take(18432), c2b: take(64),
             f1w: take(204800), f1b: take(128), f2w: take(1280), f2b: take(10) };
  }
  function predict(x, w) {                            // x: Float32Array(784) -> probabilities[10]
    let a = conv(x, 1, 28, 28, w.c1w, w.c1b, 32); a = pool(a, 32, 26, 26);
    a = conv(a, 32, 13, 13, w.c2w, w.c2b, 64);    a = pool(a, 64, 11, 11);
    const logits = linear(linear(a, w.f1w, w.f1b, 1600, 128, true), w.f2w, w.f2b, 128, 10, false);
    const mx = Math.max(...logits), e = Array.from(logits, v => Math.exp(v - mx)), z = e.reduce((s, v) => s + v, 0);
    return e.map(v => v / z);
  }

  const api = { preprocess, loadWeights, predict };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.MnistCNN = api;
})(typeof self !== 'undefined' ? self : this);
