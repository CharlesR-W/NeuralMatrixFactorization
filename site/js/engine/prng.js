// mulberry32 streams, bit-identical to nmf/prng.py (site/data/README.md, conventions.prng).
//   Rng(seed, stream) starts at state 16*seed + stream; uniform = uint32 / 2^32;
//   normal = sqrt(-2 ln(1 - u1)) cos(2 pi u2) (two uniforms per normal, sine partner discarded);
//   permutation = Fisher-Yates from the top.

export const STREAM_W = 1;
export const STREAM_M = 2;
export const STREAM_ORDER = 3;
export const STREAM_DATA = 4;
export const STREAM_SHUFFLE = 5;

export class Rng {
  constructor(seed, stream = 0) {
    this.a = (16 * seed + stream) >>> 0;
  }
  uint32() {
    this.a = (this.a + 0x6D2B79F5) >>> 0;
    const a = this.a;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = ((t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t);
    return (t ^ (t >>> 14)) >>> 0;
  }
  random() {
    return this.uint32() / 4294967296;
  }
  normal(n) {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const u1 = this.random();
      const u2 = this.random();
      out[i] = Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2);
    }
    return out;
  }
  permutation(n) {
    const p = new Int32Array(n);
    for (let i = 0; i < n; i++) p[i] = i;
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(this.random() * (i + 1));
      const tmp = p[i]; p[i] = p[j]; p[j] = tmp;
    }
    return p;
  }
}
