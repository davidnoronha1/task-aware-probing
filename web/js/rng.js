// Seeded PRNG (sfc32) with Gaussian draws, standing in for numpy.random.Generator.
export class Rng {
  constructor(seed = 1) {
    let s = (seed >>> 0) ^ 0x9e3779b9;
    const mix = () => { s = Math.imul(s ^ (s >>> 16), 0x85ebca6b); s = Math.imul(s ^ (s >>> 13), 0xc2b2ae35); return (s ^= s >>> 16) >>> 0; };
    this.a = mix(); this.b = mix(); this.c = mix(); this.d = mix();
    this.spare = null;
    for (let i = 0; i < 12; i++) this.random();
  }

  random() {
    const t = (((this.a + this.b) | 0) + this.d) | 0;
    this.d = (this.d + 1) | 0;
    this.a = this.b ^ (this.b >>> 9);
    this.b = (this.c + (this.c << 3)) | 0;
    this.c = (this.c << 21) | (this.c >>> 11);
    this.c = (this.c + t) | 0;
    return (t >>> 0) / 4294967296;
  }

  normal(mu = 0, sigma = 1) {
    if (this.spare !== null) { const z = this.spare; this.spare = null; return mu + sigma * z; }
    let u, v, s;
    do { u = 2 * this.random() - 1; v = 2 * this.random() - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
    const f = Math.sqrt(-2 * Math.log(s) / s);
    this.spare = v * f;
    return mu + sigma * u * f;
  }

  int(n) { return Math.floor(this.random() * n); }
}
