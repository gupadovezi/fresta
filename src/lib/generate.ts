import { mulberry32, randn } from "./process";

export type FnId = "onda" | "lombada" | "degrau" | "polinomio";
export type NoiseId = "cresce" | "plano" | "pontas";
export type FamilyId = "gauss" | "t" | "skew";

export type Spec = {
  fn: FnId;
  noise: NoiseId;
  family: FamilyId;
  n: number;
  gap: boolean;
  seed: number;
  dataLo: number;
  dataHi: number;
  viewPad: number;
};

export type Sample = {
  x: number[];
  y: number[];
};

export const PRESETS: Record<"buraco" | "poucos" | "cheio" | "fora", Spec> = {
  buraco: {
    fn: "onda",
    noise: "cresce",
    family: "gauss",
    n: 80,
    gap: true,
    seed: 7,
    dataLo: -2,
    dataHi: 2,
    viewPad: 0.75,
  },
  poucos: {
    fn: "onda",
    noise: "cresce",
    family: "gauss",
    n: 21,
    gap: false,
    seed: 3,
    dataLo: -2,
    dataHi: 2,
    viewPad: 0.85,
  },
  cheio: {
    fn: "onda",
    noise: "cresce",
    family: "gauss",
    n: 200,
    gap: false,
    seed: 11,
    dataLo: -2,
    dataHi: 2,
    viewPad: 0.55,
  },
  fora: {
    fn: "lombada",
    noise: "plano",
    family: "gauss",
    n: 48,
    gap: false,
    seed: 5,
    dataLo: -1,
    dataHi: 1,
    viewPad: 1.7,
  },
};

export function fOf(fn: FnId, x: number): number {
  switch (fn) {
    case "onda":
      return 0.92 * Math.sin(1.05 * x + 0.4) + 0.22 * Math.sin(3.05 * x + 0.2);
    case "lombada":
      return (
        1.15 * Math.exp(-0.5 * ((x - 0.75) / 0.55) ** 2) -
        0.85 * Math.exp(-0.5 * ((x + 0.95) / 0.62) ** 2)
      );
    case "degrau":
      return 0.95 * Math.tanh(1.7 * x);
    case "polinomio":
      return 0.11 * x ** 3 - 0.45 * x;
  }
}

export function sOf(noise: NoiseId, x: number, lo: number, hi: number): number {
  const u = (x - lo) / Math.max(hi - lo, 1e-6);
  const t = Math.tanh(x / 1.15);
  switch (noise) {
    case "cresce":
      return 0.055 + 0.3 * u;
    case "plano":
      return 0.16;
    case "pontas":
      return 0.06 + 0.3 * t * t;
  }
}

export function gapInterval(lo: number, hi: number): [number, number] {
  const w = hi - lo;
  return [lo + w * 0.3, lo + w * 0.58];
}

export function generateSample(spec: Spec): Sample {
  const rand = mulberry32(spec.seed >>> 0);
  const segs = segments(spec.dataLo, spec.dataHi, spec.gap);
  const lengths = segs.map(([a, b]) => b - a);
  const total = lengths.reduce((s, v) => s + v, 0);
  const counts = lengths.map((len) => Math.max(2, Math.round((spec.n * len) / total)));
  while (counts.reduce((s, v) => s + v, 0) > spec.n) {
    let k = 0;
    for (let i = 1; i < counts.length; i++) if (counts[i] > counts[k]) k = i;
    if (counts[k] <= 2) break;
    counts[k] -= 1;
  }
  while (counts.reduce((s, v) => s + v, 0) < spec.n) {
    let k = 0;
    for (let i = 1; i < counts.length; i++) if (lengths[i] > lengths[k]) k = i;
    counts[k] += 1;
  }

  const x: number[] = [];
  const y: number[] = [];
  segs.forEach(([a, b], s) => {
    const count = counts[s];
    const spacing = (b - a) / Math.max(count - 1, 1);
    for (let i = 0; i < count; i++) {
      const t = count === 1 ? 0.5 : i / (count - 1);
      let px = a + t * (b - a);
      if (i !== 0 && i !== count - 1) px += (rand() - 0.5) * spacing * 0.15;
      px = Math.min(b, Math.max(a, px));
      const fx = fOf(spec.fn, px);
      const sx = sOf(spec.noise, px, spec.dataLo, spec.dataHi);
      x.push(px);
      y.push(fx + sx * unitNoise(spec.family, rand));
    }
  });
  return { x, y };
}

function segments(lo: number, hi: number, gap: boolean): Array<[number, number]> {
  if (!gap || !(hi > lo)) return [[lo, hi]];
  const [a, b] = gapInterval(lo, hi);
  const segs: Array<[number, number]> = [];
  if (a > lo + 1e-6) segs.push([lo, a]);
  if (hi > b + 1e-6) segs.push([b, hi]);
  return segs.length ? segs : [[lo, hi]];
}

function unitNoise(family: FamilyId, rand: () => number): number {
  if (family === "gauss") return randn(rand);
  if (family === "skew") return -Math.log(Math.max(rand(), 1e-12)) - 1;
  let chi = 0;
  for (let k = 0; k < 3; k++) {
    const z = randn(rand);
    chi += z * z;
  }
  const z = randn(rand);
  return z / Math.sqrt(chi / 3) / Math.sqrt(3);
}

export function findGaps(xs: number[], minWidth: number): Array<[number, number]> {
  if (xs.length < 4) return [];
  const s = xs.slice().sort((a, b) => a - b);
  const diffs: number[] = [];
  for (let i = 1; i < s.length; i++) {
    const d = s[i] - s[i - 1];
    if (d > 1e-8) diffs.push(d);
  }
  if (!diffs.length) return [];
  const sorted = diffs.slice().sort((a, b) => a - b);
  const med = sorted[sorted.length >> 1];
  const cut = Math.max(minWidth, med * 4.5);
  const gaps: Array<[number, number]> = [];
  for (let i = 1; i < s.length; i++) {
    if (s[i] - s[i - 1] > cut) gaps.push([s[i - 1], s[i]]);
  }
  return gaps;
}
