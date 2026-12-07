/**
 * Heteroscedastic Student-t process, conditioned exactly on the points
 * on the page. This is the classical object that EpICL's head emits in
 * one forward pass for a whole table (Braun, Jordan, Bach and Holzmüller,
 * arXiv:2612.04473). Here it is one-dimensional and fit on the spot.
 *
 * Kernel: RBF. Noise: a Nadaraya–Watson smooth of the leave-one-out
 * residual variance, so the noise can grow with x or bunch up where the
 * drawing is fuzzy, and it saturates outside the data. Kernel
 * hyperparameters maximise the Gaussian marginal likelihood. A shared
 * Student-t scale κ then widens or shrinks the law from the size of the
 * context residuals.
 *
 * Epistemic variance is the posterior variance of the latent function.
 * Aleatoric variance is the noise. A new label has both.
 */

export const NU = 6;
export const MAX_FIT = 90;
const GRID_DEFAULT = 96;

export type FitInput = {
  x: number[];
  y: number[];
  lo: number;
  hi: number;
  grid?: number;
};

export type Aggregate = {
  xs: number[];
  center: number;
  count: number;
  jointHalf: number;
  indepHalf: number;
};

export type FitOk = {
  status: "ok";
  xs: number[];
  mean: number[];
  se: number[];
  sa: number[];
  st: number[];
  loE: number[];
  hiE: number[];
  loT: number[];
  hiT: number[];
  draws: number[][];
  kappa: number;
  df: number;
  n: number;
  used: number;
  ms: number;
  lengthscale: number;
  next: { x: number; se: number } | null;
  outside: { x: number; se: number } | null;
  aggregate: Aggregate | null;
  bayes: number;
};

export type FitResult =
  | FitOk
  | { status: "need-points" | "flat" | "unstable"; n: number };

type Model = {
  logL: number;
  logV: number;
  noise: Float64Array;
  target: Float64Array;
  bw2: number;
  floor: number;
  cap: number;
  L: Float64Array;
  alpha: Float64Array;
  yMean: number;
  jitter: number;
};

export function fitProcess(input: FitInput): FitResult {
  const t0 = performance.now();
  try {
    const result = fitInner(input);
    if (result.status === "ok") result.ms = performance.now() - t0;
    return result;
  } catch {
    return { status: "unstable", n: input.x?.length ?? 0 };
  }
}

function fitInner(input: FitInput): FitResult {
  const paired = clean(input.x, input.y);
  const nAll = paired.x.length;
  if (nAll < 2) return { status: "need-points", n: nAll };
  const yMeanAll = mean(paired.y);
  let syAll = 0;
  for (const v of paired.y) syAll += (v - yMeanAll) ** 2;
  syAll = Math.sqrt(syAll / paired.y.length);
  const spanAll = extent(paired.x);
  if (syAll < 1e-6 || spanAll < 1e-4) return { status: "flat", n: nAll };

  const sub = subsample(paired.x, paired.y, MAX_FIT);
  const x = sub.x;
  const y = sub.y;
  const n = x.length;
  const yMean = mean(y);
  const yc = new Float64Array(n);
  for (let i = 0; i < n; i++) yc[i] = y[i] - yMean;
  let sy = 0;
  for (let i = 0; i < n; i++) sy += yc[i] * yc[i];
  sy = Math.sqrt(sy / n);
  const span = Math.max(extent(x), 1e-3);
  const med = medianSpacing(x);
  const jitter = 1e-6 * sy * sy;
  const floor = (0.045 * sy) ** 2;
  const cap = (2.4 * sy) ** 2;
  const bounds = lengthBounds(med, span);

  const homo = fitHomoscedastic(x, yc, sy, jitter, bounds);
  if (!homo) return { status: "unstable", n: nAll };

  let logL = homo.logL;
  let logV = homo.logV;
  let target = looTarget(homo.alpha, homo.inv, n, floor, cap);
  let bw = bandwidth(logL, span);
  let noise = noiseOn(x, x, target, bw * bw, floor, cap);

  for (let round = 0; round < 2; round++) {
    const next = fitGivenNoise(x, yc, noise, logL, logV, sy, jitter, bounds, round === 0);
    if (!next) return { status: "unstable", n: nAll };
    logL = next.logL;
    logV = next.logV;
    target = looTarget(next.alpha, next.inv, n, floor, cap);
    bw = bandwidth(logL, span);
    noise = noiseOn(x, x, target, bw * bw, floor, cap);
  }

  const final = fitGivenNoise(x, yc, noise, logL, logV, sy, jitter, bounds, false);
  if (!final) return { status: "unstable", n: nAll };

  const model: Model = {
    logL: final.logL,
    logV: final.logV,
    noise,
    target,
    bw2: bw * bw,
    floor,
    cap,
    L: final.L,
    alpha: final.alpha,
    yMean,
    jitter,
  };

  const gridN = clampInt(input.grid ?? GRID_DEFAULT, 48, 140);
  const lo = Math.min(input.lo, input.hi);
  const hi = Math.max(input.lo, input.hi);
  if (!(hi > lo)) return { status: "unstable", n: nAll };

  return predict(model, x, yc, sub, nAll, lo, hi, gridN, spanAll, paired);
}

function predict(
  model: Model,
  x: number[],
  yc: Float64Array,
  sub: { x: number[]; y: number[] },
  nAll: number,
  lo: number,
  hi: number,
  gridN: number,
  spanAll: number,
  all: { x: number[]; y: number[] },
): FitResult {
  const n = x.length;
  const T = gridN;
  const xs = new Array<number>(T);
  for (let t = 0; t < T; t++) xs[t] = lo + ((hi - lo) * t) / (T - 1);

  const ell = Math.exp(model.logL);
  const v2 = Math.exp(2 * model.logV);
  const invEll2 = 1 / (ell * ell);
  const kern = (a: number, b: number) => v2 * Math.exp(-0.5 * (a - b) * (a - b) * invEll2);

  const Ks = new Float64Array(T * n);
  const W = new Float64Array(T * n);
  const col = new Float64Array(n);
  const rhs = new Float64Array(n);
  for (let t = 0; t < T; t++) {
    for (let p = 0; p < n; p++) {
      rhs[p] = kern(xs[t], x[p]);
      Ks[t * n + p] = rhs[p];
    }
    solveInto(model.L, n, rhs, col);
    for (let p = 0; p < n; p++) W[t * n + p] = col[p];
  }

  const mean = new Array<number>(T);
  const gammaDiag = new Float64Array(T);
  for (let t = 0; t < T; t++) {
    let m = 0;
    let quad = 0;
    const row = t * n;
    for (let p = 0; p < n; p++) {
      m += Ks[row + p] * model.alpha[p];
      quad += Ks[row + p] * W[row + p];
    }
    mean[t] = model.yMean + m;
    gammaDiag[t] = Math.max(0, v2 - quad);
  }

  let beta = 0;
  for (let i = 0; i < n; i++) beta += yc[i] * model.alpha[i];
  const df = NU + n;
  const kappa = Math.max((NU + beta - 2) / (NU + n - 2), 1e-4);
  const factor = studentFactor(df);

  const se = new Array<number>(T);
  const sa = new Array<number>(T);
  const st = new Array<number>(T);
  const loE = new Array<number>(T);
  const hiE = new Array<number>(T);
  const loT = new Array<number>(T);
  const hiT = new Array<number>(T);
  for (let t = 0; t < T; t++) {
    const s2 = noiseAt(xs[t], x, model);
    const se2 = kappa * gammaDiag[t];
    const sa2 = kappa * s2;
    const seS = Math.sqrt(se2);
    const saS = Math.sqrt(sa2);
    const stS = Math.sqrt(se2 + sa2);
    se[t] = seS;
    sa[t] = saS;
    st[t] = stS;
    const he = seS * factor;
    const ht = stS * factor;
    loE[t] = mean[t] - he;
    hiE[t] = mean[t] + he;
    loT[t] = mean[t] - ht;
    hiT[t] = mean[t] + ht;
  }

  const draws = sampleDraws(xs, x, mean, Ks, W, v2, invEll2, kappa, n, T, hashPoints(all.x, all.y));

  const hullLo = Math.min(...all.x);
  const hullHi = Math.max(...all.x);
  const margin = Math.max(spanAll * 0.02, medLike(all.x) * 1.5);

  let next: { x: number; se: number } | null = null;
  let outside: { x: number; se: number } | null = null;
  let bestIn = -1;
  let bestOut = -1;
  const inside: number[] = [];
  for (let t = 0; t < T; t++) {
    if (xs[t] < hullLo - 1e-9 || xs[t] > hullHi + 1e-9) {
      if (bestOut < 0 || se[t] > se[bestOut]) bestOut = t;
      continue;
    }
    inside.push(t);
    const interior = xs[t] > hullLo + margin && xs[t] < hullHi - margin;
    if (interior && (bestIn < 0 || se[t] > se[bestIn])) bestIn = t;
  }
  if (bestIn >= 0) next = { x: xs[bestIn], se: se[bestIn] };
  if (bestOut >= 0) outside = { x: xs[bestOut], se: se[bestOut] };

  let bayes = 0;
  let bayesN = 0;
  for (const t of inside) {
    bayes += sa[t] * sa[t];
    bayesN++;
  }
  if (bayesN) bayes /= bayesN;

  const aggregate = buildAggregate(xs, x, se, next, model, v2, invEll2, kappa, factor, n);

  return {
    status: "ok",
    xs,
    mean,
    se,
    sa,
    st,
    loE,
    hiE,
    loT,
    hiT,
    draws,
    kappa,
    df,
    n: nAll,
    used: sub.x.length,
    ms: 0,
    lengthscale: ell,
    next,
    outside,
    aggregate,
    bayes,
  };
}

function buildAggregate(
  xs: number[],
  x: number[],
  se: number[],
  next: { x: number; se: number } | null,
  model: Model,
  v2: number,
  invEll2: number,
  kappa: number,
  factor: number,
  n: number,
): Aggregate | null {
  if (!next) return null;
  const ell = Math.exp(model.logL);
  const dx = xs.length > 1 ? xs[1] - xs[0] : ell;
  let center = 0;
  let best = Infinity;
  for (let t = 0; t < xs.length; t++) {
    const d = Math.abs(xs[t] - next.x);
    if (d < best) {
      best = d;
      center = t;
    }
  }
  const step = Math.max(1, Math.round((0.2 * ell) / Math.max(dx, 1e-6)));
  const picks: number[] = [];
  for (const k of [-2, -1, 0, 1, 2]) {
    const t = center + k * step;
    if (t >= 0 && t < xs.length && se[t] >= se[center] * 0.55) picks.push(t);
  }
  const uniq = [...new Set(picks)];
  if (uniq.length < 3) return null;
  const m = uniq.length;
  const cov = new Float64Array(m * m);
  const rhs = new Float64Array(n);
  const col = new Float64Array(n);
  const rows = uniq.map((t) => {
    for (let p = 0; p < n; p++) rhs[p] = v2 * Math.exp(-0.5 * (xs[t] - x[p]) ** 2 * invEll2);
    solveInto(model.L, n, rhs, col);
    return { k: Float64Array.from(rhs), w: Float64Array.from(col), t };
  });
  for (let i = 0; i < m; i++) {
    for (let j = 0; j <= i; j++) {
      let dot = 0;
      for (let p = 0; p < n; p++) dot += rows[i].k[p] * rows[j].w[p];
      const kss = v2 * Math.exp(-0.5 * (xs[rows[i].t] - xs[rows[j].t]) ** 2 * invEll2);
      const g = Math.max(0, kss - dot);
      const noise = i === j ? noiseAt(xs[rows[i].t], x, model) : 0;
      const c = kappa * (g + noise);
      cov[i * m + j] = c;
      cov[j * m + i] = c;
    }
  }
  let joint = 0;
  let indep = 0;
  for (let i = 0; i < m; i++) {
    indep += cov[i * m + i];
    for (let j = 0; j < m; j++) joint += cov[i * m + j];
  }
  const stdJ = Math.sqrt(Math.max(joint, 0)) / m;
  const stdI = Math.sqrt(Math.max(indep, 0)) / m;
  return {
    xs: uniq.map((t) => xs[t]),
    center: xs[center],
    count: m,
    jointHalf: stdJ * factor,
    indepHalf: stdI * factor,
  };
}

function sampleDraws(
  xs: number[],
  x: number[],
  mean: number[],
  Ks: Float64Array,
  W: Float64Array,
  v2: number,
  invEll2: number,
  kappa: number,
  n: number,
  T: number,
  seed: number,
): number[][] {
  const gamma = new Float64Array(T * T);
  for (let i = 0; i < T; i++) {
    for (let j = 0; j <= i; j++) {
      let dot = 0;
      const ri = i * n;
      const rj = j * n;
      for (let p = 0; p < n; p++) dot += Ks[ri + p] * W[rj + p];
      const kss = v2 * Math.exp(-0.5 * (xs[i] - xs[j]) ** 2 * invEll2);
      const g = kss - dot;
      gamma[i * T + j] = g;
      gamma[j * T + i] = g;
    }
    gamma[i * T + i] = Math.max(gamma[i * T + i], 0) + 1e-8 * v2;
  }
  if (!cholesky(gamma, T)) return [];
  const rand = mulberry32(seed || 1);
  const scale = Math.sqrt(kappa);
  const draws: number[][] = [];
  const z = new Float64Array(T);
  for (let d = 0; d < 5; d++) {
    for (let t = 0; t < T; t++) z[t] = randn(rand);
    const curve = new Array<number>(T);
    for (let i = 0; i < T; i++) {
      let s = 0;
      const row = i * T;
      for (let k = 0; k <= i; k++) s += gamma[row + k] * z[k];
      curve[i] = mean[i] + scale * s;
    }
    draws.push(curve);
  }
  return draws;
}

type FitCore = {
  logL: number;
  logV: number;
  L: Float64Array;
  alpha: Float64Array;
  inv: Float64Array;
  nll: number;
};

function fitHomoscedastic(
  x: number[],
  yc: Float64Array,
  sy: number,
  jitter: number,
  bounds: { min: number; max: number },
): (FitCore & { logS: number }) | null {
  const med = medianSpacing(x);
  const span = Math.max(extent(x), 1e-3);
  const ells = uniquePositive([med * 4, med * 9, span / 10, span / 6, span / 3.4, span / 2]);
  const sigmas = [0.18 * sy, 0.4 * sy];
  let best: FitCore | null = null;
  let bestS = Math.log(0.3 * sy);
  const noise = new Float64Array(x.length);
  for (const ell of ells) {
    for (const sigma of sigmas) {
      const logL = clamp(Math.log(ell), bounds.min, bounds.max);
      const logV = Math.log(0.8 * sy);
      const logS = Math.log(sigma);
      noise.fill(Math.exp(2 * logS));
      const ev = evaluate(x, yc, logL, logV, noise, jitter, false);
      if (!ev) continue;
      if (!best || ev.nll < best.nll) {
        best = { ...ev, logL, logV };
        bestS = logS;
      }
    }
  }
  if (!best) return null;
  const params = [best.logL, best.logV, bestS];
  const lrs = [0.08, 0.08, 0.06];
  adam(params, lrs, 6, (p) => {
    const logL = clamp(p[0], bounds.min, bounds.max);
    const logV = clamp(p[1], Math.log(0.04 * sy), Math.log(6 * sy));
    const logS = clamp(p[2], Math.log(0.03 * sy), Math.log(2.2 * sy));
    p[0] = logL;
    p[1] = logV;
    p[2] = logS;
    noise.fill(Math.exp(2 * logS));
    const ev = evaluate(x, yc, logL, logV, noise, jitter, true);
    if (!ev) return { nll: Infinity, g: [0, 0, 0] };
    return { nll: ev.nll, g: [ev.gLogL, ev.gLogV, ev.gLogS] };
  });
  noise.fill(Math.exp(2 * params[2]));
  const ev = evaluate(x, yc, params[0], params[1], noise, jitter, false);
  if (!ev) return null;
  if (ev.nll > best.nll + 1e-6) {
    return { ...best, logS: bestS };
  }
  return { ...ev, logL: params[0], logV: params[1], logS: params[2] };
}

function fitGivenNoise(
  x: number[],
  yc: Float64Array,
  noiseIn: Float64Array,
  logL0: number,
  logV0: number,
  sy: number,
  jitter: number,
  bounds: { min: number; max: number },
  grid: boolean,
): FitCore | null {
  const noise = Float64Array.from(noiseIn);
  let best: FitCore | null = null;
  const seeds = grid
    ? [-0.6, -0.28, 0, 0.28, 0.55].map((d) => clamp(logL0 + d, bounds.min, bounds.max))
    : [clamp(logL0, bounds.min, bounds.max)];
  for (const logL of seeds) {
    const ev = evaluate(x, yc, logL, logV0, noise, jitter, false);
    if (!ev) continue;
    if (!best || ev.nll < best.nll) best = { ...ev, logL, logV: logV0 };
  }
  if (!best) return null;
  const anchor = best.logL;
  const params = [best.logL, best.logV];
  adam(params, [0.07, 0.07], grid ? 10 : 6, (p) => {
    p[0] = clamp(p[0], Math.max(bounds.min, anchor - 0.7), Math.min(bounds.max, anchor + 0.7));
    p[1] = clamp(p[1], Math.log(0.04 * sy), Math.log(6 * sy));
    const ev = evaluate(x, yc, p[0], p[1], noise, jitter, true);
    if (!ev) return { nll: Infinity, g: [0, 0] };
    return { nll: ev.nll, g: [ev.gLogL, ev.gLogV] };
  });
  const ev = evaluate(x, yc, params[0], params[1], noise, jitter, false);
  if (!ev) return best;
  if (ev.nll > best.nll + 1e-6) return best;
  return { ...ev, logL: params[0], logV: params[1] };
}

export function evaluateNll(
  x: number[],
  y: number[],
  logL: number,
  logV: number,
  noise: number[],
  jitter: number,
): { nll: number; gLogL: number; gLogV: number } | null {
  const yc = Float64Array.from(y);
  const diag = Float64Array.from(noise);
  const ev = evaluate(x, yc, logL, logV, diag, jitter, true);
  if (!ev) return null;
  return { nll: ev.nll, gLogL: ev.gLogL, gLogV: ev.gLogV };
}

function evaluate(
  x: number[],
  yc: Float64Array,
  logL: number,
  logV: number,
  noise: Float64Array,
  jitter: number,
  withGrad: boolean,
): (FitCore & { gLogL: number; gLogV: number; gLogS: number }) | null {
  const n = x.length;
  const S = buildS(x, logL, logV, noise, jitter);
  const work = S.slice();
  if (!cholesky(work, n)) return null;
  const alpha = new Float64Array(n);
  solveInto(work, n, yc, alpha);
  let quad = 0;
  let sumLog = 0;
  for (let i = 0; i < n; i++) {
    quad += yc[i] * alpha[i];
    sumLog += Math.log(work[i * n + i]);
  }
  const nll = 0.5 * quad + sumLog + 0.5 * n * Math.log(2 * Math.PI);
  if (!withGrad) {
    const inv = invert(work, n);
    return { nll, gLogL: 0, gLogV: 0, gLogS: 0, L: work, alpha, inv, logL, logV };
  }
  const inv = invert(work, n);
  const ell = Math.exp(logL);
  const v2 = Math.exp(2 * logV);
  const invEll2 = 1 / (ell * ell);
  let gL = 0;
  let gV = 0;
  let gS = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const dx = x[i] - x[j];
      const rho = dx * dx * invEll2;
      const kij = v2 * Math.exp(-0.5 * rho);
      const q = inv[i * n + j] - alpha[i] * alpha[j];
      gV += q * 2 * kij;
      gL += q * kij * rho;
      if (i === j) gS += q * 2 * noise[i];
    }
  }
  return {
    nll,
    gLogL: 0.5 * gL,
    gLogV: 0.5 * gV,
    gLogS: 0.5 * gS,
    L: work,
    alpha,
    inv,
    logL,
    logV,
  };
}

function adam(
  params: number[],
  lrs: number[],
  steps: number,
  fn: (p: number[]) => { nll: number; g: number[] },
) {
  const m = new Array(params.length).fill(0);
  const v = new Array(params.length).fill(0);
  let bestNll = Infinity;
  const best = params.slice();
  let t = 0;
  for (let s = 0; s < steps; s++) {
    const ev = fn(params);
    if (!Number.isFinite(ev.nll)) break;
    if (ev.nll < bestNll) {
      bestNll = ev.nll;
      for (let i = 0; i < params.length; i++) best[i] = params[i];
    }
    t++;
    for (let i = 0; i < params.length; i++) {
      const g = Math.max(-8, Math.min(8, ev.g[i] ?? 0));
      m[i] = 0.7 * m[i] + 0.3 * g;
      v[i] = 0.9 * v[i] + 0.1 * g * g;
      const mh = m[i] / (1 - 0.7 ** t);
      const vh = v[i] / (1 - 0.9 ** t);
      params[i] -= lrs[i] * mh / (Math.sqrt(vh) + 1e-8);
    }
  }
  const ev = fn(params);
  if (!Number.isFinite(ev.nll) || ev.nll > bestNll) {
    for (let i = 0; i < params.length; i++) params[i] = best[i];
  }
}

function buildS(
  x: number[],
  logL: number,
  logV: number,
  noise: Float64Array,
  jitter: number,
): Float64Array {
  const n = x.length;
  const S = new Float64Array(n * n);
  const ell = Math.exp(logL);
  const v2 = Math.exp(2 * logV);
  const invEll2 = 1 / (ell * ell);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      const dx = x[i] - x[j];
      const kij = v2 * Math.exp(-0.5 * dx * dx * invEll2);
      const val = kij + (i === j ? noise[i] + jitter : 0);
      S[i * n + j] = val;
      S[j * n + i] = val;
    }
  }
  return S;
}

function looTarget(
  alpha: Float64Array,
  inv: Float64Array,
  n: number,
  floor: number,
  cap: number,
): Float64Array {
  const target = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const di = inv[i * n + i];
    const e = Math.abs(di) > 1e-10 ? alpha[i] / di : 0;
    const r2 = Math.min(cap, Math.max(floor, e * e));
    target[i] = Math.log(r2);
  }
  return target;
}

function noiseOn(
  xs: ArrayLike<number>,
  x: number[],
  target: Float64Array,
  bw2: number,
  floor: number,
  cap: number,
): Float64Array {
  const out = new Float64Array(xs.length);
  for (let i = 0; i < xs.length; i++) {
    out[i] = clamp(Math.exp(nw(xs[i], x, target, bw2)), floor, cap);
  }
  return out;
}

function noiseAt(xs: number, x: number[], model: Model): number {
  return clamp(Math.exp(nw(xs, x, model.target, model.bw2)), model.floor, model.cap);
}

function nw(xs: number, x: number[], target: Float64Array, bw2: number): number {
  let num = 0;
  let den = 0;
  let nearest = 0;
  let nearestD = Infinity;
  for (let j = 0; j < x.length; j++) {
    const dx = xs - x[j];
    const d2 = dx * dx;
    if (d2 < nearestD) {
      nearestD = d2;
      nearest = target[j];
    }
    const w = Math.exp(-0.5 * d2 / bw2);
    num += w * target[j];
    den += w;
  }
  if (den < 1e-12) return nearest;
  return num / den;
}

function bandwidth(logL: number, span: number): number {
  const ell = Math.exp(logL);
  return Math.min(span / 5.2, Math.max(span / 12, ell * 1.15));
}

function lengthBounds(med: number, span: number): { min: number; max: number } {
  return {
    min: Math.log(Math.max(med * 0.7, span / 90, 1e-3)),
    max: Math.log(Math.max(span * 1.7, med * 4)),
  };
}

function sampleIndex(i: number, n: number, max: number): number {
  return Math.round((i * (n - 1)) / (max - 1));
}

function subsample(x: number[], y: number[], max: number): { x: number[]; y: number[] } {
  if (x.length <= max) return { x: x.slice(), y: y.slice() };
  const order = x.map((_, i) => i).sort((a, b) => x[a] - x[b] || a - b);
  const xs: number[] = [];
  const ys: number[] = [];
  let last = -1;
  for (let i = 0; i < max; i++) {
    const idx = order[sampleIndex(i, order.length, max)];
    if (idx === last) continue;
    last = idx;
    xs.push(x[idx]);
    ys.push(y[idx]);
  }
  return { x: xs, y: ys };
}

function clean(x: number[], y: number[]): { x: number[]; y: number[] } {
  const xs: number[] = [];
  const ys: number[] = [];
  const n = Math.min(x?.length ?? 0, y?.length ?? 0, 600);
  for (let i = 0; i < n; i++) {
    const a = x[i];
    const b = y[i];
    if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
    if (Math.abs(a) > 1e3 || Math.abs(b) > 1e3) continue;
    xs.push(a);
    ys.push(b);
  }
  return { x: xs, y: ys };
}

function cholesky(a: Float64Array, n: number): boolean {
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = a[i * n + j];
      for (let k = 0; k < j; k++) sum -= a[i * n + k] * a[j * n + k];
      if (i === j) {
        if (!(sum > 1e-14)) return false;
        a[i * n + j] = Math.sqrt(sum);
      } else {
        const diag = a[j * n + j];
        if (!(diag > 0)) return false;
        a[i * n + j] = sum / diag;
      }
    }
  }
  return true;
}

function solveInto(L: Float64Array, n: number, b: ArrayLike<number>, out: Float64Array) {
  for (let i = 0; i < n; i++) {
    let s = b[i];
    const row = i * n;
    for (let k = 0; k < i; k++) s -= L[row + k] * out[k];
    out[i] = s / L[row + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = out[i];
    for (let k = i + 1; k < n; k++) s -= L[k * n + i] * out[k];
    out[i] = s / L[i * n + i];
  }
}

function invert(L: Float64Array, n: number): Float64Array {
  const inv = new Float64Array(n * n);
  const b = new Float64Array(n);
  const col = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    b[j] = 1;
    solveInto(L, n, b, col);
    b[j] = 0;
    for (let i = 0; i < n; i++) inv[i * n + j] = col[i];
  }
  return inv;
}

export function studentQuantile(p: number, nu: number): number {
  const target = Math.min(1 - 1e-8, Math.max(1e-8, p));
  let lo = 0;
  let hi = 2;
  while (studentCdf(hi, nu) < target) hi *= 1.6;
  for (let i = 0; i < 48; i++) {
    const mid = 0.5 * (lo + hi);
    if (studentCdf(mid, nu) < target) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

function studentFactor(df: number): number {
  const q = studentQuantile(0.95, df);
  return q * Math.sqrt(Math.max(df - 2, 0.5) / df);
}

function studentCdf(t: number, nu: number): number {
  const x = nu / (nu + t * t);
  const ib = regularizedBeta(x, nu / 2, 0.5);
  return t >= 0 ? 1 - 0.5 * ib : 0.5 * ib;
}

function regularizedBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const ln =
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x);
  const front = Math.exp(ln);
  if (x < (a + 1) / (a + b + 2)) return (front * betacf(a, b, x)) / a;
  return 1 - (front * betacf(b, a, 1 - x)) / b;
}

function betacf(a: number, b: number, x: number): number {
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < 1e-30) d = 1e-30;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 180; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 3e-12) break;
  }
  return h;
}

function logGamma(z: number): number {
  const p = [
    676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  z -= 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < p.length; i++) x += p[i] / (z + i + 1);
  const t = z + p.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randn(rand: () => number): number {
  let u = rand();
  if (u < 1e-12) u = 1e-12;
  const v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function hashPoints(x: number[], y: number[]): number {
  let h = 2166136261;
  const mix = (v: number) => {
    h ^= Math.round(v * 1000);
    h = Math.imul(h, 16777619);
  };
  const n = Math.min(x.length, y.length);
  for (let i = 0; i < n; i += Math.ceil(n / 24)) {
    mix(x[i]);
    mix(y[i]);
  }
  mix(n);
  return h >>> 0;
}

function mean(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i];
  return s / v.length;
}

function extent(x: number[]): number {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of x) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return hi - lo;
}

function medianSpacing(x: number[]): number {
  const s = x.slice().sort((a, b) => a - b);
  const d: number[] = [];
  for (let i = 1; i < s.length; i++) {
    const gap = s[i] - s[i - 1];
    if (gap > 1e-8) d.push(gap);
  }
  if (!d.length) return 0.2;
  d.sort((a, b) => a - b);
  return d[d.length >> 1];
}

function medLike(x: number[]): number {
  return medianSpacing(x);
}

function uniquePositive(values: number[]): number[] {
  const out: number[] = [];
  for (const v of values) {
    if (!(v > 0) || !Number.isFinite(v)) continue;
    if (out.every((u) => Math.abs(Math.log(u / v)) > 0.08)) out.push(v);
  }
  return out;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function clampInt(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, Math.round(v)));
}
