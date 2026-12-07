import assert from "node:assert/strict";
import { test } from "node:test";
import { fOf, generateSample, PRESETS, sOf } from "./generate";
import { evaluateNll, fitProcess, studentQuantile } from "./process";

test("Student-t quantiles match the known table", () => {
  assert.ok(Math.abs(studentQuantile(0.95, 4) - 2.1318) < 0.01);
  assert.ok(Math.abs(studentQuantile(0.975, 4) - 2.7764) < 0.01);
  assert.ok(Math.abs(studentQuantile(0.95, 50_000) - 1.64485) < 0.01);
});

test("marginal likelihood gradient matches a finite difference", () => {
  const x = [-1.4, -0.8, -0.2, 0.3, 0.7, 1.1, 1.6];
  const y = x.map((v, i) => Math.sin(v) + (i % 2 === 0 ? 0.05 : -0.04));
  const noise = x.map(() => 0.04);
  const logL = Math.log(0.7);
  const logV = Math.log(0.8);
  const base = evaluateNll(x, y, logL, logV, noise, 1e-8);
  assert.ok(base);
  const eps = 1e-5;
  const plusL = evaluateNll(x, y, logL + eps, logV, noise, 1e-8);
  const minusL = evaluateNll(x, y, logL - eps, logV, noise, 1e-8);
  const plusV = evaluateNll(x, y, logL, logV + eps, noise, 1e-8);
  const minusV = evaluateNll(x, y, logL, logV - eps, noise, 1e-8);
  assert.ok(plusL && minusL && plusV && minusV);
  const gL = (plusL.nll - minusL.nll) / (2 * eps);
  const gV = (plusV.nll - minusV.nll) / (2 * eps);
  assert.ok(Math.abs(gL - base.gLogL) < 2e-3, `logL ${gL} vs ${base.gLogL}`);
  assert.ok(Math.abs(gV - base.gLogV) < 2e-3, `logV ${gV} vs ${base.gLogV}`);
});

test("the mean tracks a lightly noisy wave", () => {
  const spec = { ...PRESETS.cheio, n: 40, noise: "plano" as const, seed: 2, gap: false };
  const sample = generateSample(spec);
  const fit = fitProcess({ x: sample.x, y: sample.y, lo: -2, hi: 2, grid: 61 });
  assert.equal(fit.status, "ok");
  if (fit.status !== "ok") return;
  let err = 0;
  let count = 0;
  for (let i = 0; i < fit.xs.length; i++) {
    if (fit.xs[i] < -1.5 || fit.xs[i] > 1.5) continue;
    err += (fit.mean[i] - fOf("onda", fit.xs[i])) ** 2;
    count++;
  }
  const rmse = Math.sqrt(err / count);
  assert.ok(rmse < 0.2, `rmse ${rmse}`);
  assert.ok(fit.draws.length === 5);
  assert.ok(fit.loE.every((v, i) => v <= fit.mean[i] && fit.mean[i] <= fit.hiE[i]));
  assert.ok(fit.se.every((v, i) => v <= fit.st[i] + 1e-8));
});

test("a hole raises epistemic uncertainty and not only the noise", () => {
  const spec = { ...PRESETS.buraco, n: 70, seed: 4 };
  const sample = generateSample(spec);
  const fit = fitProcess({ x: sample.x, y: sample.y, lo: -2.6, hi: 2.6, grid: 81 });
  assert.equal(fit.status, "ok");
  if (fit.status !== "ok") return;
  const avg = (pred: (x: number) => boolean, key: "se" | "sa") => {
    let s = 0;
    let c = 0;
    for (let i = 0; i < fit.xs.length; i++) {
      if (!pred(fit.xs[i])) continue;
      s += fit[key][i];
      c++;
    }
    return c ? s / c : NaN;
  };
  const gap = avg((x) => x > -0.55 && x < -0.05, "se");
  const flank = avg((x) => (x > -1.85 && x < -1.15) || (x > 0.85 && x < 1.55), "se");
  const gapNoise = avg((x) => x > -0.55 && x < -0.05, "sa");
  assert.ok(gap > flank * 1.8, `gap ${gap} flank ${flank}`);
  assert.ok(gap > gapNoise * 0.85, `gap se ${gap} sa ${gapNoise}`);
  assert.ok(fit.aggregate && fit.aggregate.jointHalf > fit.aggregate.indepHalf * 1.15);
});

test("noise that grows with x shows up in the aleatoric part", () => {
  const spec = { ...PRESETS.cheio, n: 90, gap: false, seed: 9, noise: "cresce" as const };
  const sample = generateSample(spec);
  const fit = fitProcess({ x: sample.x, y: sample.y, lo: -2.2, hi: 2.2, grid: 71 });
  assert.equal(fit.status, "ok");
  if (fit.status !== "ok") return;
  const at = (target: number) => {
    let best = 0;
    let dist = Infinity;
    for (let i = 0; i < fit.xs.length; i++) {
      const d = Math.abs(fit.xs[i] - target);
      if (d < dist) {
        dist = d;
        best = i;
      }
    }
    return fit.sa[best];
  };
  const left = at(-1.5);
  const right = at(1.5);
  assert.ok(right > left * 1.35, `left ${left} right ${right} trueL ${sOf("cresce", -1.5, -2, 2)} trueR ${sOf("cresce", 1.5, -2, 2)}`);
});

test("outside the data the epistemic band opens again", () => {
  const spec = { ...PRESETS.fora, seed: 6 };
  const sample = generateSample(spec);
  const fit = fitProcess({ x: sample.x, y: sample.y, lo: -2.6, hi: 2.6, grid: 71 });
  assert.equal(fit.status, "ok");
  if (fit.status !== "ok") return;
  const at = (target: number, key: "se" | "sa") => {
    let best = 0;
    let dist = Infinity;
    for (let i = 0; i < fit.xs.length; i++) {
      const d = Math.abs(fit.xs[i] - target);
      if (d < dist) {
        dist = d;
        best = i;
      }
    }
    return fit[key][best];
  };
  assert.ok(at(2.2, "se") > at(0, "se") * 1.6, `out ${at(2.2, "se")} mid ${at(0, "se")}`);
  assert.ok(fit.ms < 4000, `ms ${fit.ms}`);
});
