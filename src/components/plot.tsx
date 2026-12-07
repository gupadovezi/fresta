"use client";

import { useEffect, useRef } from "react";
import { findGaps, fOf, sOf, type Spec } from "@/lib/generate";
import type { FitOk } from "@/lib/process";

const PAPER = "#fbf7f0";
const INK = "#1c1915";
const MUTED = "#5e574c";
const MEAN = "#1d3c6e";
const EPI = "#5c3e8c";
const TOTAL = "#c4512c";
const TRUTH = "#1b7a6e";
const GRID = "rgba(28, 25, 21, 0.08)";

export type PlotPointer = {
  type: "down" | "move" | "up";
  x: number;
  y: number;
  inTop: boolean;
};

type Props = {
  x: number[];
  y: number[];
  fit: FitOk | null;
  truth: Spec | null;
  view: [number, number];
  erase: [number, number] | null;
  marker: number | null;
  tool: "pencil" | "eraser";
  message: string | null;
  onPointer: (event: PlotPointer) => void;
};

type Geom = {
  w: number;
  h: number;
  padL: number;
  padR: number;
  padT: number;
  topH: number;
  gap: number;
  botY: number;
  botH: number;
  padB: number;
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  sMax: number;
};

export function Plot(props: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const geomRef = useRef<Geom | null>(null);

  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    const snapshot = props;

    const draw = () => {
      const rect = wrap.getBoundingClientRect();
      const w = Math.max(1, rect.width);
      const h = Math.max(1, rect.height);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const family =
        getComputedStyle(document.body).getPropertyValue("--font-newsreader").trim() || "Georgia";
      const geom = layout(w, h, snapshot);
      geomRef.current = geom;
      paint(ctx, geom, snapshot, family);
    };

    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(wrap);
    return () => observer.disconnect();
  }, [props]);

  const locate = (event: React.PointerEvent<HTMLCanvasElement>): PlotPointer | null => {
    const canvas = canvasRef.current;
    const geom = geomRef.current;
    if (!canvas || !geom) return null;
    const rect = canvas.getBoundingClientRect();
    const px = event.clientX - rect.left;
    const py = event.clientY - rect.top;
    const x = geom.x0 + ((px - geom.padL) / Math.max(geom.w - geom.padL - geom.padR, 1)) * (geom.x1 - geom.x0);
    const y = geom.y1 - ((py - geom.padT) / Math.max(geom.topH, 1)) * (geom.y1 - geom.y0);
    return { type: "down", x, y, inTop: py >= geom.padT && py <= geom.padT + geom.topH };
  };

  return (
    <div ref={wrapRef} className="h-full w-full">
      <canvas
        ref={canvasRef}
        className="h-full w-full touch-none select-none"
        style={{ cursor: props.tool === "eraser" ? "cell" : "crosshair" }}
        aria-label="Caderno. O gráfico de cima é a função e as faixas de incerteza. O de baixo separa o desvio epistêmico do aleatório."
        onPointerDown={(event) => {
          const hit = locate(event);
          if (!hit) return;
          event.currentTarget.setPointerCapture(event.pointerId);
          props.onPointer({ ...hit, type: "down" });
        }}
        onPointerMove={(event) => {
          if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
          const hit = locate(event);
          if (!hit) return;
          props.onPointer({ ...hit, type: "move" });
        }}
        onPointerUp={(event) => {
          const hit = locate(event);
          if (!hit) return;
          props.onPointer({ ...hit, type: "up" });
        }}
      />
    </div>
  );
}

function layout(w: number, h: number, props: Props): Geom {
  const padL = w < 460 ? 38 : 48;
  const padR = 12;
  const padT = 16;
  const padB = 26;
  const gap = 14;
  const free = Math.max(80, h - padT - padB - gap);
  const topH = free * 0.68;
  const botH = free - topH;
  const botY = padT + topH + gap;
  const [x0, x1] = props.view;
  const [y0, y1] = yDomain(props);
  const sMax = sDomain(props);
  return { w, h, padL, padR, padT, topH, gap, botY, botH, padB, x0, x1, y0, y1, sMax };
}

function yDomain(props: Props): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  const add = (v: number) => {
    if (!Number.isFinite(v)) return;
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  };
  for (const v of props.y) add(v);
  const fit = props.fit;
  if (fit) {
    for (let i = 0; i < fit.xs.length; i++) {
      add(fit.loT[i]);
      add(fit.hiT[i]);
      add(fit.mean[i]);
    }
    for (const curve of fit.draws) for (const v of curve) add(v);
  }
  if (props.truth) {
    const steps = 40;
    for (let i = 0; i <= steps; i++) {
      const x = props.view[0] + ((props.view[1] - props.view[0]) * i) / steps;
      const f = fOf(props.truth.fn, x);
      const s = sOf(props.truth.noise, x, props.truth.dataLo, props.truth.dataHi);
      add(f - 2 * s);
      add(f + 2 * s);
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [-1.8, 1.8];
  const span = Math.max(hi - lo, 1);
  const mid = (hi + lo) / 2;
  const pad = span * 0.14;
  return [mid - span / 2 - pad, mid + span / 2 + pad];
}

function sDomain(props: Props): number {
  let max = 0.2;
  const fit = props.fit;
  if (fit) for (const v of fit.st) max = Math.max(max, v);
  if (props.truth) {
    const steps = 24;
    for (let i = 0; i <= steps; i++) {
      const x = props.view[0] + ((props.view[1] - props.view[0]) * i) / steps;
      max = Math.max(max, sOf(props.truth.noise, x, props.truth.dataLo, props.truth.dataHi));
      if (fit) {
        let best = 0;
        let dist = Infinity;
        for (let k = 0; k < fit.xs.length; k++) {
          const d = Math.abs(fit.xs[k] - x);
          if (d < dist) {
            dist = d;
            best = k;
          }
        }
        max = Math.max(max, Math.abs(fit.mean[best] - fOf(props.truth.fn, x)));
      }
    }
  }
  return max * 1.18;
}

function paint(
  ctx: CanvasRenderingContext2D,
  g: Geom,
  props: Props,
  family: string,
) {
  const plotW = g.w - g.padL - g.padR;
  const X = (x: number) => g.padL + ((x - g.x0) / (g.x1 - g.x0)) * plotW;
  const Y = (y: number) => g.padT + ((g.y1 - y) / (g.y1 - g.y0)) * g.topH;
  const S = (s: number) => g.botY + (1 - s / g.sMax) * g.botH;

  ctx.clearRect(0, 0, g.w, g.h);
  ctx.fillStyle = PAPER;
  ctx.fillRect(0, 0, g.w, g.h);

  const gaps = findGaps(props.x, Math.max((g.x1 - g.x0) * 0.08, 0.25));
  const hull: [number, number] | null = props.x.length
    ? [Math.min(...props.x), Math.max(...props.x)]
    : null;

  clipTop(ctx, g, () => {
    shadeOutside(ctx, g, X, hull);
    for (const [a, b] of gaps) {
      ctx.fillStyle = "rgba(92, 62, 140, 0.07)";
      ctx.fillRect(X(a), g.padT, X(b) - X(a), g.topH);
    }
    if (props.erase) {
      const a = X(Math.min(props.erase[0], props.erase[1]));
      const b = X(Math.max(props.erase[0], props.erase[1]));
      ctx.fillStyle = "rgba(196, 81, 44, 0.14)";
      ctx.fillRect(a, g.padT, b - a, g.topH);
    }
  });

  grid(ctx, g, X, Y, S);

  const fit = props.fit;
  clipTop(ctx, g, () => {
    if (fit) {
      for (const curve of fit.draws) {
        strokeSeries(ctx, fit.xs, curve, X, Y, "rgba(29, 60, 110, 0.28)", 1);
      }
      fillBand(ctx, fit.xs, fit.hiE, fit.loE, X, Y, "rgba(92, 62, 140, 0.18)");
      strokeSeries(ctx, fit.xs, fit.hiT, X, Y, TOTAL, 1.4, [5, 4]);
      strokeSeries(ctx, fit.xs, fit.loT, X, Y, TOTAL, 1.4, [5, 4]);
      strokeSeries(ctx, fit.xs, fit.hiE, X, Y, EPI, 1);
      strokeSeries(ctx, fit.xs, fit.loE, X, Y, EPI, 1);
    }
    if (props.truth) {
      const xs = sampleXs(g.x0, g.x1, 160);
      const ys = xs.map((x) => fOf(props.truth!.fn, x));
      strokeSeries(ctx, xs, ys, X, Y, TRUTH, 1.6);
    }
    if (fit) strokeSeries(ctx, fit.xs, fit.mean, X, Y, MEAN, 2);
    points(ctx, props.x, props.y, X, Y);
    if (props.marker != null && props.marker >= g.x0 && props.marker <= g.x1) {
      ctx.save();
      ctx.strokeStyle = "#0e7c66";
      ctx.setLineDash([2, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(X(props.marker), g.padT);
      ctx.lineTo(X(props.marker), g.padT + g.topH);
      ctx.stroke();
      ctx.restore();
    }
  });

  clipBot(ctx, g, () => {
    if (props.erase) {
      const a = X(Math.min(props.erase[0], props.erase[1]));
      const b = X(Math.max(props.erase[0], props.erase[1]));
      ctx.fillStyle = "rgba(196, 81, 44, 0.14)";
      ctx.fillRect(a, g.botY, b - a, g.botH);
    }
    if (fit) {
      fillDown(ctx, fit.xs, fit.sa, X, S, g, "rgba(196, 81, 44, 0.22)");
      strokeSeries(ctx, fit.xs, fit.st, X, S, INK, 1.2, [4, 3]);
      strokeSeries(ctx, fit.xs, fit.se, X, S, EPI, 1.8);
    }
    if (props.truth && fit) {
      const xs = fit.xs;
      const noise = xs.map((x) => sOf(props.truth!.noise, x, props.truth!.dataLo, props.truth!.dataHi));
      const err = xs.map((x, i) => Math.abs(fit.mean[i] - fOf(props.truth!.fn, x)));
      strokeSeries(ctx, xs, noise, X, S, TRUTH, 1.2, [3, 3]);
      strokeSeries(ctx, xs, err, X, S, "rgba(28, 25, 21, 0.45)", 1);
    }
  });

  axes(ctx, g, X, Y, S, family);

  ctx.fillStyle = MUTED;
  ctx.font = `italic 13px ${family}`;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(`n = ${props.x.length}`, g.padL + 8, g.padT + 6);

  if (!props.x.length) {
    ctx.fillStyle = MUTED;
    ctx.font = `italic 15px ${family}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Desenhe com o lápis.", g.padL + plotW / 2, g.padT + g.topH / 2);
  } else if (props.message) {
    ctx.fillStyle = MUTED;
    ctx.font = `italic 13px ${family}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(props.message, g.padL + 8, g.padT + g.topH - 8);
  }
}

function grid(ctx: CanvasRenderingContext2D, g: Geom, X: (x: number) => number, Y: (y: number) => number, S: (s: number) => number) {
  ctx.save();
  ctx.strokeStyle = GRID;
  ctx.lineWidth = 1;
  for (const tick of niceTicks(g.x0, g.x1, g.w < 460 ? 4 : 6)) {
    ctx.beginPath();
    ctx.moveTo(X(tick), g.padT);
    ctx.lineTo(X(tick), g.padT + g.topH);
    ctx.moveTo(X(tick), g.botY);
    ctx.lineTo(X(tick), g.botY + g.botH);
    ctx.stroke();
  }
  for (const tick of niceTicks(g.y0, g.y1, 4)) {
    ctx.beginPath();
    ctx.moveTo(g.padL, Y(tick));
    ctx.lineTo(g.w - g.padR, Y(tick));
    ctx.stroke();
  }
  const zero = S(0);
  ctx.beginPath();
  ctx.moveTo(g.padL, zero);
  ctx.lineTo(g.w - g.padR, zero);
  ctx.stroke();
  ctx.restore();
}

function axes(
  ctx: CanvasRenderingContext2D,
  g: Geom,
  X: (x: number) => number,
  Y: (y: number) => number,
  S: (s: number) => number,
  family: string,
) {
  ctx.save();
  ctx.fillStyle = MUTED;
  ctx.font = `12px ${family}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const tick of niceTicks(g.x0, g.x1, g.w < 460 ? 4 : 6)) {
    ctx.fillText(trim(tick), X(tick), g.botY + g.botH + 6);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const tick of niceTicks(g.y0, g.y1, 4)) {
    ctx.fillText(trim(tick), g.padL - 6, Y(tick));
  }
  for (const tick of niceTicks(0, g.sMax, 3)) {
    if (tick === 0) continue;
    ctx.fillText(trim(tick), g.padL - 6, S(tick));
  }
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("σ", g.padL + 6, g.botY + 4);
  ctx.restore();
}

function shadeOutside(
  ctx: CanvasRenderingContext2D,
  g: Geom,
  X: (x: number) => number,
  hull: [number, number] | null,
) {
  if (!hull) return;
  ctx.fillStyle = "rgba(28, 25, 21, 0.035)";
  if (hull[0] > g.x0) ctx.fillRect(X(g.x0), g.padT, X(hull[0]) - X(g.x0), g.topH);
  if (hull[1] < g.x1) ctx.fillRect(X(hull[1]), g.padT, X(g.x1) - X(hull[1]), g.topH);
}

function clipTop(ctx: CanvasRenderingContext2D, g: Geom, draw: () => void) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(g.padL, g.padT, g.w - g.padL - g.padR, g.topH);
  ctx.clip();
  draw();
  ctx.restore();
}

function clipBot(ctx: CanvasRenderingContext2D, g: Geom, draw: () => void) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(g.padL, g.botY, g.w - g.padL - g.padR, g.botH);
  ctx.clip();
  draw();
  ctx.restore();
}

function fillBand(
  ctx: CanvasRenderingContext2D,
  xs: number[],
  upper: number[],
  lower: number[],
  X: (x: number) => number,
  Y: (y: number) => number,
  color: string,
) {
  if (xs.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(X(xs[0]), Y(upper[0]));
  for (let i = 1; i < xs.length; i++) ctx.lineTo(X(xs[i]), Y(upper[i]));
  for (let i = xs.length - 1; i >= 0; i--) ctx.lineTo(X(xs[i]), Y(lower[i]));
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

function fillDown(
  ctx: CanvasRenderingContext2D,
  xs: number[],
  values: number[],
  X: (x: number) => number,
  S: (s: number) => number,
  g: Geom,
  color: string,
) {
  if (xs.length < 2) return;
  const base = S(0);
  ctx.beginPath();
  ctx.moveTo(X(xs[0]), base);
  for (let i = 0; i < xs.length; i++) ctx.lineTo(X(xs[i]), S(values[i]));
  ctx.lineTo(X(xs[xs.length - 1]), base);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
}

function strokeSeries(
  ctx: CanvasRenderingContext2D,
  xs: number[],
  ys: number[],
  X: (x: number) => number,
  Y: (y: number) => number,
  color: string,
  width: number,
  dash?: number[],
) {
  if (xs.length < 2) return;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(X(xs[0]), Y(ys[0]));
  for (let i = 1; i < xs.length; i++) ctx.lineTo(X(xs[i]), Y(ys[i]));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.setLineDash(dash ?? []);
  ctx.stroke();
  ctx.restore();
}

function points(
  ctx: CanvasRenderingContext2D,
  xs: number[],
  ys: number[],
  X: (x: number) => number,
  Y: (y: number) => number,
) {
  const radius = xs.length > 180 ? 2.2 : 3.1;
  for (let i = 0; i < xs.length; i++) {
    ctx.beginPath();
    ctx.arc(X(xs[i]), Y(ys[i]), radius, 0, Math.PI * 2);
    ctx.fillStyle = INK;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = PAPER;
    ctx.stroke();
  }
}

function sampleXs(lo: number, hi: number, n: number): number[] {
  const xs = new Array<number>(n);
  for (let i = 0; i < n; i++) xs[i] = lo + ((hi - lo) * i) / (n - 1);
  return xs;
}

function niceTicks(lo: number, hi: number, count: number): number[] {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  const step0 = span / Math.max(count, 1);
  const pow = 10 ** Math.floor(Math.log10(step0));
  const err = step0 / pow;
  const step = err >= 7 ? 10 * pow : err >= 3 ? 5 * pow : err >= 1.4 ? 2 * pow : pow;
  const start = Math.ceil((lo + step * 1e-6) / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= hi - step * 0.15; v += step) ticks.push(Number(v.toFixed(8)));
  return ticks;
}

function trim(v: number): string {
  const abs = Math.abs(v);
  const digits = abs >= 10 ? 0 : abs >= 1 ? 1 : 2;
  const text = v.toFixed(digits).replace(/\.0$/, "").replace(/(\.\d)0$/, "$1");
  return text.replace("-", "−").replace(".", ",");
}
