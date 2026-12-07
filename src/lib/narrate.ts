import { fOf, findGaps, gapInterval, sOf, type Spec } from "./generate";
import type { FitOk } from "./process";

export type Story = {
  caption: string;
  labelTitle: string;
  labelBig: string;
  labelBody: string;
  jointTitle: string;
  jointBig: string;
  jointBody: string;
  bayesTitle: string;
  bayesBig: string;
  bayesBody: string;
  note: string | null;
};

export function fmt(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return "—";
  const sign = value < 0 ? "−" : "";
  return sign + Math.abs(value).toFixed(digits).replace(".", ",");
}

export function narrate(fit: FitOk, xs: number[], truth: Spec | null): Story {
  const gaps = findGaps(xs, Math.max((fit.xs.at(-1)! - fit.xs[0]) * 0.08, 0.25));
  const hull = hullOf(xs);
  const support = averageWhere(fit, (x) => inHull(x, hull) && !inGaps(x, gaps));
  const hole = gaps.length ? averageWhere(fit, (x) => inGaps(x, gaps)) : null;
  const ratio = fit.aggregate ? fit.aggregate.jointHalf / Math.max(fit.aggregate.indepHalf, 1e-9) : 1;

  let caption =
    "A faixa roxa é o intervalo de 90% da função. A tracejada é onde cai um y novo, com o ruído junto.";
  if (hole && support && hole.se > support.se * 1.6) {
    caption =
      "No vazio a faixa roxa abre: a função ainda pode se mexer. Onde há pontos, ela fecha, e o tracejado que sobra é o ruído.";
  } else if (fit.outside && support && fit.outside.se > support.se * 1.8) {
    caption =
      "Fora dos dados a função volta para a média e a incerteza epistêmica cresce. O ruído não explica essa abertura.";
  }

  const labelBody = labelCopy(fit, gaps);
  const jointBody = jointCopy(fit, ratio);
  const bayes = bayesCopy(fit, truth);

  const notes: string[] = [];
  if (fit.used < fit.n) {
    notes.push(`A posterior usa ${fit.used} dos ${fit.n} pontos, espalhados ao longo de x.`);
  }
  if (truth && truth.family !== "gauss") {
    notes.push(
      "Estes pontos não são gaussianos. A margem daqui fica simétrica; o EpICL entorta essa margem com um warp por linha.",
    );
  }

  return {
    caption,
    labelTitle: "Onde rotular",
    labelBig: fit.next ? `x = ${fmt(fit.next.x)}` : "—",
    labelBody,
    jointTitle: "Leituras vizinhas",
    jointBig: fit.aggregate ? `${fmt(ratio, 1)}×` : "—",
    jointBody,
    bayesTitle: "O que não sai",
    bayesBig: fmt(fit.bayes, 3),
    bayesBody: bayes,
    note: notes.length ? notes.join(" ") : null,
  };
}

function labelCopy(fit: FitOk, gaps: Array<[number, number]>): string {
  if (!fit.next) return "Com estes pontos não há um lugar claro para o próximo rótulo.";
  const inHole = inGaps(fit.next.x, gaps);
  const head = `O maior σ_e dentro dos dados está em x = ${fmt(fit.next.x)}, com σ_e = ${fmt(fit.next.se)}.`;
  const hole = inHole
    ? " É o buraco. Um ponto ali encolhe a faixa roxa."
    : " É onde a função ainda se mexe, não onde o y só treme.";
  const extra =
    fit.outside && fit.outside.se > fit.next.se * 1.15
      ? ` Fora do suporte, em x = ${fmt(fit.outside.x)}, σ_e chega a ${fmt(fit.outside.se)}: extrapolação, a prior de volta.`
      : "";
  return head + hole + extra;
}

function jointCopy(fit: FitOk, ratio: number): string {
  const group = fit.aggregate;
  if (!group) return "Ainda não há um grupo de consultas para somar.";
  const base = `A média de ${group.count} consultas perto de x = ${fmt(group.center)} tem intervalo ±${fmt(group.jointHalf)}. Tratadas como independentes, ±${fmt(group.indepHalf)}.`;
  if (ratio >= 1.18) {
    return `${base} O intervalo de verdade é ${fmt(ratio, 1)}× mais largo: a função erra junto, e essa parte não cancela.`;
  }
  return `${base} Quase o mesmo número. A função já está presa, e o ruído que sobra não se correlaciona.`;
}

function bayesCopy(fit: FitOk, truth: Spec | null): string {
  let text = `A média de σ_a² no suporte é ${fmt(fit.bayes, 3)}. É o erro quadrático que permanece quando a curva já está certa.`;
  if (!truth) return text;
  const stats = truthStats(fit, truth);
  if (!stats) return text;
  text += ` O ruído verdadeiro, na mesma faixa, é ${fmt(stats.noise, 3)}. O erro da média, agora, é ${fmt(stats.err, 3)}.`;
  text +=
    stats.err > fit.bayes * 1.25
      ? " Ainda cabe aprender função."
      : " A média já encostou nesse chão.";
  return text;
}

function truthStats(fit: FitOk, spec: Spec): { noise: number; err: number } | null {
  const gap = spec.gap ? gapInterval(spec.dataLo, spec.dataHi) : null;
  let noise = 0;
  let err = 0;
  let count = 0;
  for (let i = 0; i < fit.xs.length; i++) {
    const x = fit.xs[i];
    if (x < spec.dataLo || x > spec.dataHi) continue;
    if (gap && x > gap[0] && x < gap[1]) continue;
    noise += sOf(spec.noise, x, spec.dataLo, spec.dataHi) ** 2;
    err += (fit.mean[i] - fOf(spec.fn, x)) ** 2;
    count++;
  }
  if (!count) return null;
  return { noise: noise / count, err: err / count };
}

function averageWhere(fit: FitOk, pred: (x: number) => boolean): { se: number; sa: number } | null {
  let se = 0;
  let sa = 0;
  let count = 0;
  for (let i = 0; i < fit.xs.length; i++) {
    if (!pred(fit.xs[i])) continue;
    se += fit.se[i];
    sa += fit.sa[i];
    count++;
  }
  if (!count) return null;
  return { se: se / count, sa: sa / count };
}

function hullOf(xs: number[]): [number, number] | null {
  if (!xs.length) return null;
  let lo = Infinity;
  let hi = -Infinity;
  for (const x of xs) {
    if (x < lo) lo = x;
    if (x > hi) hi = x;
  }
  return [lo, hi];
}

function inHull(x: number, hull: [number, number] | null): boolean {
  return !!hull && x >= hull[0] && x <= hull[1];
}

function inGaps(x: number, gaps: Array<[number, number]>): boolean {
  return gaps.some(([a, b]) => x > a && x < b);
}
