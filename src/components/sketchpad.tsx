"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { Eraser, Pencil, RotateCcw, Undo2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Plot, type PlotPointer } from "@/components/plot";
import {
  PRESETS,
  generateSample,
  type FamilyId,
  type FnId,
  type NoiseId,
  type Spec,
} from "@/lib/generate";
import { createFitter, type Fitter } from "@/lib/fit-client";
import { fmt, narrate } from "@/lib/narrate";
import { randn, type FitResult } from "@/lib/process";

type Drawn = { x: number[]; y: number[]; truth: Spec | null };
type Tool = "pencil" | "eraser";
type Gesture =
  | { kind: "draw"; lx: number; ly: number }
  | { kind: "erase"; x0: number; x1: number };

const FN: Array<[FnId, string]> = [
  ["onda", "Onda"],
  ["lombada", "Lombada"],
  ["degrau", "Degrau"],
  ["polinomio", "Polinômio"],
];
const NOISE: Array<[NoiseId, string]> = [
  ["cresce", "Cresce"],
  ["plano", "Plano"],
  ["pontas", "Pontas"],
];
const FAMILY: Array<[FamilyId, string]> = [
  ["gauss", "Gaussiano"],
  ["t", "Caudas pesadas"],
  ["skew", "Assimétrico"],
];

export function Sketchpad() {
  const initial = PRESETS.buraco;
  const [spec, setSpec] = useState<Spec>(initial);
  const [drawn, setDrawn] = useState<Drawn>(() => {
    const sample = generateSample(initial);
    return { x: sample.x, y: sample.y, truth: initial };
  });
  const [past, setPast] = useState<Drawn[]>([]);
  const [tool, setTool] = useState<Tool>("eraser");
  const [brush, setBrush] = useState(0.12);
  const [erase, setErase] = useState<[number, number] | null>(null);
  const [fit, setFit] = useState<(FitResult & { key: string }) | null>(null);

  const drawnRef = useRef(drawn);
  const specRef = useRef(spec);
  const brushRef = useRef(brush);
  const editedRef = useRef(false);
  const gesture = useRef<Gesture | null>(null);
  const idRef = useRef(0);
  const keysRef = useRef(new Map<number, string>());
  const fitterRef = useRef<Fitter | null>(null);

  const viewLo = spec.dataLo - spec.viewPad;
  const viewHi = spec.dataHi + spec.viewPad;
  const key = `${viewLo}|${viewHi}|${drawn.x.join(";")}|${drawn.y.join(";")}`;

  useEffect(() => {
    drawnRef.current = drawn;
    specRef.current = spec;
    brushRef.current = brush;
  });

  useEffect(() => {
    const fitter = createFitter((result) => {
      if (result.id !== idRef.current) return;
      const jobKey = keysRef.current.get(result.id);
      if (!jobKey) return;
      setFit({ ...result, key: jobKey });
    });
    fitterRef.current = fitter;
    return () => fitter.terminate();
  }, []);

  useEffect(() => {
    if (drawn.x.length < 2) return;
    const id = ++idRef.current;
    keysRef.current.set(id, key);
    fitterRef.current?.run({
      id,
      x: drawn.x,
      y: drawn.y,
      lo: viewLo,
      hi: viewHi,
    });
  }, [drawn, key, viewLo, viewHi]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "z") {
        event.preventDefault();
        undo();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  function remember() {
    setPast((items) => [...items, drawnRef.current].slice(-30));
  }

  function retarget(next: Spec) {
    if (editedRef.current) {
      remember();
      editedRef.current = false;
    }
    const sample = generateSample(next);
    setSpec(next);
    setDrawn({ x: sample.x, y: sample.y, truth: next });
  }

  function resample() {
    remember();
    editedRef.current = false;
    const next = { ...specRef.current, seed: specRef.current.seed + 1 };
    const sample = generateSample(next);
    setSpec(next);
    setDrawn({ x: sample.x, y: sample.y, truth: next });
  }

  function undo() {
    setPast((items) => {
      const prev = items[items.length - 1];
      if (!prev) return items;
      editedRef.current = prev.truth === null;
      setDrawn(prev);
      return items.slice(0, -1);
    });
  }

  function clearPage() {
    remember();
    editedRef.current = true;
    setDrawn({ x: [], y: [], truth: null });
  }

  function ensureView(x: number) {
    const current = specRef.current;
    const need = Math.max(current.viewPad, current.dataLo - x + 0.25, x - current.dataHi + 0.25);
    if (need > current.viewPad + 0.02) {
      setSpec((s) => ({ ...s, viewPad: Math.min(2.4, need) }));
    }
  }

  function onPointer(event: PlotPointer) {
    if (event.type === "down") {
      if (tool === "pencil" && event.inTop) {
        remember();
        editedRef.current = true;
        addPoint(event.x, event.y);
        gesture.current = { kind: "draw", lx: event.x, ly: event.y };
        return;
      }
      gesture.current = { kind: "erase", x0: event.x, x1: event.x };
      setErase([event.x, event.x]);
      return;
    }
    const current = gesture.current;
    if (!current) return;
    if (event.type === "move" && current.kind === "draw") {
      const span = specRef.current.dataHi - specRef.current.dataLo + 2 * specRef.current.viewPad;
      const dx = (event.x - current.lx) / span;
      const dy = (event.y - current.ly) / 1.6;
      if (dx * dx + dy * dy < 0.01 ** 2) return;
      addPoint(event.x, event.y);
      current.lx = event.x;
      current.ly = event.y;
      return;
    }
    if (current.kind === "erase") {
      current.x1 = event.x;
      setErase([current.x0, event.x]);
      if (event.type === "up") commitErase(current.x0, event.x);
    }
    if (event.type === "up") gesture.current = null;
  }

  function addPoint(x: number, y: number) {
    ensureView(x);
    const noisy = y + randn(() => Math.random()) * brushRef.current;
    setDrawn((d) => {
      if (d.x.length >= 600) return d;
      return { x: [...d.x, x], y: [...d.y, noisy], truth: null };
    });
  }

  function commitErase(a: number, b: number) {
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const span = specRef.current.dataHi - specRef.current.dataLo + 2 * specRef.current.viewPad;
    setErase(null);
    if (hi - lo < span * 0.012) {
      const current = drawnRef.current;
      let best = -1;
      let dist = span * 0.03;
      for (let i = 0; i < current.x.length; i++) {
        const d = Math.abs(current.x[i] - lo);
        if (d < dist) {
          dist = d;
          best = i;
        }
      }
      if (best < 0) return;
      remember();
      editedRef.current = true;
      setDrawn({
        x: current.x.filter((_, i) => i !== best),
        y: current.y.filter((_, i) => i !== best),
        truth: current.truth,
      });
      return;
    }
    const current = drawnRef.current;
    const keep = current.x.map((x, i) => (x < lo || x > hi ? i : -1)).filter((i) => i >= 0);
    if (keep.length === current.x.length) return;
    remember();
    editedRef.current = true;
    setDrawn({
      x: keep.map((i) => current.x[i]),
      y: keep.map((i) => current.y[i]),
      truth: current.truth,
    });
  }

  const view: [number, number] = [viewLo, viewHi];
  const matched = fit?.key === key ? fit : null;
  const shown =
    drawn.x.length < 2
      ? null
      : matched?.status === "ok"
        ? matched
        : matched
          ? null
          : fit?.status === "ok"
            ? fit
            : null;
  const fitting = drawn.x.length >= 2 && fit?.key !== key;
  const story = shown ? narrate(shown, drawn.x, drawn.truth) : null;
  const problem = matched && matched.status !== "ok" ? matched.status : drawn.x.length === 1 ? "need-points" : null;
  const message =
    problem === "flat"
      ? "Os pontos estão na mesma altura."
      : problem === "unstable"
        ? "A posterior não fechou nestes pontos."
        : problem === "need-points"
          ? "Faltam dois pontos com alturas diferentes."
          : null;

  return (
    <div className="min-h-dvh">
      <header className="flex flex-wrap items-end justify-between gap-x-8 gap-y-3 px-4 py-5 sm:px-6">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-[0.16em] text-[#5e574c]">
            caderno epistêmico
          </p>
          <h1 className="font-serif text-[2.6rem] leading-none tracking-tight text-[#1c1915]">Fresta</h1>
        </div>
        <p className="max-w-md text-sm leading-relaxed text-[#3a342c]">
          Desenhe pontos. A faixa roxa é o que o modelo não sabe sobre a função — mais dados
          apagam. A tracejada é um y novo, com o ruído que fica.
        </p>
      </header>

      <main className="grid items-start gap-4 px-4 sm:px-6 lg:grid-cols-[300px_minmax(0,1fr)] lg:gap-6">
        <aside className="order-2 flex flex-col gap-5 lg:order-1">
          <section>
            <Field>Amostras</Field>
            <div className="flex flex-wrap gap-1.5">
              <Chip active={samePreset(spec, PRESETS.buraco)} onClick={() => retarget(PRESETS.buraco)}>
                O buraco
              </Chip>
              <Chip active={samePreset(spec, PRESETS.poucos)} onClick={() => retarget(PRESETS.poucos)}>
                21 pontos
              </Chip>
              <Chip active={samePreset(spec, PRESETS.cheio)} onClick={() => retarget(PRESETS.cheio)}>
                Cheio
              </Chip>
              <Chip active={samePreset(spec, PRESETS.fora)} onClick={() => retarget(PRESETS.fora)}>
                Fora
              </Chip>
            </div>
          </section>

          <section>
            <Field>Curva</Field>
            <div className="flex flex-col gap-2">
              <div className="flex flex-wrap gap-1.5">
                {FN.map(([id, label]) => (
                  <Chip key={id} active={spec.fn === id} onClick={() => retarget({ ...spec, fn: id })}>
                    {label}
                  </Chip>
                ))}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {NOISE.map(([id, label]) => (
                  <Chip
                    key={id}
                    active={spec.noise === id}
                    onClick={() => retarget({ ...spec, noise: id })}
                  >
                    {label}
                  </Chip>
                ))}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {FAMILY.map(([id, label]) => (
                  <Chip
                    key={id}
                    active={spec.family === id}
                    onClick={() => retarget({ ...spec, family: id })}
                  >
                    {label}
                  </Chip>
                ))}
              </div>
            </div>
          </section>

          <section className="flex flex-col gap-3">
            <div>
              <div className="mb-1.5 flex items-baseline justify-between text-sm">
                <span>Pontos ao gerar</span>
                <span className="tabular-nums text-[#5e574c]">{spec.n}</span>
              </div>
              <Slider
                aria-label="Número de pontos"
                min={12}
                max={240}
                step={1}
                value={[spec.n]}
                onValueChange={(value) => {
                  const n = Array.isArray(value) ? value[0] : value;
                  retarget({ ...spec, n });
                }}
              />
            </div>
            <div className="flex flex-wrap gap-1.5">
              <Chip active={spec.gap} onClick={() => retarget({ ...spec, gap: !spec.gap })}>
                Buraco
              </Chip>
              <Button type="button" size="sm" variant="outline" className="cursor-pointer" onClick={resample}>
                <RotateCcw />
                Nova amostra
              </Button>
            </div>
            <p className="text-xs text-[#5e574c]">Semente {spec.seed}. A mesma semente repete a nuvem.</p>
          </section>

          <section className="flex flex-col gap-3">
            <Field>Mão</Field>
            <div className="flex flex-wrap gap-1.5">
              <Chip active={tool === "pencil"} onClick={() => setTool("pencil")}>
                <Pencil />
                Lápis
              </Chip>
              <Chip active={tool === "eraser"} onClick={() => setTool("eraser")}>
                <Eraser />
                Borracha
              </Chip>
              <Button
                type="button"
                size="sm"
                variant="outline"
                className="cursor-pointer"
                disabled={!past.length}
                onClick={undo}
              >
                <Undo2 />
                Desfazer
              </Button>
              <Button type="button" size="sm" variant="outline" className="cursor-pointer" onClick={clearPage}>
                Limpar
              </Button>
            </div>
            <div>
              <div className="mb-1.5 flex items-baseline justify-between text-sm">
                <span>Ruído do pincel</span>
                <span className="tabular-nums text-[#5e574c]">{fmt(brush)}</span>
              </div>
              <Slider
                aria-label="Ruído do pincel"
                min={0.02}
                max={0.55}
                step={0.01}
                value={[brush]}
                onValueChange={(value) => setBrush(Array.isArray(value) ? value[0] : value)}
              />
            </div>
            <p className="text-xs leading-relaxed text-[#5e574c]">
              {tool === "pencil"
                ? "O traço é a média. O pincel espalha ruído em volta. A borracha, arrastada na horizontal, abre um buraco."
                : "Arraste na horizontal para apagar uma faixa. Um toque apaga o ponto mais próximo."}
            </p>
          </section>

          <section>
            <div className="mb-1.5 flex items-baseline justify-between text-sm">
              <span>Vista de x</span>
              <span className="tabular-nums text-[#5e574c]">
                {fmt(view[0], 1)} a {fmt(view[1], 1)}
              </span>
            </div>
            <Slider
              aria-label="Largura da vista"
              min={0.3}
              max={2.2}
              step={0.05}
              value={[spec.viewPad]}
              onValueChange={(value) => {
                const viewPad = Array.isArray(value) ? value[0] : value;
                setSpec((s) => ({ ...s, viewPad }));
              }}
            />
          </section>
        </aside>

        <div className="order-1 flex min-w-0 flex-col gap-3 lg:order-2">
          <figure className="overflow-hidden rounded-2xl border border-[#ddd4c4] bg-[#fbf7f0]">
            <div className="relative h-[min(580px,64dvh)] min-h-[360px]">
              {fitting ? (
                <div className="absolute inset-x-0 top-0 z-10 h-0.5 overflow-hidden">
                  <div className="fresta-bar h-full w-1/3 bg-[#5c3e8c]" />
                </div>
              ) : null}
              <Plot
                x={drawn.x}
                y={drawn.y}
                fit={shown}
                truth={drawn.truth}
                view={view}
                erase={erase}
                marker={shown?.next?.x ?? null}
                tool={tool}
                message={message}
                onPointer={onPointer}
              />
            </div>
            <figcaption className="flex flex-col gap-2 border-t border-[#ddd4c4] px-4 py-3">
              <Legend truth={drawn.truth !== null} />
              <p className="text-sm leading-relaxed text-[#3a342c]">
                {story?.caption ?? "Dois pontos com alturas diferentes já bastam para uma posterior."}
              </p>
              {story?.note ? <p className="text-xs leading-relaxed text-[#5e574c]">{story.note}</p> : null}
              {shown ? (
                <p className="text-xs tabular-nums text-[#5e574c]">
                  ℓ = {fmt(shown.lengthscale)} · κ = {fmt(shown.kappa)} · {Math.round(shown.ms)} ms
                  {shown.used < shown.n ? ` · ${shown.used} de ${shown.n} no ajuste` : ""}
                </p>
              ) : null}
            </figcaption>
          </figure>

          <div className="grid gap-3 md:grid-cols-3">
            <Card title={story?.labelTitle ?? "Onde rotular"} big={story?.labelBig ?? "—"} body={story?.labelBody ?? "A faixa roxa aponta o próximo rótulo."} accent="#5c3e8c" />
            <Card title={story?.jointTitle ?? "Leituras vizinhas"} big={story?.jointBig ?? "—"} body={story?.jointBody ?? "A média de várias consultas depende de elas errarem juntas."} accent="#c4512c" />
            <Card title={story?.bayesTitle ?? "O que não sai"} big={story?.bayesBig ?? "—"} body={story?.bayesBody ?? "σ_a² é o erro que mais dados não tiram."} accent="#1b7a6e" />
          </div>
        </div>
      </main>

      <footer className="mx-auto max-w-3xl px-4 py-8 text-sm leading-relaxed text-[#5e574c] sm:px-6">
        <p>
          A Fresta ajusta, na hora, um processo t de Student heterocedástico aos pontos da tela.
          É o objeto clássico que a cabeça do{" "}
          <a className="underline decoration-[#c8bfb0] underline-offset-2" href="https://arxiv.org/abs/2612.04473">
            EpICL
          </a>{" "}
          emite em um passe, para uma tabela inteira. Os pesos e o benchmark são do paper — aqui a
          separação fica visível em uma dimensão, com o dedo.
        </p>
        <p className="mt-2">
          <a className="underline decoration-[#c8bfb0] underline-offset-2" href="https://arxiv.org/abs/2612.04473">
            Braun, Jordan, Bach e Holzmüller, 2026
          </a>
          {" · "}
          <a
            className="underline decoration-[#c8bfb0] underline-offset-2"
            href="https://huggingface.co/spaces/PotoSacho/epistemic-sketchpad"
          >
            o sketchpad deles, com o KumoS-Epi
          </a>
          {" · "}
          <a className="underline decoration-[#c8bfb0] underline-offset-2" href="https://github.com/ElSacho/EpICL">
            código e pesos
          </a>
        </p>
      </footer>
    </div>
  );
}

function Field({ children }: { children: string }) {
  return (
    <p className="mb-2 text-[11px] font-medium uppercase tracking-[0.14em] text-[#5e574c]">{children}</p>
  );
}

function Chip({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <Button
      type="button"
      size="sm"
      variant={active ? "default" : "outline"}
      aria-pressed={active}
      className="cursor-pointer"
      onClick={onClick}
    >
      {children}
    </Button>
  );
}

function Card({ title, big, body, accent }: { title: string; big: string; body: string; accent: string }) {
  return (
    <article className="rounded-xl border border-[#ddd4c4] bg-[#fbf7f0] p-4" style={{ borderTop: `3px solid ${accent}` }}>
      <h2 className="text-[11px] font-medium uppercase tracking-[0.14em] text-[#5e574c]">{title}</h2>
      <p className="mt-2 font-serif text-[1.65rem] leading-none tabular-nums text-[#1c1915]">{big}</p>
      <p className="mt-2 text-sm leading-relaxed text-[#3a342c]">{body}</p>
    </article>
  );
}

function Legend({ truth }: { truth: boolean }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-[#3a342c]">
      <li className="flex items-center gap-1.5">
        <span className="inline-block h-0.5 w-4 bg-[#1d3c6e]" /> média
      </li>
      <li className="flex items-center gap-1.5">
        <span className="inline-block h-2 w-4 bg-[rgba(92,62,140,0.35)]" /> 90% da função
      </li>
      <li className="flex items-center gap-1.5">
        <span className="inline-block w-4 border-t border-dashed border-[#c4512c]" /> 90% de um y novo
      </li>
      {truth ? (
        <li className="flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 bg-[#1b7a6e]" /> verdade
        </li>
      ) : null}
      <li className="flex items-center gap-1.5">
        <span className="inline-block h-2 w-4 bg-[rgba(196,81,44,0.35)]" /> σ_a
      </li>
      <li className="flex items-center gap-1.5">
        <span className="inline-block h-0.5 w-4 bg-[#5c3e8c]" /> σ_e
      </li>
    </ul>
  );
}

function samePreset(spec: Spec, preset: Spec): boolean {
  return (
    spec.fn === preset.fn &&
    spec.noise === preset.noise &&
    spec.family === preset.family &&
    spec.n === preset.n &&
    spec.gap === preset.gap &&
    spec.dataLo === preset.dataLo &&
    spec.dataHi === preset.dataHi
  );
}
