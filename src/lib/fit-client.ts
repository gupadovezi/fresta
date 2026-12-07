import { fitProcess, type FitInput, type FitResult } from "./process";

export type FitJob = FitInput & { id: number };
export type FitResponse = FitResult & { id: number };

export type Fitter = {
  run: (job: FitJob) => void;
  terminate: () => void;
};

export function createFitter(onResult: (result: FitResponse) => void): Fitter {
  let worker: Worker | null = null;
  let running = false;
  let queued: FitJob | null = null;
  let inflight: FitJob | null = null;

  const finish = (result: FitResponse) => {
    inflight = null;
    running = false;
    onResult(result);
    pump();
  };

  const runHere = (job: FitJob) => {
    setTimeout(() => finish({ ...fitProcess(job), id: job.id }), 0);
  };

  const pump = () => {
    if (running || !queued) return;
    const job = queued;
    queued = null;
    inflight = job;
    running = true;
    if (!worker) {
      runHere(job);
      return;
    }
    worker.postMessage(job);
  };

  try {
    worker = new Worker(new URL("./fit.worker.ts", import.meta.url));
    worker.onmessage = (event: MessageEvent<FitResponse>) => finish(event.data);
    worker.onerror = () => {
      const job = inflight;
      worker?.terminate();
      worker = null;
      running = false;
      inflight = null;
      if (job) runHere(job);
      else pump();
    };
  } catch {
    worker = null;
  }

  return {
    run(job) {
      queued = job;
      pump();
    },
    terminate() {
      queued = null;
      worker?.terminate();
      worker = null;
    },
  };
}
