import { fitProcess, type FitInput } from "./process";

type Job = FitInput & { id: number };

self.onmessage = (event: MessageEvent<Job>) => {
  const job = event.data;
  const result = fitProcess(job);
  self.postMessage({ ...result, id: job.id });
};
