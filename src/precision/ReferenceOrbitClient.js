export class ReferenceOrbitClient {
  constructor() {
    this.worker = null;
    this.pending = null;
    this.requestId = 0;
  }

  #createWorker() {
    return new Worker(new URL('./reference.worker.js', import.meta.url), { type: 'module' });
  }

  compute(options) {
    this.cancel('Superseded by a newer reference request.');
    this.worker = this.#createWorker();
    const requestId = ++this.requestId;
    return new Promise((resolve, reject) => {
      this.pending = { requestId, reject };
      this.worker.addEventListener('message', (event) => {
        if (event.data.requestId !== requestId) return;
        this.pending = null;
        this.worker?.terminate();
        this.worker = null;
        if (event.data.type === 'reference-error') reject(new Error(event.data.error));
        else resolve(event.data.result);
      });
      this.worker.addEventListener('error', (event) => {
        if (this.pending?.requestId !== requestId) return;
        this.pending = null;
        this.worker?.terminate();
        this.worker = null;
        reject(new Error(event.message || 'Reference worker failed.'));
      });
      this.worker.postMessage({ type: 'compute-reference', requestId, options });
    });
  }

  cancel(reason = 'Reference computation cancelled.') {
    if (!this.worker) return;
    this.worker.terminate();
    this.worker = null;
    const pending = this.pending;
    this.pending = null;
    if (pending) pending.reject(new DOMException(reason, 'AbortError'));
  }

  dispose() {
    this.cancel('Reference client disposed.');
  }
}
