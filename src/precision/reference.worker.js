import { computeReferenceOrbit } from './mandelbulbReference.js';

self.addEventListener('message', (event) => {
  const { requestId, type, options } = event.data;
  if (type !== 'compute-reference') return;
  const started = performance.now();
  try {
    const result = computeReferenceOrbit(options);
    const durationMs = performance.now() - started;
    self.postMessage(
      { type: 'reference-complete', requestId, result: { ...result, durationMs } },
      [result.positions.buffer, result.radii.buffer, result.jacobians.buffer],
    );
  } catch (error) {
    self.postMessage({
      type: 'reference-error',
      requestId,
      error: error instanceof Error ? error.message : String(error),
    });
  }
});
