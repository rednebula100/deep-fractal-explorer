import {
  computeReferenceOrbit,
  createDecimalType,
  encodeReferenceOrbitDelta,
  refineReferenceCenter,
  refineReferenceCenterNumber,
} from './mandelbulbReference.js';

function offsetCenter(center, direction, scale, factor, precisionDigits) {
  const DecimalType = createDecimalType(precisionDigits);
  const distance = new DecimalType(scale).times(factor);
  return {
    x: new DecimalType(center.x).plus(distance.times(direction.x)).toString(),
    y: new DecimalType(center.y).plus(distance.times(direction.y)).toString(),
    z: new DecimalType(center.z).plus(distance.times(direction.z)).toString(),
  };
}

function localOffsetFromOrigin(center, origin, scale, precisionDigits) {
  if (!origin || !scale) return [0, 0, 0];
  const DecimalType = createDecimalType(precisionDigits);
  const divisor = new DecimalType(scale);
  return ['x', 'y', 'z'].map((axis) => (
    new DecimalType(center[axis]).minus(origin[axis]).dividedBy(divisor).toNumber()
  ));
}

self.addEventListener('message', (event) => {
  const { requestId, type, options } = event.data;
  if (type !== 'compute-reference') return;
  const started = performance.now();
  try {
    const useFloat64Refinement = options.refineSurface && Number(options.refineSurface.scale) >= 1e-9;
    const refinement = options.refineSurface
      ? (useFloat64Refinement ? refineReferenceCenterNumber : refineReferenceCenter)({
        center: options.center,
        direction: options.refineSurface.direction,
        scale: options.refineSurface.scale,
        precisionDigits: options.precisionDigits,
        iterations: options.refineSurface.iterations ?? options.iterations,
        bailout: options.bailout ?? 4,
        refinementBits: options.refineSurface.refinementBits ?? 36,
      })
      : null;
    const baseCenter = refinement?.center ?? options.center;
    const requestedBias = options.refineSurface?.interiorBias ?? 0;
    const biasFactors = refinement?.bracketed && requestedBias > 0
      ? [requestedBias, requestedBias * 4, requestedBias * 16]
      : [0];
    let result;
    let appliedBias = 0;
    for (const biasFactor of biasFactors) {
      const candidateCenter = biasFactor > 0
        ? offsetCenter(
          baseCenter,
          options.refineSurface.direction,
          options.refineSurface.scale,
          biasFactor,
          options.precisionDigits,
        )
        : baseCenter;
      result = computeReferenceOrbit({
        ...options,
        center: candidateCenter,
        includeExact: options.includeExact || Boolean(options.rebaseOriginOrbit),
        refineSurface: undefined,
      });
      appliedBias = biasFactor;
      if (!result.escaped) break;
    }
    if (refinement) result.refinement = { ...refinement, interiorBias: appliedBias };
    if (options.rebaseOriginOrbit) {
      const rebaseDelta = encodeReferenceOrbitDelta(
        result.exactOrbit,
        options.rebaseOriginOrbit,
        options.precisionDigits,
      );
      result.rebaseDeltaMantissas = rebaseDelta.mantissas;
      result.rebaseDeltaExponents = rebaseDelta.exponents;
      result.rebaseDeltaLayout = 'xyz-relative-to-primary-orbit';
      if (!options.retainExactOrbit) result.exactOrbit = undefined;
    }
    result.localOffset = localOffsetFromOrigin(
      result.center,
      options.localOrigin,
      options.refineSurface?.scale,
      options.precisionDigits,
    );
    const durationMs = performance.now() - started;
    self.postMessage(
      { type: 'reference-complete', requestId, result: { ...result, durationMs } },
      [
        result.positions.buffer,
        result.radii.buffer,
        result.jacobians.buffer,
        result.positionMantissas.buffer,
        result.positionExponents.buffer,
        result.radiusMantissas.buffer,
        result.radiusExponents.buffer,
        result.poleRadiusMantissas.buffer,
        result.poleRadiusExponents.buffer,
        result.jacobianMantissas.buffer,
        result.jacobianExponents.buffer,
        result.hessians.buffer,
        result.hessianMantissas.buffer,
        result.hessianExponents.buffer,
        result.hessianValid.buffer,
        ...(result.rebaseDeltaMantissas ? [
          result.rebaseDeltaMantissas.buffer,
          result.rebaseDeltaExponents.buffer,
        ] : []),
      ],
    );
  } catch (error) {
    self.postMessage({
      type: 'reference-error',
      requestId,
      error: error instanceof Error ? error.message : String(error),
    });
  }
});
