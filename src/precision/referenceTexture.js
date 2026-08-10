import { splitFloat64 } from '../engine/precision.js';

function assertReference(reference) {
  if (reference?.schemaVersion !== 1 || reference.formula !== 'mandelbulb-power-8-spherical') {
    throw new TypeError('Unsupported reference orbit schema or formula.');
  }
  if (!(reference.positions instanceof Float64Array) || !(reference.jacobians instanceof Float64Array)) {
    throw new TypeError('Reference positions and Jacobians must be Float64Array values.');
  }
  if (reference.positions.length !== (reference.steps + 1) * 3 || reference.jacobians.length !== reference.steps * 9) {
    throw new RangeError('Reference orbit buffers do not match the declared step count.');
  }
}

function packSplitVectors(values) {
  const vectorCount = values.length / 3;
  const high = new Float32Array(vectorCount * 4);
  const low = new Float32Array(vectorCount * 4);
  for (let vector = 0; vector < vectorCount; vector += 1) {
    for (let axis = 0; axis < 3; axis += 1) {
      const [componentHigh, componentLow] = splitFloat64(values[vector * 3 + axis]);
      high[vector * 4 + axis] = componentHigh;
      low[vector * 4 + axis] = componentLow;
    }
  }
  return { high, low };
}

export function packReferenceOrbit(reference) {
  assertReference(reference);
  const positions = packSplitVectors(reference.positions);
  const jacobianRows = new Float32Array(Math.max(1, reference.steps * 3) * 4);
  for (let step = 0; step < reference.steps; step += 1) {
    for (let row = 0; row < 3; row += 1) {
      const textureOffset = (step * 3 + row) * 4;
      const matrixOffset = step * 9 + row * 3;
      jacobianRows[textureOffset] = reference.jacobians[matrixOffset];
      jacobianRows[textureOffset + 1] = reference.jacobians[matrixOffset + 1];
      jacobianRows[textureOffset + 2] = reference.jacobians[matrixOffset + 2];
    }
  }

  const centerNumbers = [Number(reference.center.x), Number(reference.center.y), Number(reference.center.z)];
  const centerHigh = new Float32Array(3);
  const centerLow = new Float32Array(3);
  for (let axis = 0; axis < 3; axis += 1) {
    const [high, low] = splitFloat64(centerNumbers[axis]);
    centerHigh[axis] = high;
    centerLow[axis] = low;
  }

  return {
    steps: reference.steps,
    positionWidth: reference.steps + 1,
    jacobianWidth: Math.max(1, reference.steps * 3),
    positionsHigh: positions.high,
    positionsLow: positions.low,
    jacobianRows,
    centerHigh,
    centerLow,
  };
}
