import { splitFloat64 } from '../engine/precision.js';

export const REFERENCE_BLOCK_SIZE = 8;
export const MAX_REFERENCE_ORBITS = 5;
const BLOCK_TEXELS = 7;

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

function identityMatrix() {
  return [1, 0, 0, 0, 1, 0, 0, 0, 1];
}

function multiplyMatrices(a, b) {
  const result = Array(9).fill(0);
  for (let row = 0; row < 3; row += 1) {
    for (let column = 0; column < 3; column += 1) {
      for (let inner = 0; inner < 3; inner += 1) {
        result[row * 3 + column] += a[row * 3 + inner] * b[inner * 3 + column];
      }
    }
  }
  return result;
}

function addMatrices(a, b) {
  return a.map((component, index) => component + b[index]);
}

function matrixNorm(matrix) {
  return Math.hypot(...matrix);
}

function matrixDeterminant(matrix) {
  return matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7])
    - matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6])
    + matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
}

function minimumSingularValueLowerBound(matrix) {
  const upperBound = matrixNorm(matrix);
  if (upperBound === 0 || !Number.isFinite(upperBound)) return 0;
  return Math.abs(matrixDeterminant(matrix)) / (upperBound * upperBound);
}

function normalizeMatrix(matrix) {
  const maximum = Math.max(...matrix.map(Math.abs));
  if (maximum === 0) return { mantissa: Array(9).fill(0), exponent2: 0 };
  const exponent2 = Math.floor(Math.log2(maximum));
  const factor = 2 ** -exponent2;
  return { mantissa: matrix.map((component) => component * factor), exponent2 };
}

function referenceConditioningRadius(reference, step) {
  const offset = step * 3;
  const x = reference.positions[offset];
  const z = reference.positions[offset + 2];
  const polarRadius = Math.hypot(x, z);
  if (step >= reference.steps) return Math.min(reference.radii[step], polarRadius);
  const jacobian = reference.jacobians.subarray(step * 9, step * 9 + 9);
  const upperBound = matrixNorm(jacobian);
  const lowerBound = minimumSingularValueLowerBound(jacobian);
  const conditioning = upperBound === 0 ? 0 : Math.min(1, lowerBound / upperBound);
  return Math.min(reference.radii[step], polarRadius) * conditioning;
}

function packReferenceBlocks(reference) {
  const blockCount = Math.ceil(reference.steps / REFERENCE_BLOCK_SIZE);
  const data = new Float32Array(Math.max(1, blockCount * BLOCK_TEXELS) * 4);
  for (let block = 0; block < blockCount; block += 1) {
    const start = block * REFERENCE_BLOCK_SIZE;
    const length = Math.min(REFERENCE_BLOCK_SIZE, reference.steps - start);
    let transform = identityMatrix();
    let centerTransform = Array(9).fill(0);
    let maximumTransformNorm = 1;
    let maximumCenterNorm = 0;
    let minimumRadius = Number.POSITIVE_INFINITY;
    for (let offset = 0; offset < length; offset += 1) {
      const step = start + offset;
      const jacobian = Array.from(reference.jacobians.subarray(step * 9, step * 9 + 9));
      transform = multiplyMatrices(jacobian, transform);
      centerTransform = addMatrices(multiplyMatrices(jacobian, centerTransform), identityMatrix());
      maximumTransformNorm = Math.max(maximumTransformNorm, matrixNorm(transform));
      maximumCenterNorm = Math.max(maximumCenterNorm, matrixNorm(centerTransform));
      minimumRadius = Math.min(
        minimumRadius,
        referenceConditioningRadius(reference, step),
        referenceConditioningRadius(reference, step + 1),
      );
    }
    const normalizedTransform = normalizeMatrix(transform);
    const normalizedCenter = normalizeMatrix(centerTransform);
    const textureBase = block * BLOCK_TEXELS;
    for (let row = 0; row < 3; row += 1) {
      for (let column = 0; column < 3; column += 1) {
        data[(textureBase + row) * 4 + column] = normalizedTransform.mantissa[row * 3 + column];
        data[(textureBase + 3 + row) * 4 + column] = normalizedCenter.mantissa[row * 3 + column];
      }
      data[(textureBase + row) * 4 + 3] = normalizedTransform.exponent2;
      data[(textureBase + 3 + row) * 4 + 3] = normalizedCenter.exponent2;
    }
    data[(textureBase + 6) * 4] = length;
    data[(textureBase + 6) * 4 + 1] = Math.log2(Math.max(maximumTransformNorm, Number.MIN_VALUE));
    data[(textureBase + 6) * 4 + 2] = Math.log2(Math.max(maximumCenterNorm, Number.MIN_VALUE));
    data[(textureBase + 6) * 4 + 3] = Math.log2(Math.max(minimumRadius, Number.MIN_VALUE));
  }
  return { data, blockCount, width: Math.max(1, blockCount * BLOCK_TEXELS) };
}

export function packReferenceOrbit(reference) {
  assertReference(reference);
  const positions = packSplitVectors(reference.positions);
  for (let step = 0; step <= reference.steps; step += 1) {
    positions.high[step * 4 + 3] = reference.radii[step];
    positions.low[step * 4 + 3] = referenceConditioningRadius(reference, step);
  }
  const blocks = packReferenceBlocks(reference);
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
    blockData: blocks.data,
    blockCount: blocks.blockCount,
    blockWidth: blocks.width,
    blockSize: REFERENCE_BLOCK_SIZE,
    centerHigh,
    centerLow,
  };
}

function copyTextureRow(target, targetWidth, row, source) {
  target.set(source, row * targetWidth * 4);
}

export function packReferenceSet(references) {
  if (!Array.isArray(references) || references.length === 0 || references.length > MAX_REFERENCE_ORBITS) {
    throw new RangeError(`Reference sets must contain between 1 and ${MAX_REFERENCE_ORBITS} orbits.`);
  }
  const packed = references.map(packReferenceOrbit);
  const count = packed.length;
  const positionWidth = Math.max(...packed.map((reference) => reference.positionWidth));
  const jacobianWidth = Math.max(...packed.map((reference) => reference.jacobianWidth));
  const blockWidth = Math.max(...packed.map((reference) => reference.blockWidth));
  const positionsHigh = new Float32Array(positionWidth * count * 4);
  const positionsLow = new Float32Array(positionWidth * count * 4);
  const jacobianRows = new Float32Array(jacobianWidth * count * 4);
  const blockData = new Float32Array(blockWidth * count * 4);
  const steps = new Int32Array(MAX_REFERENCE_ORBITS);
  const blockCounts = new Int32Array(MAX_REFERENCE_ORBITS);
  const localOffsets = new Float32Array(MAX_REFERENCE_ORBITS * 3);

  for (let index = 0; index < count; index += 1) {
    const reference = references[index];
    const orbit = packed[index];
    copyTextureRow(positionsHigh, positionWidth, index, orbit.positionsHigh);
    copyTextureRow(positionsLow, positionWidth, index, orbit.positionsLow);
    copyTextureRow(jacobianRows, jacobianWidth, index, orbit.jacobianRows);
    copyTextureRow(blockData, blockWidth, index, orbit.blockData);
    steps[index] = orbit.steps;
    blockCounts[index] = orbit.blockCount;
    const localOffset = reference.localOffset ?? [0, 0, 0];
    if (!Array.isArray(localOffset) || localOffset.length !== 3 || !localOffset.every(Number.isFinite)) {
      throw new TypeError('Reference local offsets must contain three finite numbers.');
    }
    localOffsets.set(localOffset, index * 3);
  }

  return {
    count,
    positionWidth,
    jacobianWidth,
    blockWidth,
    positionsHigh,
    positionsLow,
    jacobianRows,
    blockData,
    steps,
    blockCounts,
    localOffsets,
    centerHigh: packed[0].centerHigh,
    centerLow: packed[0].centerLow,
  };
}
