import { splitFloat64 } from '../engine/precision.js';

export const MAX_REFERENCE_ORBITS = 5;
export const MAX_BLA_LEVELS = 9;
export const REFERENCE_BLOCK_TEXELS = 8;
const packedReferenceCache = new WeakMap();

function assertReference(reference) {
  if (reference?.schemaVersion !== 2 || reference.formula !== 'mandelbulb-power-8-spherical') {
    throw new TypeError('Unsupported reference orbit schema or formula.');
  }
  if (!(reference.positions instanceof Float64Array) || !(reference.jacobians instanceof Float64Array)) {
    throw new TypeError('Reference positions and Jacobians must be Float64Array values.');
  }
  if (reference.positions.length !== (reference.steps + 1) * 3 || reference.jacobians.length !== reference.steps * 9) {
    throw new RangeError('Reference orbit buffers do not match the declared step count.');
  }
  const fullRangeBuffers = [
    reference.positionMantissas,
    reference.radiusMantissas,
    reference.jacobianMantissas,
  ];
  const exponentBuffers = [
    reference.positionExponents,
    reference.radiusExponents,
    reference.jacobianExponents,
  ];
  if (!fullRangeBuffers.every((buffer) => buffer instanceof Float64Array)
    || !exponentBuffers.every((buffer) => buffer instanceof Int32Array)) {
    throw new TypeError('Reference orbit is missing full-range mantissa/exponent buffers.');
  }
  if (reference.positionMantissas.length !== (reference.steps + 1) * 3
    || reference.positionExponents.length !== reference.steps + 1
    || reference.radiusMantissas.length !== reference.steps + 1
    || reference.radiusExponents.length !== reference.steps + 1
    || reference.jacobianMantissas.length !== reference.steps * 9
    || reference.jacobianExponents.length !== reference.steps) {
    throw new RangeError('Full-range reference buffers do not match the declared step count.');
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

function normalizeMatrix(matrix, exponent2 = 0) {
  const maximum = Math.max(...matrix.map(Math.abs));
  if (maximum === 0) return { mantissa: Array(9).fill(0), exponent2: 0 };
  const shift = Math.floor(Math.log2(maximum));
  const factor = 2 ** -shift;
  return { mantissa: matrix.map((component) => component * factor), exponent2: exponent2 + shift };
}

function scaledMatrixLog2Norm(matrix) {
  const norm = matrixNorm(matrix.mantissa);
  return norm === 0 ? Number.NEGATIVE_INFINITY : Math.log2(norm) + matrix.exponent2;
}

function multiplyScaledMatrices(a, b) {
  return normalizeMatrix(multiplyMatrices(a.mantissa, b.mantissa), a.exponent2 + b.exponent2);
}

function addScaledMatrices(a, b) {
  const aLog2 = scaledMatrixLog2Norm(a);
  const bLog2 = scaledMatrixLog2Norm(b);
  if (!Number.isFinite(aLog2)) return { mantissa: [...b.mantissa], exponent2: b.exponent2 };
  if (!Number.isFinite(bLog2)) return { mantissa: [...a.mantissa], exponent2: a.exponent2 };
  const exponent2 = Math.max(a.exponent2, b.exponent2);
  const scaleA = a.exponent2 - exponent2 < -1074 ? 0 : 2 ** (a.exponent2 - exponent2);
  const scaleB = b.exponent2 - exponent2 < -1074 ? 0 : 2 ** (b.exponent2 - exponent2);
  return normalizeMatrix(
    a.mantissa.map((component, index) => component * scaleA + b.mantissa[index] * scaleB),
    exponent2,
  );
}

function normalizeScaledScalar(mantissa, exponent2 = 0) {
  if (mantissa === 0) return { mantissa: 0, exponent2: 0 };
  const shift = Math.floor(Math.log2(Math.abs(mantissa)));
  return { mantissa: mantissa * (2 ** -shift), exponent2: exponent2 + shift };
}

function multiplyScaledScalars(a, b) {
  return normalizeScaledScalar(a.mantissa * b.mantissa, a.exponent2 + b.exponent2);
}

function addScaledScalars(a, b) {
  if (a.mantissa === 0) return { ...b };
  if (b.mantissa === 0) return { ...a };
  const exponent2 = Math.max(a.exponent2, b.exponent2);
  const scaleA = a.exponent2 - exponent2 < -1074 ? 0 : 2 ** (a.exponent2 - exponent2);
  const scaleB = b.exponent2 - exponent2 < -1074 ? 0 : 2 ** (b.exponent2 - exponent2);
  return normalizeScaledScalar(a.mantissa * scaleA + b.mantissa * scaleB, exponent2);
}

function log2Sum(a, b) {
  if (!Number.isFinite(a)) return b;
  if (!Number.isFinite(b)) return a;
  const maximum = Math.max(a, b);
  return maximum + Math.log2(1 + 2 ** (Math.min(a, b) - maximum));
}

function referenceRadiusLog2(reference, step) {
  const mantissa = reference.radiusMantissas[step];
  return mantissa === 0
    ? Number.NEGATIVE_INFINITY
    : Math.log2(Math.abs(mantissa)) + reference.radiusExponents[step];
}

function referenceConditioningLog2(reference, step) {
  const offset = step * 3;
  const positionExponent = reference.positionExponents[step];
  const polarMantissa = Math.hypot(
    reference.positionMantissas[offset],
    reference.positionMantissas[offset + 2],
  );
  const polarLog2 = polarMantissa === 0
    ? Number.NEGATIVE_INFINITY
    : Math.log2(polarMantissa) + positionExponent;
  const baseLog2 = Math.min(referenceRadiusLog2(reference, step), polarLog2);
  if (step >= reference.steps) return baseLog2;
  const jacobian = reference.jacobianMantissas.subarray(step * 9, step * 9 + 9);
  const upperBound = matrixNorm(jacobian);
  const lowerBound = minimumSingularValueLowerBound(jacobian);
  const conditioning = upperBound === 0 ? 0 : Math.min(1, lowerBound / upperBound);
  return conditioning === 0 ? Number.NEGATIVE_INFINITY : baseLog2 + Math.log2(conditioning);
}

function normalizedScalarFromLog2(log2Value) {
  if (!Number.isFinite(log2Value)) return { mantissa: 0, exponent2: 0 };
  const exponent2 = Math.floor(log2Value);
  return { mantissa: 2 ** (log2Value - exponent2), exponent2 };
}

function referenceDerivativeMultiplier(reference, step) {
  const radiusMantissa = reference.radiusMantissas[step];
  if (radiusMantissa === 0) return { mantissa: 0, exponent2: 0 };
  return normalizeScaledScalar(
    8 * (Math.abs(radiusMantissa) ** 7),
    reference.radiusExponents[step] * 7,
  );
}

function createReferenceStepBlock(reference, step) {
  const transform = normalizeMatrix(
    Array.from(reference.jacobianMantissas.subarray(step * 9, step * 9 + 9)),
    reference.jacobianExponents[step],
  );
  const centerTransform = normalizeMatrix(identityMatrix());
  const minimumRadiusLog2 = Math.min(
    referenceConditioningLog2(reference, step),
    referenceConditioningLog2(reference, step + 1),
  );
  return {
    length: 1,
    transform,
    centerTransform,
    derivativeTransform: referenceDerivativeMultiplier(reference, step),
    derivativeCenter: { mantissa: 1, exponent2: 0 },
    maximumTransformLog2: Math.max(0, scaledMatrixLog2Norm(transform)),
    maximumCenterLog2: scaledMatrixLog2Norm(centerTransform),
    minimumRadiusLog2,
    valid: Number.isFinite(minimumRadiusLog2),
  };
}

function mergeReferenceBlocks(first, second) {
  const transform = multiplyScaledMatrices(second.transform, first.transform);
  const centerTransform = addScaledMatrices(
    multiplyScaledMatrices(second.transform, first.centerTransform),
    second.centerTransform,
  );
  const derivativeTransform = multiplyScaledScalars(
    second.derivativeTransform,
    first.derivativeTransform,
  );
  const derivativeCenter = addScaledScalars(
    multiplyScaledScalars(second.derivativeTransform, first.derivativeCenter),
    second.derivativeCenter,
  );
  const secondInputPrefixes = second.maximumTransformLog2 + scaledMatrixLog2Norm(first.transform);
  const secondCenterPrefixes = log2Sum(
    second.maximumTransformLog2 + scaledMatrixLog2Norm(first.centerTransform),
    second.maximumCenterLog2,
  );
  return {
    length: first.length + second.length,
    transform,
    centerTransform,
    derivativeTransform,
    derivativeCenter,
    maximumTransformLog2: Math.max(first.maximumTransformLog2, secondInputPrefixes),
    maximumCenterLog2: Math.max(first.maximumCenterLog2, secondCenterPrefixes),
    minimumRadiusLog2: Math.min(first.minimumRadiusLog2, second.minimumRadiusLog2),
    valid: first.valid && second.valid,
  };
}

function writeReferenceBlock(data, textureBase, block) {
  for (let row = 0; row < 3; row += 1) {
    for (let column = 0; column < 3; column += 1) {
      data[(textureBase + row) * 4 + column] = block.transform.mantissa[row * 3 + column];
      data[(textureBase + 3 + row) * 4 + column] = block.centerTransform.mantissa[row * 3 + column];
    }
    data[(textureBase + row) * 4 + 3] = block.transform.exponent2;
    data[(textureBase + 3 + row) * 4 + 3] = block.centerTransform.exponent2;
  }
  data[(textureBase + 6) * 4] = block.length;
  data[(textureBase + 6) * 4 + 1] = block.maximumTransformLog2;
  data[(textureBase + 6) * 4 + 2] = block.maximumCenterLog2;
  data[(textureBase + 6) * 4 + 3] = block.valid ? block.minimumRadiusLog2 : -1e30;
  data[(textureBase + 7) * 4] = block.derivativeTransform.mantissa;
  data[(textureBase + 7) * 4 + 1] = block.derivativeTransform.exponent2;
  data[(textureBase + 7) * 4 + 2] = block.derivativeCenter.mantissa;
  data[(textureBase + 7) * 4 + 3] = block.derivativeCenter.exponent2;
}

function packReferenceBlocks(reference) {
  let currentLevel = Array.from(
    { length: reference.steps },
    (_, step) => createReferenceStepBlock(reference, step),
  );
  const levels = [];
  while (currentLevel.length > 1 && levels.length < MAX_BLA_LEVELS) {
    const nextLevel = [];
    for (let index = 0; index < currentLevel.length; index += 2) {
      nextLevel.push(index + 1 < currentLevel.length
        ? mergeReferenceBlocks(currentLevel[index], currentLevel[index + 1])
        : currentLevel[index]);
    }
    levels.push(nextLevel);
    currentLevel = nextLevel;
  }

  const blockWidth = Math.max(
    1,
    (levels[0]?.length ?? 0) * REFERENCE_BLOCK_TEXELS,
  );
  const blockHeight = Math.max(1, levels.length);
  const data = new Float32Array(blockWidth * blockHeight * 4);
  for (let level = 0; level < levels.length; level += 1) {
    for (let block = 0; block < levels[level].length; block += 1) {
      const textureBase = level * blockWidth + block * REFERENCE_BLOCK_TEXELS;
      writeReferenceBlock(data, textureBase, levels[level][block]);
    }
  }
  return {
    data,
    blockCount: levels.reduce((sum, level) => sum + level.length, 0),
    levelCount: levels.length,
    width: blockWidth,
    height: blockHeight,
  };
}

export function packReferenceOrbit(reference) {
  assertReference(reference);
  const positions = packSplitVectors(reference.positions);
  const scaledPositions = new Float32Array((reference.steps + 1) * 4);
  const orbitMeta = new Float32Array((reference.steps + 1) * 4);
  for (let step = 0; step <= reference.steps; step += 1) {
    positions.high[step * 4 + 3] = reference.radii[step];
    const conditioning = normalizedScalarFromLog2(referenceConditioningLog2(reference, step));
    positions.low[step * 4 + 3] = conditioning.exponent2 > -120
      ? conditioning.mantissa * (2 ** conditioning.exponent2)
      : 0;
    const positionOffset = step * 3;
    const textureOffset = step * 4;
    scaledPositions[textureOffset] = reference.positionMantissas[positionOffset];
    scaledPositions[textureOffset + 1] = reference.positionMantissas[positionOffset + 1];
    scaledPositions[textureOffset + 2] = reference.positionMantissas[positionOffset + 2];
    scaledPositions[textureOffset + 3] = reference.positionExponents[step];
    orbitMeta[textureOffset] = reference.radiusMantissas[step];
    orbitMeta[textureOffset + 1] = reference.radiusExponents[step];
    orbitMeta[textureOffset + 2] = conditioning.mantissa;
    orbitMeta[textureOffset + 3] = conditioning.exponent2;
  }
  const blocks = packReferenceBlocks(reference);
  const jacobianRows = new Float32Array(Math.max(1, reference.steps * 3) * 4);
  const scaledJacobianRows = new Float32Array(Math.max(1, reference.steps * 3) * 4);
  for (let step = 0; step < reference.steps; step += 1) {
    for (let row = 0; row < 3; row += 1) {
      const textureOffset = (step * 3 + row) * 4;
      const matrixOffset = step * 9 + row * 3;
      jacobianRows[textureOffset] = reference.jacobians[matrixOffset];
      jacobianRows[textureOffset + 1] = reference.jacobians[matrixOffset + 1];
      jacobianRows[textureOffset + 2] = reference.jacobians[matrixOffset + 2];
      scaledJacobianRows[textureOffset] = reference.jacobianMantissas[matrixOffset];
      scaledJacobianRows[textureOffset + 1] = reference.jacobianMantissas[matrixOffset + 1];
      scaledJacobianRows[textureOffset + 2] = reference.jacobianMantissas[matrixOffset + 2];
      scaledJacobianRows[textureOffset + 3] = reference.jacobianExponents[step];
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
    scaledPositions,
    orbitMeta,
    jacobianRows,
    scaledJacobianRows,
    blockData: blocks.data,
    blockCount: blocks.blockCount,
    blockLevelCount: blocks.levelCount,
    blockWidth: blocks.width,
    blockHeight: blocks.height,
    centerHigh,
    centerLow,
  };
}

function copyTextureRow(target, targetWidth, row, source) {
  target.set(source, row * targetWidth * 4);
}

function copyTextureHierarchy(target, targetWidth, referenceIndex, source) {
  for (let level = 0; level < source.blockLevelCount; level += 1) {
    const sourceStart = level * source.blockWidth * 4;
    const sourceEnd = sourceStart + source.blockWidth * 4;
    const targetRow = referenceIndex * MAX_BLA_LEVELS + level;
    target.set(source.blockData.subarray(sourceStart, sourceEnd), targetRow * targetWidth * 4);
  }
}

export function packReferenceSet(references) {
  if (!Array.isArray(references) || references.length === 0 || references.length > MAX_REFERENCE_ORBITS) {
    throw new RangeError(`Reference sets must contain between 1 and ${MAX_REFERENCE_ORBITS} orbits.`);
  }
  const packed = references.map((reference) => {
    const cached = packedReferenceCache.get(reference);
    if (cached) return cached;
    const result = packReferenceOrbit(reference);
    packedReferenceCache.set(reference, result);
    return result;
  });
  const count = packed.length;
  const positionWidth = Math.max(...packed.map((reference) => reference.positionWidth));
  const jacobianWidth = Math.max(...packed.map((reference) => reference.jacobianWidth));
  const blockWidth = Math.max(...packed.map((reference) => reference.blockWidth));
  const blockHeight = count * MAX_BLA_LEVELS;
  const positionsHigh = new Float32Array(positionWidth * count * 4);
  const positionsLow = new Float32Array(positionWidth * count * 4);
  const scaledPositions = new Float32Array(positionWidth * count * 4);
  const orbitMeta = new Float32Array(positionWidth * count * 4);
  const jacobianRows = new Float32Array(jacobianWidth * count * 4);
  const scaledJacobianRows = new Float32Array(jacobianWidth * count * 4);
  const blockData = new Float32Array(blockWidth * blockHeight * 4);
  const steps = new Int32Array(MAX_REFERENCE_ORBITS);
  const blockLevelCounts = new Int32Array(MAX_REFERENCE_ORBITS);
  const localOffsets = new Float32Array(MAX_REFERENCE_ORBITS * 3);

  for (let index = 0; index < count; index += 1) {
    const reference = references[index];
    const orbit = packed[index];
    copyTextureRow(positionsHigh, positionWidth, index, orbit.positionsHigh);
    copyTextureRow(positionsLow, positionWidth, index, orbit.positionsLow);
    copyTextureRow(scaledPositions, positionWidth, index, orbit.scaledPositions);
    copyTextureRow(orbitMeta, positionWidth, index, orbit.orbitMeta);
    copyTextureRow(jacobianRows, jacobianWidth, index, orbit.jacobianRows);
    copyTextureRow(scaledJacobianRows, jacobianWidth, index, orbit.scaledJacobianRows);
    copyTextureHierarchy(blockData, blockWidth, index, orbit);
    steps[index] = orbit.steps;
    blockLevelCounts[index] = orbit.blockLevelCount;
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
    blockHeight,
    positionsHigh,
    positionsLow,
    scaledPositions,
    orbitMeta,
    jacobianRows,
    scaledJacobianRows,
    blockData,
    steps,
    blockLevelCounts,
    localOffsets,
    centerHigh: packed[0].centerHigh,
    centerLow: packed[0].centerLow,
  };
}
