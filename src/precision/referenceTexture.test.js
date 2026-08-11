import { describe, expect, it } from 'vitest';
import { computeReferenceOrbit, encodeReferenceOrbitDelta } from './mandelbulbReference.js';
import {
  MAX_BLA_LEVELS,
  REFERENCE_BLOCK_TEXELS,
  REFERENCE_HESSIAN_ROWS,
  packReferenceOrbit,
  packReferenceSet,
} from './referenceTexture.js';

function hierarchyElementCount(stepCount) {
  let count = stepCount;
  let total = 0;
  while (count > 1) {
    count = Math.ceil(count / 2);
    total += count;
  }
  return total;
}

function packedMatrix(packed, level, block, matrixOffset) {
  const base = level * packed.blockWidth * 4
    + (block * REFERENCE_BLOCK_TEXELS + matrixOffset) * 4;
  const exponent2 = packed.blockData[base + 3];
  const scale = 2 ** exponent2;
  return [0, 1, 2].flatMap((row) => [0, 1, 2].map((column) => (
    packed.blockData[base + row * 4 + column] * scale
  )));
}

function applyMatrix(matrix, vector) {
  return [0, 1, 2].map((row) => (
    matrix[row * 3] * vector[0]
    + matrix[row * 3 + 1] * vector[1]
    + matrix[row * 3 + 2] * vector[2]
  ));
}

function multiplyMatrices(a, b) {
  return Array.from({ length: 9 }, (_, index) => {
    const row = Math.floor(index / 3);
    const column = index % 3;
    return [0, 1, 2].reduce((sum, inner) => (
      sum + a[row * 3 + inner] * b[inner * 3 + column]
    ), 0);
  });
}

describe('GPU reference texture packing', () => {
  it('packs split reference positions and row-major Jacobians', () => {
    const reference = computeReferenceOrbit({
      center: { x: '-0.42', y: '0.31', z: '0.18' },
      precisionDigits: 100,
      iterations: 5,
    });
    const packed = packReferenceOrbit(reference);
    expect(packed.positionWidth).toBe(reference.steps + 1);
    expect(packed.positionsHigh.length).toBe((reference.steps + 1) * 4);
    expect(packed.positionsLow.length).toBe((reference.steps + 1) * 4);
    expect(packed.scaledPositions.length).toBe((reference.steps + 1) * 4);
    expect(packed.orbitMeta.length).toBe((reference.steps + 1) * 4);
    expect(packed.jacobianRows.length).toBe(Math.max(1, reference.steps * 3) * 4);
    expect(packed.jacobianRows[0]).toBeCloseTo(reference.jacobians[0], 5);
    expect(packed.jacobianRows[1]).toBeCloseTo(reference.jacobians[1], 5);
    expect(packed.jacobianRows[2]).toBeCloseTo(reference.jacobians[2], 5);
    expect(packed.scaledJacobianRows[0]).toBeCloseTo(reference.jacobianMantissas[0], 5);
    expect(packed.hessianData.length).toBe(
      packed.hessianWidth * REFERENCE_HESSIAN_ROWS * 4,
    );
    const hessianExponent = packed.hessianData[packed.hessianWidth * 4 + 2];
    expect(packed.hessianData[0] * (2 ** hessianExponent)).toBeCloseTo(reference.hessians[0], 6);
    expect(packed.hessianData[packed.hessianWidth * 4 + 3]).toBe(1);
    expect(packed.positionsHigh[3]).toBeCloseTo(reference.radii[0], 6);
    expect(packed.positionsLow[3]).toBeLessThanOrEqual(packed.positionsHigh[3]);
    expect(packed.blockCount).toBe(hierarchyElementCount(reference.steps));
    expect(packed.blockLevelCount).toBe(Math.ceil(Math.log2(reference.steps)));
    expect(packed.blockWidth).toBe(Math.ceil(reference.steps / 2) * REFERENCE_BLOCK_TEXELS);
    expect(packed.blockData.length).toBe(packed.blockWidth * packed.blockHeight * 4);
  });

  it('packs a power-of-two hierarchy for largest-valid deep-orbit skipping', () => {
    const reference = computeReferenceOrbit({
      center: { x: '-0.18', y: '0.42', z: '0.11' },
      precisionDigits: 100,
      iterations: 17,
      jacobianPrecision: 'float64',
    });
    const packed = packReferenceOrbit(reference);
    expect(packed.blockCount).toBe(hierarchyElementCount(reference.steps));
    expect(packed.blockLevelCount).toBe(5);
    expect(packed.blockData[24]).toBe(2);
    expect(Number.isFinite(packed.blockData[25])).toBe(true);
    expect(Number.isFinite(packed.blockData[26])).toBe(true);
    expect(Number.isFinite(packed.blockData[27])).toBe(true);
    expect(packed.blockData[7]).toBeGreaterThanOrEqual(
      Math.log2(Math.hypot(...reference.hessians.subarray(0, 27))),
    );
    const eightStepMeta = 2 * packed.blockWidth * 4 + 6 * 4;
    expect(packed.blockData[eightStepMeta]).toBe(8);
    let prefixTransform = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    let prefixCenter = Array(9).fill(0);
    let maximumTransform = 1;
    let maximumCenter = 0;
    for (let step = 0; step < 8; step += 1) {
      const jacobian = Array.from(reference.jacobians.subarray(step * 9, step * 9 + 9));
      prefixTransform = multiplyMatrices(jacobian, prefixTransform);
      prefixCenter = multiplyMatrices(jacobian, prefixCenter)
        .map((component, index) => component + (index % 4 === 0 ? 1 : 0));
      maximumTransform = Math.max(maximumTransform, Math.hypot(...prefixTransform));
      maximumCenter = Math.max(maximumCenter, Math.hypot(...prefixCenter));
    }
    expect(packed.blockData[eightStepMeta + 1]).toBeGreaterThanOrEqual(Math.log2(maximumTransform) - 1e-5);
    expect(packed.blockData[eightStepMeta + 2]).toBeGreaterThanOrEqual(Math.log2(maximumCenter) - 1e-5);
    const topMeta = (packed.blockLevelCount - 1) * packed.blockWidth * 4 + 6 * 4;
    expect(packed.blockData[topMeta]).toBe(reference.steps);
  });

  it('matches step-by-step delta and derivative recurrences after a hierarchy skip', () => {
    const reference = computeReferenceOrbit({
      center: { x: '-0.18', y: '0.42', z: '0.11' },
      precisionDigits: 120,
      iterations: 8,
      jacobianPrecision: 'float64',
    });
    const packed = packReferenceOrbit(reference);
    const deltaCenter = [2e-7, -1e-7, 0.5e-7];
    const initialDelta = [...deltaCenter];
    let expectedDelta = [...initialDelta];
    let expectedDerivative = 1;
    for (let step = 0; step < 2; step += 1) {
      const jacobian = Array.from(reference.jacobians.subarray(step * 9, step * 9 + 9));
      expectedDelta = applyMatrix(jacobian, expectedDelta)
        .map((component, axis) => component + deltaCenter[axis]);
      expectedDerivative = 8 * (reference.radii[step] ** 7) * expectedDerivative + 1;
    }

    const transform = packedMatrix(packed, 0, 0, 0);
    const centerTransform = packedMatrix(packed, 0, 0, 3);
    const actualDelta = applyMatrix(transform, initialDelta)
      .map((component, axis) => component + applyMatrix(centerTransform, deltaCenter)[axis]);
    const derivativeBase = 7 * 4;
    const derivativeTransform = packed.blockData[derivativeBase]
      * (2 ** packed.blockData[derivativeBase + 1]);
    const derivativeCenter = packed.blockData[derivativeBase + 2]
      * (2 ** packed.blockData[derivativeBase + 3]);
    const actualDerivative = derivativeTransform + derivativeCenter;

    for (let axis = 0; axis < 3; axis += 1) {
      expect(actualDelta[axis]).toBeCloseTo(expectedDelta[axis], 12);
    }
    expect(actualDerivative).toBeCloseTo(expectedDerivative, 6);
  });

  it('keeps a 512-step hierarchy within the WebGL 2 minimum texture width', () => {
    const reference = computeReferenceOrbit({
      center: { x: '0', y: '0', z: '0' },
      precisionDigits: 100,
      iterations: 512,
      jacobianPrecision: 'float64',
    });
    const packed = packReferenceOrbit(reference);

    expect(reference.steps).toBe(512);
    expect(packed.blockLevelCount).toBe(MAX_BLA_LEVELS);
    expect(packed.blockWidth).toBe(2048);
    expect(packed.blockWidth).toBeLessThanOrEqual(2048);
    expect(packed.blockCount).toBe(hierarchyElementCount(reference.steps));
  });

  it('reconstructs reference components more accurately than one float', () => {
    const reference = computeReferenceOrbit({
      center: { x: '0.12345678901234567', y: '-0.28765432109876543', z: '0.41' },
      precisionDigits: 100,
      iterations: 2,
    });
    const packed = packReferenceOrbit(reference);
    const original = reference.positions[0];
    const oneFloatError = Math.abs(packed.positionsHigh[0] - original);
    const splitError = Math.abs(packed.positionsHigh[0] + packed.positionsLow[0] - original);
    expect(splitError).toBeLessThan(oneFloatError);
  });

  it('packs multiple reference orbits into independent texture rows', () => {
    const first = computeReferenceOrbit({
      center: { x: '-0.18', y: '0.42', z: '0.11' },
      precisionDigits: 100,
      iterations: 9,
      includeExact: true,
    });
    const second = computeReferenceOrbit({
      center: { x: '-0.17', y: '0.41', z: '0.12' },
      precisionDigits: 100,
      iterations: 6,
      includeExact: true,
    });
    const rebaseDelta = encodeReferenceOrbitDelta(second.exactOrbit, first.exactOrbit, 100);
    second.rebaseDeltaMantissas = rebaseDelta.mantissas;
    second.rebaseDeltaExponents = rebaseDelta.exponents;
    second.rebaseDeltaLayout = 'xyz-relative-to-primary-orbit';
    first.localOffset = [0, 0, 0];
    second.localOffset = [1.2, -0.4, 0.25];
    const packed = packReferenceSet([first, second]);

    expect(packed.count).toBe(2);
    expect(packed.positionWidth).toBe(first.steps + 1);
    expect(packed.positionsHigh.length).toBe(packed.positionWidth * packed.count * 4);
    expect(packed.steps[0]).toBe(first.steps);
    expect(packed.steps[1]).toBe(second.steps);
    expect(packed.blockHeight).toBe(packed.count * MAX_BLA_LEVELS);
    expect(packed.hessianHeight).toBe(packed.count * REFERENCE_HESSIAN_ROWS);
    expect(packed.blockLevelCounts[0]).toBe(Math.ceil(Math.log2(first.steps)));
    expect(packed.blockLevelCounts[1]).toBe(Math.ceil(Math.log2(second.steps)));
    expect(packed.localOffsets[3]).toBeCloseTo(1.2, 5);
    expect(packed.localOffsets[4]).toBeCloseTo(-0.4, 5);
    expect(packed.localOffsets[5]).toBeCloseTo(0.25, 5);
    const secondRow = packed.positionWidth * 4;
    expect(packed.positionsHigh[secondRow]).toBeCloseTo(second.positions[0], 5);
    expect(packed.rebaseDeltas[secondRow]).not.toBe(0);
    expect(packed.rebaseDeltas[secondRow + 3]).toBeLessThan(0);
  });

  it('packs underflowed reference values with explicit binary exponents', () => {
    const reference = computeReferenceOrbit({
      center: { x: '1e-500', y: '-2e-500', z: '3e-500' },
      precisionDigits: 620,
      iterations: 2,
      jacobianPrecision: 'adaptive',
    });
    const packed = packReferenceOrbit(reference);

    expect(packed.positionsHigh[0]).toBe(0);
    expect(packed.scaledPositions[0]).not.toBe(0);
    expect(packed.scaledPositions[3]).toBeLessThan(-1600);
    expect(packed.scaledJacobianRows[0]).not.toBe(0);
    expect(packed.scaledJacobianRows[3]).toBeLessThan(-10000);
    expect(packed.orbitMeta[0]).not.toBe(0);
    expect(packed.orbitMeta[1]).toBeLessThan(-1600);
    expect(packed.blockLevelCount).toBe(1);
    expect(packed.blockData[3]).toBeLessThan(-20000);
    expect(packed.blockData[27]).toBeGreaterThan(-1e30);
    expect(packed.blockData[29]).toBeLessThan(-20000);
    expect(packed.hessianData[packed.hessianWidth * 4 + 2]).toBeLessThan(-9000);
    expect(packed.hessianData[packed.hessianWidth * 4 + 3]).toBe(1);
  });

  it('keeps an independently scaled pole chart when transverse components disappear', () => {
    const reference = computeReferenceOrbit({
      center: { x: '1e-400', y: '0.7', z: '-2e-400' },
      precisionDigits: 500,
      iterations: 2,
      jacobianPrecision: 'adaptive',
    });
    const packed = packReferenceOrbit(reference);

    expect(reference.positionMantissas[0]).toBe(0);
    expect(packed.orbitMeta[2]).not.toBe(0);
    expect(packed.orbitMeta[3]).toBeLessThan(-1300);
    expect(packed.blockData[7]).toBeLessThan(1e30);
    expect(packed.blockData[27]).toBeGreaterThan(-1e30);
  });
});
