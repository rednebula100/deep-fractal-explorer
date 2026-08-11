import { describe, expect, it } from 'vitest';
import { computeReferenceOrbit } from './mandelbulbReference.js';
import { packReferenceOrbit, packReferenceSet } from './referenceTexture.js';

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
    expect(packed.positionsHigh[3]).toBeCloseTo(reference.radii[0], 6);
    expect(packed.positionsLow[3]).toBeLessThanOrEqual(packed.positionsHigh[3]);
    expect(packed.blockCount).toBe(1);
    expect(packed.blockSize).toBe(8);
    expect(packed.blockData.length).toBe(packed.blockWidth * 4);
  });

  it('packs eight-step affine transforms for safe deep-orbit skipping', () => {
    const reference = computeReferenceOrbit({
      center: { x: '-0.18', y: '0.42', z: '0.11' },
      precisionDigits: 100,
      iterations: 17,
      jacobianPrecision: 'float64',
    });
    const packed = packReferenceOrbit(reference);
    expect(packed.blockCount).toBe(Math.ceil(reference.steps / 8));
    expect(packed.blockData[24]).toBe(8);
    expect(Number.isFinite(packed.blockData[25])).toBe(true);
    expect(Number.isFinite(packed.blockData[26])).toBe(true);
    expect(Number.isFinite(packed.blockData[27])).toBe(true);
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
    });
    const second = computeReferenceOrbit({
      center: { x: '-0.17', y: '0.41', z: '0.12' },
      precisionDigits: 100,
      iterations: 6,
    });
    first.localOffset = [0, 0, 0];
    second.localOffset = [1.2, -0.4, 0.25];
    const packed = packReferenceSet([first, second]);

    expect(packed.count).toBe(2);
    expect(packed.positionWidth).toBe(first.steps + 1);
    expect(packed.positionsHigh.length).toBe(packed.positionWidth * packed.count * 4);
    expect(packed.steps[0]).toBe(first.steps);
    expect(packed.steps[1]).toBe(second.steps);
    expect(packed.localOffsets[3]).toBeCloseTo(1.2, 5);
    expect(packed.localOffsets[4]).toBeCloseTo(-0.4, 5);
    expect(packed.localOffsets[5]).toBeCloseTo(0.25, 5);
    const secondRow = packed.positionWidth * 4;
    expect(packed.positionsHigh[secondRow]).toBeCloseTo(second.positions[0], 5);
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
  });
});
