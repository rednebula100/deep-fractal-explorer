import { describe, expect, it } from 'vitest';
import { computeReferenceOrbit } from './mandelbulbReference.js';
import { packReferenceOrbit } from './referenceTexture.js';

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
    expect(packed.jacobianRows.length).toBe(Math.max(1, reference.steps * 3) * 4);
    expect(packed.jacobianRows[0]).toBeCloseTo(reference.jacobians[0], 5);
    expect(packed.jacobianRows[1]).toBeCloseTo(reference.jacobians[1], 5);
    expect(packed.jacobianRows[2]).toBeCloseTo(reference.jacobians[2], 5);
    expect(packed.positionsHigh[3]).toBeCloseTo(reference.radii[0], 6);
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
});
