import { describe, expect, it } from 'vitest';
import { calculateInternalSize, halton, sampleJitter, splitFloat64 } from './precision.js';

describe('precision helpers', () => {
  it('preserves more coordinate information than one float', () => {
    const value = 1.23456789012345;
    const [high, low] = splitFloat64(value);
    expect(Math.abs((high + low) - value)).toBeLessThan(Math.abs(high - value));
    expect(Math.abs((high + low) - value)).toBeLessThan(1e-13);
  });

  it('builds deterministic centered Halton jitter', () => {
    expect(halton(1, 2)).toBe(0.5);
    expect(sampleJitter(0)).toEqual([0, 0]);
    expect(sampleJitter(2)).toEqual([-0.25, expect.closeTo(1 / 6)]);
  });

  it('caps render targets without changing their aspect ratio materially', () => {
    const [width, height] = calculateInternalSize(3840, 2160, 2, 1, 3_600_000);
    expect(width * height).toBeLessThanOrEqual(3_600_000);
    expect(width / height).toBeCloseTo(16 / 9, 2);
  });
});
