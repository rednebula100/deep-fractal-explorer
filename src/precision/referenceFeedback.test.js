import { describe, expect, it } from 'vitest';
import { selectReferenceOffsets } from './referenceFeedback.js';

function diagnosticGrid(width = 13, height = 7) {
  return new Uint8Array(width * height * 4);
}

function markInvalid(pixels, x, y, severity, width = 13) {
  const offset = (y * width + x) * 4;
  pixels[offset] = 255;
  pixels[offset + 2] = severity;
  pixels[offset + 3] = 255;
}

describe('GPU reference feedback selection', () => {
  it('prioritizes the strongest invalid sample and spreads remaining references', () => {
    const pixels = diagnosticGrid();
    markInvalid(pixels, 6, 3, 255);
    markInvalid(pixels, 0, 0, 128);
    markInvalid(pixels, 12, 6, 128);
    const result = selectReferenceOffsets(pixels, {
      width: 13,
      height: 7,
      aspect: 16 / 9,
      fovTangent: 0.4,
    });

    expect(result.invalidPixels).toBe(3);
    expect(result.sampleCount).toBe(91);
    expect(result.offsets).toHaveLength(3);
    expect(result.offsets[0][0]).toBeCloseTo(0, 12);
    expect(result.offsets[0][1]).toBeCloseTo(0, 12);
    expect(Math.sign(result.offsets[1][0])).not.toBe(Math.sign(result.offsets[2][0]));
  });

  it('does not build speculative references when no glitch is reported', () => {
    const result = selectReferenceOffsets(diagnosticGrid(), {
      width: 13,
      height: 7,
      aspect: 1.5,
      fovTangent: 0.5,
    });
    expect(result.invalidPixels).toBe(0);
    expect(result.offsets).toEqual([]);
  });
});
