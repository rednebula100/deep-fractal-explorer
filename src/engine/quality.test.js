import { describe, expect, it } from 'vitest';
import { calculateExportSize, exportSampleCount } from './quality.js';

describe('high-resolution export helpers', () => {
  it('scales the viewport while preserving its aspect ratio', () => {
    const [width, height] = calculateExportSize(1600, 900, 2, 8192);
    expect([width, height]).toEqual([3200, 1800]);
  });

  it('respects GPU texture and memory-oriented pixel limits', () => {
    const [width, height] = calculateExportSize(3840, 2160, 3, 4096, 8_000_000);
    expect(width).toBeLessThanOrEqual(4096);
    expect(height).toBeLessThanOrEqual(4096);
    expect(width * height).toBeLessThanOrEqual(8_000_000);
    expect(width / height).toBeCloseTo(16 / 9, 2);
  });

  it('maps the legacy AA control to a deterministic sample grid count', () => {
    expect(exportSampleCount(1)).toBe(1);
    expect(exportSampleCount(4)).toBe(16);
  });
});
