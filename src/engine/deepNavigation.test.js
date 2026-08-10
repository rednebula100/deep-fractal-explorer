import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { DEEP_RENDER_DISTANCE, deepPanDelta, rescaleDeepViewOffset } from './deepNavigation.js';

describe('deep navigation helpers', () => {
  it('maps drag pixels into the fixed arbitrary-depth camera plane', () => {
    const delta = deepPanDelta(100, -50, 60, 1000);
    const localPerPixel = (2 * DEEP_RENDER_DISTANCE * Math.tan(Math.PI / 6)) / 1000;
    expect(delta.x).toBeCloseTo(-100 * localPerPixel, 14);
    expect(delta.y).toBeCloseTo(-50 * localPerPixel, 14);
  });

  it('keeps the absolute panned center fixed when the view scale changes', () => {
    const offset = new THREE.Vector3(1.25, -0.5, 0.2);
    const oldScale = 1e-120;
    const factor = 0.1;
    const before = offset.clone().multiplyScalar(oldScale);
    rescaleDeepViewOffset(offset, factor);
    const after = offset.clone().multiplyScalar(oldScale * factor);
    expect(after.distanceTo(before)).toBeLessThan(1e-135);
  });
});
