export const DEEP_RENDER_DISTANCE = 3.2;

export function deepPanDelta(deltaX, deltaY, fovDegrees, viewportHeight) {
  if (![deltaX, deltaY, fovDegrees, viewportHeight].every(Number.isFinite)) {
    throw new TypeError('Deep pan inputs must be finite.');
  }
  const height = Math.max(1, viewportHeight);
  const tangent = Math.tan((fovDegrees * Math.PI) / 360);
  const localPerPixel = (2 * DEEP_RENDER_DISTANCE * tangent) / height;
  return {
    x: -deltaX * localPerPixel,
    y: deltaY * localPerPixel,
  };
}

export function rescaleDeepViewOffset(offset, zoomFactor) {
  if (!Number.isFinite(zoomFactor) || zoomFactor <= 0) {
    throw new RangeError('Deep zoom factor must be positive and finite.');
  }
  return offset.multiplyScalar(1 / zoomFactor);
}
