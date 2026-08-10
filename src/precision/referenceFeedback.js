const DEFAULT_GRID_WIDTH = 9;
const DEFAULT_GRID_HEIGHT = 5;
const DEFAULT_REFERENCE_COUNT = 4;

function squaredDistance(a, b) {
  const x = a[0] - b[0];
  const y = a[1] - b[1];
  return x * x + y * y;
}

function fallbackOffsets(halfWidth, halfHeight) {
  const x = halfWidth * 0.72;
  const y = halfHeight * 0.72;
  return [[-x, -y], [x, -y], [-x, y], [x, y]];
}

export function selectReferenceOffsets(
  pixels,
  {
    width = DEFAULT_GRID_WIDTH,
    height = DEFAULT_GRID_HEIGHT,
    aspect = 1,
    fovTangent,
    renderDistance = 3.2,
    limit = DEFAULT_REFERENCE_COUNT,
  },
) {
  if (!(pixels instanceof Uint8Array) || pixels.length !== width * height * 4) {
    throw new RangeError('Diagnostic pixels must be a complete RGBA8 grid.');
  }
  if (![width, height, aspect, fovTangent, renderDistance, limit].every(Number.isFinite)
    || !Number.isInteger(width) || !Number.isInteger(height) || !Number.isInteger(limit)
    || width < 1 || height < 1 || aspect <= 0 || fovTangent <= 0
    || renderDistance <= 0 || limit < 1) {
    throw new RangeError('Diagnostic grid geometry must be positive and finite.');
  }

  const halfWidth = renderDistance * fovTangent * aspect;
  const halfHeight = renderDistance * fovTangent;
  const candidates = [];
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const pixelOffset = (y * width + x) * 4;
      if (pixels[pixelOffset] < 128) continue;
      const ndcX = ((x + 0.5) / width) * 2 - 1;
      const ndcY = ((y + 0.5) / height) * 2 - 1;
      candidates.push({
        offset: [ndcX * halfWidth, ndcY * halfHeight],
        severity: pixels[pixelOffset + 2] / 255,
      });
    }
  }
  const invalidPixels = candidates.length;

  const selected = [];
  const diagonalSquared = Math.max(halfWidth * halfWidth + halfHeight * halfHeight, 1e-12);
  while (candidates.length && selected.length < limit) {
    let bestIndex = 0;
    let bestScore = -Infinity;
    for (let index = 0; index < candidates.length; index += 1) {
      const candidate = candidates[index];
      const separation = selected.length
        ? Math.min(...selected.map((offset) => squaredDistance(offset, candidate.offset))) / diagonalSquared
        : 1 - squaredDistance(candidate.offset, [0, 0]) / diagonalSquared;
      const score = candidate.severity * 2 + separation;
      if (score > bestScore) {
        bestScore = score;
        bestIndex = index;
      }
    }
    selected.push(candidates.splice(bestIndex, 1)[0].offset);
  }

  const minimumSeparationSquared = diagonalSquared * 0.025;
  for (const fallback of fallbackOffsets(halfWidth, halfHeight)) {
    if (selected.length >= limit) break;
    if (selected.every((offset) => squaredDistance(offset, fallback) > minimumSeparationSquared)) {
      selected.push(fallback);
    }
  }
  for (const fallback of fallbackOffsets(halfWidth, halfHeight)) {
    if (selected.length >= limit) break;
    selected.push(fallback);
  }

  return {
    offsets: selected.slice(0, limit),
    invalidPixels,
    sampleCount: width * height,
  };
}

export const REFERENCE_DIAGNOSTIC_SIZE = Object.freeze([
  DEFAULT_GRID_WIDTH,
  DEFAULT_GRID_HEIGHT,
]);
