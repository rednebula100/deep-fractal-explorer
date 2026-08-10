export function splitFloat64(value) {
  const high = Math.fround(value);
  return [high, Math.fround(value - high)];
}

export function splitVector3(vector, high, low) {
  const x = splitFloat64(vector.x);
  const y = splitFloat64(vector.y);
  const z = splitFloat64(vector.z);
  high.set(x[0], y[0], z[0]);
  low.set(x[1], y[1], z[1]);
}

export function halton(index, base) {
  let result = 0;
  let fraction = 1 / base;
  let value = index;
  while (value > 0) {
    result += fraction * (value % base);
    value = Math.floor(value / base);
    fraction /= base;
  }
  return result;
}

export function sampleJitter(sampleIndex) {
  if (sampleIndex === 0) return [0, 0];
  return [halton(sampleIndex, 2) - 0.5, halton(sampleIndex, 3) - 0.5];
}

export function calculateInternalSize(width, height, pixelRatio, renderScale, maxPixels = 3_600_000) {
  let targetWidth = Math.max(1, Math.round(width * pixelRatio * renderScale));
  let targetHeight = Math.max(1, Math.round(height * pixelRatio * renderScale));
  const area = targetWidth * targetHeight;
  if (area > maxPixels) {
    const reduction = Math.sqrt(maxPixels / area);
    targetWidth = Math.max(1, Math.floor(targetWidth * reduction));
    targetHeight = Math.max(1, Math.floor(targetHeight * reduction));
  }
  return [targetWidth, targetHeight];
}
