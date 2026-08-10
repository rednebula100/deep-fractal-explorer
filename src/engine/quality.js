const DEFAULT_EXPORT_PIXEL_LIMIT = 16_000_000;

export function calculateExportSize(
  viewportWidth,
  viewportHeight,
  requestedScale,
  maxTextureSize,
  maxPixels = DEFAULT_EXPORT_PIXEL_LIMIT,
) {
  if (![viewportWidth, viewportHeight, requestedScale, maxTextureSize, maxPixels].every(Number.isFinite)) {
    throw new TypeError('Export dimensions must be finite numbers.');
  }
  if (viewportWidth <= 0 || viewportHeight <= 0 || requestedScale <= 0 || maxTextureSize < 1 || maxPixels < 1) {
    throw new RangeError('Export dimensions and limits must be positive.');
  }

  let width = Math.max(1, Math.round(viewportWidth * requestedScale));
  let height = Math.max(1, Math.round(viewportHeight * requestedScale));
  const textureScale = Math.min(1, maxTextureSize / width, maxTextureSize / height);
  width = Math.max(1, Math.floor(width * textureScale));
  height = Math.max(1, Math.floor(height * textureScale));

  const pixelScale = Math.min(1, Math.sqrt(maxPixels / (width * height)));
  width = Math.max(1, Math.floor(width * pixelScale));
  height = Math.max(1, Math.floor(height * pixelScale));
  return [width, height];
}

export function exportSampleCount(aaQuality) {
  if (!Number.isInteger(aaQuality) || aaQuality < 1 || aaQuality > 4) {
    throw new RangeError('AA quality must be an integer between 1 and 4.');
  }
  return aaQuality * aaQuality;
}
