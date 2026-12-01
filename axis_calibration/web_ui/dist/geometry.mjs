// Stored coordinates use integer pixel centers; canvas images start at the corner.
export function imageToScreen(point, viewport) {
  return [(point[0] + 0.5) * viewport.scale + viewport.x,
          (point[1] + 0.5) * viewport.scale + viewport.y];
}

export function screenToImage(point, viewport) {
  return [(point[0] - viewport.x) / viewport.scale - 0.5,
          (point[1] - viewport.y) / viewport.scale - 0.5];
}

export function zoomAt(viewport, anchor, factor, minimum, maximum) {
  const point = screenToImage(anchor, viewport);
  const scale = Math.max(minimum, Math.min(maximum, viewport.scale * factor));
  return {scale, x: anchor[0] - (point[0] + 0.5) * scale,
          y: anchor[1] - (point[1] + 0.5) * scale};
}

export function clampPixel(point, width, height) {
  return [Math.round(Math.max(0, Math.min(width-1, point[0])) * 10) / 10,
          Math.round(Math.max(0, Math.min(height-1, point[1])) * 10) / 10];
}
