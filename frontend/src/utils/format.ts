export function formatSimilarity(value: number): string {
  return value.toFixed(4);
}

export function formatCoordinate(value: number): string {
  return value.toFixed(3);
}

export function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function truncateFilename(name: string, max = 22): string {
  if (name.length <= max) return name;
  const half = Math.floor((max - 1) / 2);
  return `${name.slice(0, half)}…${name.slice(name.length - half)}`;
}

const CATEGORY_HUES: Record<string, number> = {};
let hueCursor = 0;

/** Deterministically assigns a hue per category so plot colors stay stable
 * across re-renders and datasets without needing a fixed palette table. */
export function categoryColor(category: string): string {
  if (!(category in CATEGORY_HUES)) {
    CATEGORY_HUES[category] = (hueCursor * 47) % 360;
    hueCursor += 1;
  }
  return `hsl(${CATEGORY_HUES[category]}, 70%, 60%)`;
}
