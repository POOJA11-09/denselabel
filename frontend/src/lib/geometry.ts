export type Pt = { x: number; y: number };

export function flatToPoints(flat: number[]): Pt[] {
  const out: Pt[] = [];
  for (let i = 0; i + 1 < flat.length; i += 2) out.push({ x: flat[i], y: flat[i + 1] });
  return out;
}

export function pointsToFlat(pts: Pt[]): number[] {
  return pts.flatMap((p) => [round2(p.x), round2(p.y)]);
}

export const round2 = (v: number) => Math.round(v * 100) / 100;

export function dist(a: Pt, b: Pt) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Distance from p to segment ab, and the projection parameter t. */
export function segmentDistance(p: Pt, a: Pt, b: Pt): { d: number; t: number } {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  const t = len2 === 0 ? 0 : Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2));
  return { d: Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy)), t };
}

/** Index after which a new vertex should be inserted when the user double-clicks near an edge. */
export function nearestEdge(flat: number[], p: Pt): { index: number; d: number } {
  const pts = flatToPoints(flat);
  let best = { index: 0, d: Infinity };
  for (let i = 0; i < pts.length; i++) {
    const { d } = segmentDistance(p, pts[i], pts[(i + 1) % pts.length]);
    if (d < best.d) best = { index: i, d };
  }
  return best;
}

export function pointInPolygon(p: Pt, flat: number[]): boolean {
  const pts = flatToPoints(flat);
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const xi = pts[i].x, yi = pts[i].y, xj = pts[j].x, yj = pts[j].y;
    if (yi > p.y !== yj > p.y && p.x < ((xj - xi) * (p.y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

export function clampToImage(p: Pt, w: number, h: number): Pt {
  return { x: Math.max(0, Math.min(w, p.x)), y: Math.max(0, Math.min(h, p.y)) };
}

export function hexToRgba(hex: string, alpha: number) {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
}
