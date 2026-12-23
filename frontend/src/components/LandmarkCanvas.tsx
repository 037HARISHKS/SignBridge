// Draws MediaPipe landmarks on a canvas laid over a <video>. Drawing is done
// imperatively (no React re-render per frame) via the returned draw function.
import type { RawFrame } from '../ai/types';

export const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
// indices into the 7-point pose subset: nose, l/r shoulder, l/r elbow, l/r wrist
const POSE_CONNECTIONS: [number, number][] = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6]];

export function drawLandmarks(canvas: HTMLCanvasElement | null, frame: RawFrame | null, width: number, height: number): void {
  if (!canvas) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, width, height);
  if (!frame) return;
  const lw = Math.max(2, width / 240);

  if (frame.pose) {
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.9)';
    ctx.lineWidth = lw;
    for (const [a, b] of POSE_CONNECTIONS) {
      const pa = frame.pose[a];
      const pb = frame.pose[b];
      if ((pa[3] ?? 1) < 0.5 || (pb[3] ?? 1) < 0.5) continue;
      ctx.beginPath();
      ctx.moveTo(pa[0] * width, pa[1] * height);
      ctx.lineTo(pb[0] * width, pb[1] * height);
      ctx.stroke();
    }
  }
  const hands: [number[][] | null, string][] = [
    [frame.lh, '#a78bfa'], // subject's left: violet
    [frame.rh, '#60a5fa'], // subject's right: blue
  ];
  for (const [pts, color] of hands) {
    if (!pts) continue;
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(pts[a][0] * width, pts[a][1] * height);
      ctx.lineTo(pts[b][0] * width, pts[b][1] * height);
      ctx.stroke();
    }
    ctx.fillStyle = '#ffffff';
    for (const p of pts) {
      ctx.beginPath();
      ctx.arc(p[0] * width, p[1] * height, lw * 1.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
