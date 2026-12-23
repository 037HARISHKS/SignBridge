// Landmark -> feature conversion. A line-by-line port of ai/training/features.py.
// The browser and the training pipeline MUST produce identical numbers; this is
// enforced by features.test.ts against shared/fixtures/feature_fixture.json.
import spec from '../../../shared/feature_spec.json';
import type { RawFrame } from './types';

export const FEATURE_SPEC_VERSION: string = spec.version;
export const SEQ_LEN: number = spec.sequence_length;
export const WINDOW_MS: number = spec.window_seconds * 1000;
export const FEATURE_DIM: number = spec.feature_dim;
const N_HAND = spec.hand_landmarks;
const N_POSE = spec.pose_indices.length;
export const HAND_BLOCK = 1 + N_HAND * 3 + 2;
export const POSE_BLOCK = 1 + N_POSE * 2;
export const BLOCKS: ReadonlyArray<readonly [number, number]> = [
  [0, HAND_BLOCK],
  [HAND_BLOCK, HAND_BLOCK],
  [2 * HAND_BLOCK, POSE_BLOCK],
];
if (2 * HAND_BLOCK + POSE_BLOCK !== FEATURE_DIM) throw new Error('feature_spec.json feature_dim mismatch');

function bodyFrame(pose: number[][] | null, aspect: number): [number, number, number, boolean] {
  if (pose && pose.length === N_POSE) {
    const [li, ri] = spec.shoulder_positions;
    const ls = pose[li];
    const rs = pose[ri];
    const vis = Math.min(ls.length > 3 ? ls[3] : 1, rs.length > 3 ? rs[3] : 1);
    if (vis >= spec.min_shoulder_visibility) {
      const lx = ls[0] * aspect;
      const ly = ls[1];
      const rx = rs[0] * aspect;
      const ry = rs[1];
      const scale = Math.hypot(lx - rx, ly - ry);
      if (scale >= spec.min_scale) return [(lx + rx) / 2, (ly + ry) / 2, scale, true];
    }
  }
  return [spec.fallback_center[0] * aspect, spec.fallback_center[1], spec.fallback_scale, false];
}

function handBlock(hand: number[][] | null, aspect: number, cx: number, cy: number, scale: number, out: Float64Array, off: number) {
  if (!hand || hand.length !== N_HAND) return;
  const [a, b] = spec.hand_scale_landmarks;
  const ax = hand[a][0] * aspect;
  const ay = hand[a][1];
  const hs = Math.hypot(hand[b][0] * aspect - ax, hand[b][1] - ay);
  if (hs < spec.min_hand_scale) return;
  const wx = hand[0][0] * aspect;
  const wy = hand[0][1];
  const wz = (hand[0].length > 2 ? hand[0][2] : 0) * aspect;
  out[off] = 1;
  let k = off + 1;
  for (const p of hand) {
    out[k] = (p[0] * aspect - wx) / hs;
    out[k + 1] = (p[1] - wy) / hs;
    out[k + 2] = ((p.length > 2 ? p[2] : 0) * aspect - wz) / hs;
    k += 3;
  }
  out[k] = (wx - cx) / scale;
  out[k + 1] = (wy - cy) / scale;
}

/** One raw frame -> FEATURE_DIM vector (float64, like NumPy). */
export function frameFeatures(frame: RawFrame, aspect: number): Float64Array {
  const out = new Float64Array(FEATURE_DIM);
  const [cx, cy, scale, poseOk] = bodyFrame(frame.pose, aspect);
  handBlock(frame.lh, aspect, cx, cy, scale, out, 0);
  handBlock(frame.rh, aspect, cx, cy, scale, out, HAND_BLOCK);
  if (poseOk && frame.pose) {
    const off = 2 * HAND_BLOCK;
    out[off] = 1;
    frame.pose.forEach((p, i) => {
      out[off + 1 + 2 * i] = (p[0] * aspect - cx) / scale;
      out[off + 2 + 2 * i] = (p[1] - cy) / scale;
    });
  }
  return out;
}

export function targetTimes(tStart: number, tEnd: number, n = SEQ_LEN): number[] {
  if (n === 1) return [tEnd];
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(tStart + ((tEnd - tStart) * i) / (n - 1));
  return out;
}

/**
 * Resample per-frame features to n evenly spaced times (same rules as Python):
 * per block, interpolate between the nearest detected frames if they are at most
 * max_interp_gap_ms apart, else copy the nearer one within half that gap, else absent.
 * Returns a row-major Float32Array of n * FEATURE_DIM (model input layout).
 */
export function resample(times: number[], feats: Float64Array[], tStart: number, tEnd: number, n = SEQ_LEN): Float32Array {
  const out = new Float32Array(n * FEATURE_DIM);
  if (times.length === 0) return out;
  const maxGap: number = spec.max_interp_gap_ms;
  const targets = targetTimes(tStart, tEnd, n);
  for (const [start, size] of BLOCKS) {
    const idx: number[] = [];
    for (let k = 0; k < times.length; k++) if (feats[k][start] > 0.5) idx.push(k);
    const m = idx.length;
    if (m === 0) continue;
    const pt = idx.map((k) => times[k]);
    for (let i = 0; i < n; i++) {
      const t = targets[i];
      let lo = 0;
      let hi = m;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (pt[mid] <= t) lo = mid + 1;
        else hi = mid;
      }
      const a = lo - 1;
      const b = lo;
      const row = i * FEATURE_DIM;
      if (a >= 0 && b < m && pt[b] - pt[a] <= maxGap) {
        const span = pt[b] - pt[a];
        const w = span <= 0 ? 0 : (t - pt[a]) / span;
        const fa = feats[idx[a]];
        const fb = feats[idx[b]];
        for (let j = start; j < start + size; j++) out[row + j] = fa[j] * (1 - w) + fb[j] * w;
        continue;
      }
      let best = -1;
      let bestD = Infinity;
      if (a >= 0) {
        best = idx[a];
        bestD = t - pt[a];
      }
      if (b < m && pt[b] - t < bestD) {
        best = idx[b];
        bestD = pt[b] - t;
      }
      if (best >= 0 && bestD <= maxGap / 2) {
        const fb = feats[best];
        for (let j = start; j < start + size; j++) out[row + j] = fb[j];
      }
    }
  }
  return out;
}

export function sequenceFeatures(frames: RawFrame[], aspect: number, tStart?: number, tEnd?: number, n = SEQ_LEN): Float32Array {
  if (frames.length === 0) return new Float32Array(n * FEATURE_DIM);
  const times = frames.map((f) => f.t);
  const feats = frames.map((f) => frameFeatures(f, aspect));
  return resample(times, feats, tStart ?? times[0], tEnd ?? times[times.length - 1], n);
}

export function handPresenceRatio(frames: RawFrame[]): number {
  if (!frames.length) return 0;
  return frames.filter((f) => f.lh || f.rh).length / frames.length;
}
