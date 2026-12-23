// MediaPipe Tasks Vision wrapper: hands (+ optional upper-body pose) -> RawFrame.
// Loaded lazily (dynamic import) so pages without AI never download it.
import type { HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
import spec from '../../../shared/feature_spec.json';
import type { RawFrame } from './types';

const WASM_PATH = '/vendor/mediapipe/wasm';
const MODELS = {
  hand: ['/models/mediapipe/hand_landmarker.task', 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'],
  pose: ['/models/mediapipe/pose_landmarker_lite.task', 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'],
} as const;
const POSE_INDICES: number[] = spec.pose_indices;
const r5 = (v: number) => Math.round(v * 1e5) / 1e5;

export interface LandmarkerOptions {
  delegate: 'GPU' | 'CPU';
  usePose: boolean;
  /** run the pose model every N frames and reuse the result in between (shoulders move slowly) */
  poseEvery: number;
}

export interface LandmarkResult {
  frame: RawFrame;
  landmarkMs: number;
}

async function firstAvailable(paths: readonly string[]): Promise<string> {
  for (const p of paths.slice(0, -1)) {
    try {
      const res = await fetch(p, { method: 'HEAD' });
      if (res.ok && Number(res.headers.get('content-length') ?? 1) > 1000) return p;
    } catch {
      /* try the next one */
    }
  }
  return paths[paths.length - 1];
}

export class Landmarker {
  private frameNo = 0;
  private lastPose: { pose: number[][] | null; t: number } = { pose: null, t: -Infinity };

  private constructor(
    private hand: HandLandmarker,
    private pose: PoseLandmarker | null,
    readonly delegate: 'GPU' | 'CPU',
    readonly loadMs: number,
    private opts: LandmarkerOptions,
  ) {}

  static async create(opts: LandmarkerOptions): Promise<Landmarker> {
    const t0 = performance.now();
    const vision = await import('@mediapipe/tasks-vision');
    const fileset = await vision.FilesetResolver.forVisionTasks(WASM_PATH);
    const [handPath, posePath] = await Promise.all([firstAvailable(MODELS.hand), opts.usePose ? firstAvailable(MODELS.pose) : Promise.resolve('')]);

    const build = async (delegate: 'GPU' | 'CPU') => {
      const hand = await vision.HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: handPath, delegate },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      const pose = opts.usePose
        ? await vision.PoseLandmarker.createFromOptions(fileset, {
            baseOptions: { modelAssetPath: posePath, delegate },
            runningMode: 'VIDEO',
            numPoses: 1,
          })
        : null;
      return { hand, pose };
    };

    let delegate = opts.delegate;
    let models;
    try {
      models = await build(delegate);
    } catch (err) {
      if (delegate === 'CPU') throw err;
      console.warn('[landmarker] GPU delegate unavailable, falling back to CPU', err);
      delegate = 'CPU';
      models = await build('CPU');
    }
    return new Landmarker(models.hand, models.pose, delegate, performance.now() - t0, opts);
  }

  /** Detect landmarks on the current video frame. `t` must increase monotonically. */
  detect(video: HTMLVideoElement, t: number): LandmarkResult {
    const t0 = performance.now();
    const res = this.hand.detectForVideo(video, t);
    let lh: number[][] | null = null;
    let rh: number[][] | null = null;
    const hands = res.landmarks.map((lm, i) => ({
      pts: lm.map((p) => [r5(p.x), r5(p.y), r5(p.z)]),
      label: res.handedness[i]?.[0]?.categoryName,
      score: res.handedness[i]?.[0]?.score ?? 0,
    }));
    if (hands.length === 2 && hands[0].label === hands[1].label) {
      // Both labelled the same (happens when hands overlap): the subject's right
      // hand appears on the image's left in an unmirrored frame.
      const [a, b] = hands[0].pts[0][0] < hands[1].pts[0][0] ? [hands[0], hands[1]] : [hands[1], hands[0]];
      rh = a.pts;
      lh = b.pts;
    } else {
      for (const h of hands) {
        if (h.label === 'Left') lh = h.pts;
        else if (h.label === 'Right') rh = h.pts;
      }
    }

    let pose: number[][] | null = null;
    if (this.pose) {
      if (this.frameNo % Math.max(1, this.opts.poseEvery) === 0 || t - this.lastPose.t > 1000) {
        const pr = this.pose.detectForVideo(video, t);
        const lm = pr.landmarks[0];
        this.lastPose = {
          pose: lm ? POSE_INDICES.map((k) => [r5(lm[k].x), r5(lm[k].y), r5(lm[k].z), r5(lm[k].visibility ?? 1)]) : null,
          t,
        };
      }
      pose = t - this.lastPose.t <= 1000 ? this.lastPose.pose : null;
    }
    this.frameNo++;
    return { frame: { t, lh, rh, pose }, landmarkMs: performance.now() - t0 };
  }

  close(): void {
    this.hand.close();
    this.pose?.close();
  }
}
