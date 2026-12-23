// Recognition loop: camera frame -> MediaPipe (main thread) -> worker (features,
// window, ONNX). Sampling rate adapts to how fast this machine actually is.
import type { WorkerIn, WorkerOut } from '../workers/inference.worker';
import { Landmarker, type LandmarkResult } from './landmarker';
import type { ModelMetadata, Prediction } from './types';

export interface RecognizerOptions {
  targetFps: number;
  adaptive: boolean;
  delegate: 'GPU' | 'CPU';
  usePose: boolean;
  /** ms between model runs (the window slides continuously; inference need not run every frame) */
  inferEveryMs: number;
  minHandRatio: number;
}

export interface RecognizerStats {
  running: boolean;
  delegate: 'GPU' | 'CPU' | null;
  targetFps: number;
  currentFps: number;
  achievedFps: number;
  landmarkMs: number;
  inferMs: number;
  mediapipeLoadMs: number;
  modelLoadMs: number;
  hasModel: boolean;
  cpuPressure: string | null;
  jsHeapMb: number | null;
}

export interface RecognizerCallbacks {
  onLandmarks?(r: LandmarkResult): void;
  onPrediction?(p: Prediction | { t: number; probs: null; inferMs: number; handRatio: number }): void;
  onStats?(s: RecognizerStats): void;
  onError?(message: string): void;
}

const MIN_FPS = 3;

export class Recognizer {
  private landmarker: Landmarker | null = null;
  private worker: Worker | null = null;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private statsTimer: ReturnType<typeof setInterval> | undefined;
  private running = false;
  private currentFps: number;
  private emaLandmark = 0;
  private emaInfer = 0;
  private framesThisSecond = 0;
  private achievedFps = 0;
  private lastAdapt = 0;
  private modelLoadMs = 0;
  private hasModel = false;
  private pressure: string | null = null;
  private pressureObserver: { disconnect(): void } | null = null;
  private benchmarkResolve: ((v: Extract<WorkerOut, { type: 'benchmark' }>) => void) | null = null;

  constructor(
    private video: HTMLVideoElement,
    public opts: RecognizerOptions,
    private cb: RecognizerCallbacks = {},
  ) {
    this.currentFps = opts.targetFps;
  }

  /** Load MediaPipe and (optionally) the sign model. Resolves when ready. */
  async init(model: { bytes: ArrayBuffer; meta: ModelMetadata } | null): Promise<void> {
    const worker = new Worker(new URL('../workers/inference.worker.ts', import.meta.url), { type: 'module' });
    this.worker = worker;
    const ready = new Promise<void>((resolve, reject) => {
      worker.onmessage = (e: MessageEvent<WorkerOut>) => {
        const m = e.data;
        if (m.type === 'ready') {
          this.hasModel = m.hasModel;
          this.modelLoadMs = m.loadMs;
          resolve();
        } else if (m.type === 'prediction') {
          if (m.probs) this.emaInfer = this.emaInfer ? this.emaInfer * 0.8 + m.inferMs * 0.2 : m.inferMs;
          this.cb.onPrediction?.(m as Prediction);
        } else if (m.type === 'benchmark') {
          this.benchmarkResolve?.(m);
          this.benchmarkResolve = null;
        } else if (m.type === 'error') {
          this.cb.onError?.(m.message);
          reject(new Error(m.message));
        }
      };
      worker.onerror = (e) => reject(new Error(e.message || 'inference worker failed'));
    });
    const bytes = model ? model.bytes.slice(0) : null; // keep the caller's copy; transfer ours
    this.post(
      {
        type: 'init',
        model: bytes,
        inputName: model?.meta.input_name,
        outputName: model?.meta.output_name,
        seqLen: model?.meta.sequence_length,
        featureDim: model?.meta.feature_dim,
        windowMs: model ? model.meta.window_seconds * 1000 : undefined,
      },
      bytes ? [bytes] : [],
    );
    this.post({ type: 'config', inferEveryMs: this.opts.inferEveryMs, minHandRatio: this.opts.minHandRatio });
    const [landmarker] = await Promise.all([Landmarker.create({ delegate: this.opts.delegate, usePose: this.opts.usePose, poseEvery: 3 }), ready]);
    this.landmarker = landmarker;
    this.observePressure();
  }

  private post(msg: WorkerIn, transfer: Transferable[] = []): void {
    this.worker?.postMessage(msg, transfer);
  }

  private observePressure(): void {
    const PO = (globalThis as unknown as { PressureObserver?: new (cb: (records: { state: string }[]) => void) => { observe(src: string): Promise<void>; disconnect(): void } }).PressureObserver;
    if (!PO) return;
    try {
      const obs = new PO((records) => {
        this.pressure = records[records.length - 1]?.state ?? null;
      });
      obs.observe('cpu').catch(() => undefined);
      this.pressureObserver = obs;
    } catch {
      /* not supported */
    }
  }

  start(): void {
    if (this.running || !this.landmarker) return;
    this.running = true;
    this.post({ type: 'reset' });
    this.statsTimer = setInterval(() => {
      this.achievedFps = this.framesThisSecond;
      this.framesThisSecond = 0;
      this.cb.onStats?.(this.stats());
    }, 1000);
    this.loop();
  }

  stop(): void {
    this.running = false;
    clearTimeout(this.timer);
    clearInterval(this.statsTimer);
    this.cb.onStats?.(this.stats());
  }

  setOptions(partial: Partial<RecognizerOptions>): void {
    this.opts = { ...this.opts, ...partial };
    if (!this.opts.adaptive) this.currentFps = this.opts.targetFps;
    else this.currentFps = Math.min(this.currentFps, this.opts.targetFps);
    this.post({ type: 'config', inferEveryMs: this.opts.inferEveryMs, minHandRatio: this.opts.minHandRatio });
  }

  stats(): RecognizerStats {
    const mem = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
    return {
      running: this.running,
      delegate: this.landmarker?.delegate ?? null,
      targetFps: this.opts.targetFps,
      currentFps: this.currentFps,
      achievedFps: this.achievedFps,
      landmarkMs: this.emaLandmark,
      inferMs: this.emaInfer,
      mediapipeLoadMs: this.landmarker?.loadMs ?? 0,
      modelLoadMs: this.modelLoadMs,
      hasModel: this.hasModel,
      cpuPressure: this.pressure,
      jsHeapMb: mem ? mem.usedJSHeapSize / 1e6 : null,
    };
  }

  benchmark(runs = 100): Promise<Extract<WorkerOut, { type: 'benchmark' }>> {
    return new Promise((resolve) => {
      this.benchmarkResolve = resolve;
      this.post({ type: 'benchmark', runs });
    });
  }

  private loop = (): void => {
    if (!this.running || !this.landmarker) return;
    const start = performance.now();
    const v = this.video;
    if (!document.hidden && v.readyState >= 2 && v.videoWidth > 0) {
      try {
        const r = this.landmarker.detect(v, start);
        this.emaLandmark = this.emaLandmark ? this.emaLandmark * 0.85 + r.landmarkMs * 0.15 : r.landmarkMs;
        this.framesThisSecond++;
        this.post({ type: 'frame', frame: r.frame, aspect: v.videoWidth / v.videoHeight });
        this.cb.onLandmarks?.(r);
      } catch (err) {
        this.cb.onError?.(err instanceof Error ? err.message : String(err));
      }
    }
    this.adapt(start);
    const elapsed = performance.now() - start;
    this.timer = setTimeout(this.loop, Math.max(0, 1000 / this.currentFps - elapsed));
  };

  /** Lower the sampling rate when landmark detection eats too much of the frame budget. */
  private adapt(now: number): void {
    if (!this.opts.adaptive || now - this.lastAdapt < 2000) return;
    this.lastAdapt = now;
    const budget = 1000 / this.currentFps;
    const stressed = this.pressure === 'serious' || this.pressure === 'critical';
    if ((this.emaLandmark > 0.5 * budget || stressed) && this.currentFps > MIN_FPS) this.currentFps -= 1;
    else if (this.emaLandmark < 0.25 * budget && !stressed && this.currentFps < this.opts.targetFps) this.currentFps += 1;
  }

  dispose(): void {
    this.stop();
    this.pressureObserver?.disconnect();
    this.worker?.terminate();
    this.worker = null;
    this.landmarker?.close();
    this.landmarker = null;
  }
}
