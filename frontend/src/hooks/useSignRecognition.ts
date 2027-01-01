// React wiring for the recognition pipeline:
// camera -> Recognizer (MediaPipe + worker) -> SignDecoder -> SentenceBuilder -> /api/translate.
import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import { WINDOW_MS } from '../ai/features';
import { DEFAULT_SENTENCE, SentenceBuilder, fallbackSentence, type GlossItem } from '../ai/glossBuffer';
import { topK } from '../ai/inference';
import { loadActiveModel } from '../ai/modelLoader';
import { DEFAULT_DECODER, SignDecoder, type DecoderEvent } from '../ai/postprocess';
import { Recognizer, type RecognizerStats } from '../ai/recognizer';
import type { ModelMetadata, RankedLabel, RawFrame } from '../ai/types';
import { drawLandmarks } from '../components/LandmarkCanvas';
import { usePreferences } from '../contexts/PreferencesContext';
import { ApiError, api, type TranslateResult } from '../services/api';
import { newCaptionId } from '../webrtc/captionProtocol';

export interface SentenceResult {
  id: string;
  text: string;
  glosses: string[];
  confidence: number;
  source: 'rules' | 'llm' | 'offline';
  rule?: string;
  llmRejected?: string | null;
  /** ms from the end of signing (sentence close) to translated text */
  translateMs: number;
}

export interface RecognitionAverages {
  fps: number | null;
  landmarkMs: number | null;
  inferMs: number | null;
  signs: number;
}

interface Options {
  videoRef: RefObject<HTMLVideoElement | null>;
  canvasRef?: RefObject<HTMLCanvasElement | null>;
  enabled: boolean;
  onGloss?(g: GlossItem): void;
  onGlossesChange?(glosses: GlossItem[]): void;
  onSentence?(s: SentenceResult): void;
  onFrame?(frame: RawFrame): void;
  /** sample faster/slower than the user's setting (e.g. 15 FPS while collecting data) */
  fpsOverride?: number;
}

/** How often a running recogniser checks whether a newer model is active. */
export const MODEL_POLL_MS = 10_000;

export type RecognitionStatus = 'off' | 'loading' | 'running' | 'error';

export function useSignRecognition(opts: Options) {
  const { prefs } = usePreferences();
  const [status, setStatus] = useState<RecognitionStatus>('off');
  const [error, setError] = useState<string | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);
  const [model, setModel] = useState<ModelMetadata | null>(null);
  const [stats, setStats] = useState<RecognizerStats | null>(null);
  const [top, setTop] = useState<RankedLabel[]>([]);
  const [lastEvent, setLastEvent] = useState<DecoderEvent | null>(null);
  const [glosses, setGlosses] = useState<GlossItem[]>([]);
  const [handsVisible, setHandsVisible] = useState(false);
  // Bumped when the server's active model changes, to restart the pipeline with it.
  const [modelEpoch, setModelEpoch] = useState(0);

  const optsRef = useRef(opts);
  optsRef.current = opts;
  const prefsRef = useRef(prefs);
  prefsRef.current = prefs;
  const recognizerRef = useRef<Recognizer | null>(null);
  const decoderRef = useRef<SignDecoder | null>(null);
  const builderRef = useRef(new SentenceBuilder(DEFAULT_SENTENCE));
  const lastHandsAt = useRef(-Infinity);
  const handsVisibleRef = useRef(false);
  const finalizing = useRef(false);
  const sums = useRef({ fps: 0, lm: 0, inf: 0, n: 0, nInf: 0, signs: 0 });

  const publishGlosses = useCallback(() => {
    const items = [...builderRef.current.current];
    setGlosses(items);
    optsRef.current.onGlossesChange?.(items);
  }, []);

  const finalize = useCallback(async () => {
    if (finalizing.current) return;
    const res = builderRef.current.finalize();
    publishGlosses();
    if (!res) return;
    finalizing.current = true;
    const t0 = performance.now();
    const id = newCaptionId();
    try {
      const tr = await api.post<TranslateResult>('/api/translate', { glosses: res.glosses, refine: prefsRef.current.llm_refinement });
      optsRef.current.onSentence?.({ id, text: tr.text, glosses: res.glosses, confidence: res.confidence, source: tr.source, rule: tr.rule, llmRejected: tr.llm_rejected_reason, translateMs: performance.now() - t0 });
    } catch {
      optsRef.current.onSentence?.({ id, text: fallbackSentence(res.glosses), glosses: res.glosses, confidence: res.confidence, source: 'offline', translateMs: performance.now() - t0 });
    } finally {
      finalizing.current = false;
    }
  }, [publishGlosses]);

  // Start / stop the pipeline.
  useEffect(() => {
    if (!opts.enabled) {
      setStatus('off');
      return;
    }
    const video = opts.videoRef.current;
    if (!video) return;
    let cancelled = false;
    let rec: Recognizer | null = null;
    setStatus('loading');
    setError(null);
    (async () => {
      let loaded = null;
      try {
        loaded = await loadActiveModel();
        setModelError(null);
      } catch (e) {
        setModelError((e as Error).message);
      }
      if (cancelled) return;
      const meta = loaded?.meta ?? null;
      setModel(meta);
      const p = prefsRef.current;
      decoderRef.current = meta
        ? new SignDecoder(meta.labels, {
            ...DEFAULT_DECODER,
            threshold: p.confidence_threshold ?? meta.recommended_threshold ?? DEFAULT_DECODER.threshold,
            margin: meta.recommended_margin ?? DEFAULT_DECODER.margin,
            stabilityFrames: p.stability_frames,
            backgroundLabel: meta.background_label,
            cooldownMs: (meta.window_seconds ?? WINDOW_MS / 1000) * 1000,
          })
        : null;
      builderRef.current = new SentenceBuilder({ ...DEFAULT_SENTENCE, pauseMs: p.sentence_pause_ms });
      rec = new Recognizer(
        video,
        { targetFps: optsRef.current.fpsOverride ?? p.target_fps, adaptive: p.adaptive_fps, delegate: p.delegate, usePose: p.use_pose, inferEveryMs: 200, minHandRatio: DEFAULT_DECODER.minHandRatio },
        {
          onLandmarks: ({ frame }) => {
            const v = optsRef.current.videoRef.current;
            if (prefsRef.current.show_landmarks && v) drawLandmarks(optsRef.current.canvasRef?.current ?? null, frame, v.videoWidth, v.videoHeight);
            else drawLandmarks(optsRef.current.canvasRef?.current ?? null, null, v?.videoWidth ?? 0, v?.videoHeight ?? 0);
            if (frame.lh || frame.rh) lastHandsAt.current = frame.t;
            const visible = frame.t - lastHandsAt.current < 400;
            if (visible !== handsVisibleRef.current) {
              handsVisibleRef.current = visible;
              setHandsVisible(visible);
            }
            optsRef.current.onFrame?.(frame);
          },
          onPrediction: (pred) => {
            const dec = decoderRef.current;
            const builder = builderRef.current;
            if (dec && meta) {
              const probs = pred.probs ?? new Float32Array(meta.labels.length);
              const ev = dec.update(probs, pred.probs ? pred.handRatio : 0, pred.t);
              setLastEvent(ev);
              if (pred.probs) setTop(topK(pred.probs, meta.labels, 5));
              else setTop([]);
              if (ev.type === 'sign') {
                sums.current.signs++;
                if (builder.add(ev.label, ev.confidence, ev.t)) {
                  optsRef.current.onGloss?.({ gloss: ev.label, confidence: ev.confidence, t: ev.t });
                  publishGlosses();
                }
              }
            }
            if (builder.tick(pred.t, performance.now() - lastHandsAt.current < 400)) void finalize();
          },
          onStats: (s) => {
            setStats(s);
            if (s.running && s.achievedFps > 0) {
              const a = sums.current;
              a.fps += s.achievedFps;
              a.lm += s.landmarkMs;
              a.n++;
              if (s.inferMs > 0) {
                a.inf += s.inferMs;
                a.nInf++;
              }
            }
          },
          onError: (m) => setError(m),
        },
      );
      recognizerRef.current = rec;
      try {
        await rec.init(loaded ? { bytes: loaded.bytes, meta: loaded.meta } : null);
        if (cancelled) return;
        rec.start();
        setStatus('running');
      } catch (e) {
        if (!cancelled) {
          setError((e as Error).message);
          setStatus('error');
        }
      }
    })();
    return () => {
      cancelled = true;
      rec?.dispose();
      recognizerRef.current = null;
      drawLandmarks(optsRef.current.canvasRef?.current ?? null, null, 0, 0);
      setTop([]);
      setLastEvent(null);
    };
    // Restart only when switching on/off, changing the landmark models, or when a new sign model goes live.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [opts.enabled, prefs.delegate, prefs.use_pose, modelEpoch]);

  // A model trained while this page is open (e.g. after adding a sign) is picked up
  // without a reload: check the active version every MODEL_POLL_MS and restart if it changed.
  const loadedVersion = model?.version ?? null;
  useEffect(() => {
    // a model that failed to load (e.g. feature-spec mismatch) would otherwise be retried every poll
    if (!opts.enabled || status !== 'running' || modelError) return;
    let stopped = false;
    const check = async () => {
      let version: string | null;
      try {
        version = (await api.get<ModelMetadata>('/api/models/active/metadata')).version;
      } catch (e) {
        if (!(e instanceof ApiError && e.status === 404)) return; // offline etc.: keep the current model
        version = null;
      }
      if (!stopped && version !== loadedVersion) setModelEpoch((n) => n + 1);
    };
    const id = window.setInterval(() => void check(), MODEL_POLL_MS);
    return () => {
      stopped = true;
      window.clearInterval(id);
    };
  }, [opts.enabled, status, loadedVersion, modelError]);

  // Live-tunable settings.
  useEffect(() => {
    recognizerRef.current?.setOptions({ targetFps: opts.fpsOverride ?? prefs.target_fps, adaptive: prefs.adaptive_fps });
    const meta = model;
    decoderRef.current?.setConfig({
      threshold: prefs.confidence_threshold ?? meta?.recommended_threshold ?? DEFAULT_DECODER.threshold,
      stabilityFrames: prefs.stability_frames,
    });
    builderRef.current.config = { ...builderRef.current.config, pauseMs: prefs.sentence_pause_ms };
  }, [prefs.target_fps, prefs.adaptive_fps, prefs.confidence_threshold, prefs.stability_frames, prefs.sentence_pause_ms, model, opts.fpsOverride]);

  const removeLast = useCallback(() => {
    builderRef.current.removeLast();
    publishGlosses();
  }, [publishGlosses]);
  const removeAt = useCallback(
    (i: number) => {
      builderRef.current.removeAt(i);
      publishGlosses();
    },
    [publishGlosses],
  );
  const clear = useCallback(() => {
    builderRef.current.clear();
    publishGlosses();
  }, [publishGlosses]);

  const averages = useCallback((): RecognitionAverages => {
    const a = sums.current;
    return { fps: a.n ? a.fps / a.n : null, landmarkMs: a.n ? a.lm / a.n : null, inferMs: a.nInf ? a.inf / a.nInf : null, signs: a.signs };
  }, []);

  const benchmark = useCallback((runs = 100) => recognizerRef.current?.benchmark(runs) ?? Promise.reject(new Error('recognition is not running')), []);

  return { status, error, modelError, model, stats, top, lastEvent, glosses, handsVisible, finalizeNow: finalize, removeLast, removeAt, clear, averages, benchmark };
}
