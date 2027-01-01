import { Circle, Database, Gauge, Play, Square, Trash2 } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FEATURE_SPEC_VERSION, WINDOW_MS, handPresenceRatio } from '../ai/features';
import type { RawFrame } from '../ai/types';
import { drawLandmarks } from '../components/LandmarkCanvas';
import { ConfidenceMeter, DecoderStatus, GlossChips, ModelBadge, RecognitionMetrics, TopPredictions, VideoView } from '../components/recognition';
import { Alert, Badge, Button, Card, EmptyState, Field, PageHeader, Select, Spinner, Tabs, Toggle, cx } from '../components/ui';
import { usePreferences } from '../contexts/PreferencesContext';
import { useSignRecognition, type SentenceResult } from '../hooks/useSignRecognition';
import { api, type DatasetStats, type SampleSummary, type VocabSign } from '../services/api';
import { getLocalMedia, stopStream, type LocalMedia } from '../webrtc/media';

// Shown when no model exists: the command must use the project's virtual environment, not the system Python.
const TRAIN_COMMAND = typeof navigator !== 'undefined' && /windows/i.test(navigator.userAgent) ? 'scripts\\train.cmd' : 'scripts/train.sh';

type Tab = 'live' | 'collect' | 'dataset';
const TARGET_REPS = 5;

export default function Studio() {
  const [tab, setTab] = useState<Tab>('live');
  const [media, setMedia] = useState<LocalMedia | null>(null);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let cancelled = false;
    getLocalMedia(undefined, false).then((m) => {
      if (cancelled) return stopStream(m.stream);
      stream = m.stream;
      setMedia(m);
    });
    return () => {
      cancelled = true;
      stopStream(stream);
    };
  }, []);

  return (
    <div>
      <PageHeader
        title="Recognition Studio"
        subtitle="Test the recogniser on your own camera, record consented training samples and review the dataset."
        actions={
          <Tabs<Tab>
            tabs={[
              { id: 'live', label: 'Live test' },
              { id: 'collect', label: 'Collect data' },
              { id: 'dataset', label: 'Dataset' },
            ]}
            value={tab}
            onChange={setTab}
          />
        }
      />
      {media?.error && !media.hasVideo && (
        <div className="mb-4">
          <Alert tone="red" title="Camera unavailable">
            {media.error}
          </Alert>
        </div>
      )}
      {tab === 'live' && <LiveTest media={media} />}
      {tab === 'collect' && <Collect media={media} />}
      {tab === 'dataset' && <DatasetReview />}
    </div>
  );
}

function CameraPanel({ media, videoRef, canvasRef, children }: { media: LocalMedia | null; videoRef: React.RefObject<HTMLVideoElement | null>; canvasRef: React.RefObject<HTMLCanvasElement | null>; children?: React.ReactNode }) {
  return (
    <div className="relative aspect-[4/3] overflow-hidden rounded-2xl bg-slate-900">
      {media ? <VideoView stream={media.stream} muted mirrored videoRef={videoRef} label="Camera" className="object-fill" /> : <div className="grid h-full place-items-center"><Spinner label="Starting camera" /></div>}
      <canvas ref={canvasRef} className="mirror pointer-events-none absolute inset-0 h-full w-full" aria-hidden />
      {children}
    </div>
  );
}

// ------------------------------------------------------------------ live test

function LiveTest({ media }: { media: LocalMedia | null }) {
  const { prefs } = usePreferences();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [running, setRunning] = useState(true);
  const [sentences, setSentences] = useState<SentenceResult[]>([]);
  const [bench, setBench] = useState<{ runs: number; meanMs: number; p50Ms: number; p95Ms: number } | null>(null);
  const [benchError, setBenchError] = useState<string | null>(null);
  const rec = useSignRecognition({
    videoRef,
    canvasRef,
    enabled: running && Boolean(media?.hasVideo),
    onSentence: (s) => setSentences((l) => [s, ...l].slice(0, 20)),
  });
  const threshold = prefs.confidence_threshold ?? rec.model?.recommended_threshold ?? 0.7;

  return (
    <div className="grid gap-6 lg:grid-cols-[1.3fr_1fr]">
      <div className="space-y-4">
        <CameraPanel media={media} videoRef={videoRef} canvasRef={canvasRef}>
          <div className="absolute left-3 top-3 flex gap-1.5">
            <Badge tone={rec.handsVisible ? 'green' : 'slate'}>{rec.handsVisible ? 'hands detected' : 'no hands'}</Badge>
            <Badge tone="slate">{rec.status}</Badge>
          </div>
        </CameraPanel>
        <div className="flex flex-wrap items-center gap-2">
          <Button variant={running ? 'secondary' : 'primary'} icon={running ? <Square className="h-4 w-4" /> : <Play className="h-4 w-4" />} onClick={() => setRunning((v) => !v)}>
            {running ? 'Stop recognition' : 'Start recognition'}
          </Button>
          <ModelBadge model={rec.model} modelError={rec.modelError} />
        </div>
        {rec.error && <Alert tone="red">{rec.error}</Alert>}
        {rec.modelError && <Alert tone="red">{rec.modelError}</Alert>}
        {!rec.model && rec.status === 'running' && (
          <Alert tone="amber" title="No trained model yet">
            MediaPipe landmark extraction is running (see the overlay), but there is no sign model to classify them. Record samples in
            <strong> Collect data</strong>, then run <code>{TRAIN_COMMAND}</code> in the project folder. The Studio and calls
            pick up the new model automatically.
          </Alert>
        )}
        {rec.model?.synthetic && <Alert tone="red">The active model was trained on SYNTHETIC test data, not ISL. Its predictions are meaningless for real signs.</Alert>}
        <Card title="Sentence builder" subtitle="Glosses join a sentence; a pause with hands down sends it to the translator.">
          <div className="mb-3 flex items-center justify-between">
            <DecoderStatus event={rec.lastEvent} />
          </div>
          <GlossChips glosses={rec.glosses} onRemove={rec.removeAt} />
          <div className="mt-3 flex gap-2">
            <Button size="sm" onClick={() => void rec.finalizeNow()} disabled={!rec.glosses.length}>
              Translate now
            </Button>
            <Button size="sm" variant="secondary" onClick={rec.clear} disabled={!rec.glosses.length}>
              Clear
            </Button>
          </div>
          {sentences.length > 0 && (
            <ul className="mt-4 divide-y divide-slate-100 dark:divide-slate-800">
              {sentences.map((s) => (
                <li key={s.id} className="py-2">
                  <p className="font-medium">{s.text}</p>
                  <p className="font-mono text-xs text-slate-500">
                    {s.glosses.join(' + ')} · {s.source}
                    {s.rule ? ` (${s.rule})` : ''} · {s.translateMs.toFixed(0)} ms · conf {(s.confidence * 100).toFixed(0)}%
                  </p>
                  {s.llmRejected && <p className="text-xs text-amber-600">LLM output not used: {s.llmRejected}</p>}
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
      <div className="space-y-4">
        <Card title="Predictions">
          <div className="space-y-4">
            <ConfidenceMeter value={rec.top[0]?.p ?? null} threshold={threshold} />
            <TopPredictions top={rec.top} threshold={threshold} />
          </div>
        </Card>
        <Card title="Performance (measured live)" actions={<Gauge className="h-4 w-4 text-slate-400" aria-hidden />}>
          <RecognitionMetrics stats={rec.stats} />
          <div className="mt-4 border-t border-slate-100 pt-4 dark:border-slate-800">
            <Button
              size="sm"
              variant="secondary"
              disabled={!rec.stats?.hasModel}
              onClick={async () => {
                setBenchError(null);
                try {
                  setBench(await rec.benchmark(200));
                } catch (e) {
                  setBenchError((e as Error).message);
                }
              }}
            >
              Benchmark model in this browser (200 runs)
            </Button>
            {bench && (
              <p className="mt-2 text-xs text-slate-600 dark:text-slate-300">
                ONNX Runtime Web (wasm, 1 thread): mean {bench.meanMs.toFixed(3)} ms · p50 {bench.p50Ms.toFixed(3)} ms · p95 {bench.p95Ms.toFixed(3)} ms
              </p>
            )}
            {benchError && <p className="mt-2 text-xs text-red-600">{benchError}</p>}
          </div>
        </Card>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ data collection

type RecState = { kind: 'idle' } | { kind: 'countdown'; n: number } | { kind: 'recording'; started: number } | { kind: 'saving' };

function Collect({ media }: { media: LocalMedia | null }) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [vocab, setVocab] = useState<VocabSign[]>([]);
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [participant, setParticipant] = useState(() => localStorage.getItem('sb-participant') ?? 'P01');
  const [consent, setConsent] = useState(false);
  const [label, setLabel] = useState('');
  const [reps, setReps] = useState(TARGET_REPS);
  const [state, setState] = useState<RecState>({ kind: 'idle' });
  const [log, setLog] = useState<{ ok: boolean; text: string }[]>([]);
  const [keepWeak, setKeepWeak] = useState(false);
  const framesRef = useRef<RawFrame[]>([]);
  const recStart = useRef<number | null>(null);
  const abort = useRef(false);

  const rec = useSignRecognition({
    videoRef,
    canvasRef,
    enabled: Boolean(media?.hasVideo),
    fpsOverride: 15,
    onFrame: (f) => {
      if (recStart.current !== null) framesRef.current.push({ ...f, t: Math.round((f.t - recStart.current) * 10) / 10 });
    },
  });

  const refresh = useCallback(() => {
    api.get<{ signs: VocabSign[] }>('/api/vocabulary').then((v) => {
      setVocab(v.signs);
      setLabel((l) => l || v.signs[0]?.gloss || '');
    });
    api.get<DatasetStats>('/api/dataset/stats').then(setStats);
  }, []);
  useEffect(refresh, [refresh]);
  useEffect(() => localStorage.setItem('sb-participant', participant), [participant]);

  const pidValid = /^[A-Za-z0-9_-]{1,32}$/.test(participant);
  const countFor = (g: string) => stats?.matrix[g]?.[participant] ?? 0;
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

  async function recordOne(): Promise<boolean> {
    for (let n = 3; n > 0; n--) {
      if (abort.current) return false;
      setState({ kind: 'countdown', n });
      await sleep(1000);
    }
    framesRef.current = [];
    recStart.current = performance.now();
    setState({ kind: 'recording', started: Date.now() });
    await sleep(WINDOW_MS);
    recStart.current = null;
    const frames = framesRef.current.filter((f) => f.t >= 0 && f.t <= WINDOW_MS);
    const v = videoRef.current;
    const ratio = handPresenceRatio(frames);
    const isBackground = label.startsWith('_');
    if (frames.length < 8) {
      setLog((l) => [{ ok: false, text: `${label}: only ${frames.length} frames captured — the computer may be too busy; try again.` }, ...l]);
      return false;
    }
    if (!isBackground && ratio < 0.5 && !keepWeak) {
      setLog((l) => [{ ok: false, text: `${label}: hands visible in ${(ratio * 100).toFixed(0)}% of frames — not saved. Keep hands in view.` }, ...l]);
      return false;
    }
    setState({ kind: 'saving' });
    try {
      const fps = frames.length / (WINDOW_MS / 1000);
      await api.post<SampleSummary>('/api/dataset/samples', {
        label,
        participant_id: participant,
        consent: true,
        feature_spec: FEATURE_SPEC_VERSION,
        metadata: {
          width: v?.videoWidth || 640,
          height: v?.videoHeight || 480,
          duration_ms: WINDOW_MS,
          fps: Math.round(fps * 100) / 100,
          delegate: rec.stats?.delegate ?? undefined,
          user_agent: navigator.userAgent.slice(0, 300),
        },
        frames,
      });
      setLog((l) => [{ ok: true, text: `${label}: saved (${frames.length} frames, hands ${(ratio * 100).toFixed(0)}%)` }, ...l]);
      return true;
    } catch (e) {
      setLog((l) => [{ ok: false, text: `${label}: upload failed — ${(e as Error).message}` }, ...l]);
      return false;
    }
  }

  async function startSession() {
    abort.current = false;
    let saved = 0;
    let attempts = 0;
    while (saved < reps && attempts < reps * 2 && !abort.current) {
      attempts++;
      if (await recordOne()) saved++;
      await sleep(600);
    }
    setState({ kind: 'idle' });
    refresh();
  }

  const busy = state.kind !== 'idle';
  const categories = useMemo(() => [...new Set(vocab.map((s) => s.category))], [vocab]);

  return (
    <div className="grid gap-6 lg:grid-cols-[1.3fr_1fr]">
      <div className="space-y-4">
        <CameraPanel media={media} videoRef={videoRef} canvasRef={canvasRef}>
          {state.kind === 'countdown' && <div className="absolute inset-0 grid place-items-center bg-black/40 text-7xl font-bold text-white">{state.n}</div>}
          {state.kind === 'recording' && (
            <div className="absolute left-3 top-3 flex items-center gap-2 rounded-lg bg-red-600 px-3 py-1 text-sm font-medium text-white">
              <Circle className="h-3 w-3 animate-pulse fill-white" aria-hidden /> Recording {label}
            </div>
          )}
          {state.kind === 'saving' && <div className="absolute left-3 top-3 rounded-lg bg-slate-800 px-3 py-1 text-sm text-white">Saving…</div>}
          <div className="absolute bottom-3 right-3">
            <Badge tone={rec.handsVisible ? 'green' : 'slate'}>{rec.handsVisible ? 'hands detected' : 'no hands'}</Badge>
          </div>
        </CameraPanel>
        <Card title="Recording log">
          {log.length === 0 ? (
            <p className="text-sm text-slate-500">Each sample is a {WINDOW_MS / 1000}-second window of landmarks. No video is stored.</p>
          ) : (
            <ul className="max-h-56 space-y-1 overflow-y-auto text-sm" aria-live="polite">
              {log.map((l, i) => (
                <li key={i} className={l.ok ? 'text-emerald-700 dark:text-emerald-400' : 'text-amber-700 dark:text-amber-400'}>
                  {l.ok ? '✓' : '!'} {l.text}
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
      <div className="space-y-4">
        <Card title="1 · Participant and consent">
          <Field label="Participant ID (pseudonym)" hint="Use a code such as P01 — never a real name." value={participant} onChange={(e) => { setParticipant(e.target.value.trim()); setConsent(false); }} error={pidValid ? undefined : 'Letters, digits, - or _ only'} />
          <label className="mt-4 flex items-start gap-3 rounded-xl bg-slate-50 p-3 text-sm dark:bg-slate-800/60">
            <input type="checkbox" className="mt-1 h-4 w-4" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
            <span>
              The participant <strong>{participant || '—'}</strong> has agreed that hand and upper-body <strong>landmark coordinates</strong> (not video
              or images) from these recordings are stored and used to train and evaluate the SignBridge recognition model, and knows the samples can be
              deleted on request.
            </span>
          </label>
        </Card>
        <Card title="2 · Choose a sign" subtitle={`Target: ${TARGET_REPS} repetitions per participant and sign.`}>
          <Select label="Sign" value={label} onChange={(e) => setLabel(e.target.value)} disabled={busy}>
            {categories.map((c) => (
              <optgroup key={c} label={c}>
                {vocab
                  .filter((s) => s.category === c)
                  .map((s) => (
                    <option key={s.gloss} value={s.gloss}>
                      {s.gloss} — {countFor(s.gloss)}/{TARGET_REPS}
                    </option>
                  ))}
              </optgroup>
            ))}
          </Select>
          <p className="mt-2 text-xs text-slate-500">
            Perform the sign as given by the ISLRTC dictionary or a fluent signer. <code>_background</code> = resting hands or other non-sign movement (helps the
            model reject unknown input).
          </p>
          <div className="mt-3 grid grid-cols-2 gap-3">
            <Field label="Repetitions" type="number" min={1} max={20} value={reps} onChange={(e) => setReps(Math.max(1, Math.min(20, Number(e.target.value) || 1)))} />
          </div>
          <Toggle label="Keep samples with few hand detections" description="Normally rejected automatically (hands < 50% of frames)." checked={keepWeak} onChange={setKeepWeak} />
        </Card>
        <div className="flex gap-2">
          <Button size="lg" icon={<Circle className="h-4 w-4" />} disabled={!consent || !pidValid || !label || busy || rec.status !== 'running'} onClick={() => void startSession()}>
            Record {reps} sample{reps > 1 ? 's' : ''}
          </Button>
          {busy && (
            <Button size="lg" variant="secondary" onClick={() => (abort.current = true)}>
              Stop
            </Button>
          )}
        </div>
        {rec.status !== 'running' && <p className="text-sm text-slate-500">Starting landmark detection… ({rec.status})</p>}
        {!consent && <p className="text-sm text-slate-500">Recording is enabled once consent is confirmed.</p>}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ dataset review

function DatasetReview() {
  const [samples, setSamples] = useState<SampleSummary[] | null>(null);
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [label, setLabel] = useState('');
  const [participant, setParticipant] = useState('');
  const [preview, setPreview] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    const q = new URLSearchParams();
    if (label) q.set('label', label);
    if (participant) q.set('participant', participant);
    api.get<SampleSummary[]>(`/api/dataset/samples?${q}`).then(setSamples).catch((e: Error) => setError(e.message));
    api.get<DatasetStats>('/api/dataset/stats').then(setStats).catch(() => undefined);
  }, [label, participant]);
  useEffect(load, [load]);

  const mark = async (id: string, quality: 'ok' | 'bad') => {
    try {
      await api.patch(`/api/dataset/samples/${id}`, { quality });
      load();
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const remove = async (id: string) => {
    if (!confirm('Delete this sample permanently?')) return;
    try {
      await api.del(`/api/dataset/samples/${id}`);
      if (preview === id) setPreview(null);
      load();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const labels = stats ? Object.keys(stats.per_label).sort() : [];
  const parts = stats ? Object.keys(stats.per_participant).sort() : [];

  return (
    <div className="space-y-6">
      {error && <Alert tone="red">{error}</Alert>}
      <Card title="Coverage" subtitle={stats ? `${stats.usable} usable samples · ${stats.bad} marked bad · ${parts.length} participants` : undefined}>
        {!stats || stats.total === 0 ? (
          <EmptyState icon={<Database className="h-8 w-8" />} title="No samples yet">
            Record signs in the Collect data tab.
          </EmptyState>
        ) : (
          <div className="overflow-x-auto">
            <table className="text-xs">
              <thead>
                <tr>
                  <th className="px-2 py-1 text-left font-medium text-slate-500">Sign</th>
                  {parts.map((p) => (
                    <th key={p} className="px-2 py-1 font-mono font-medium text-slate-500">
                      {p}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {labels.map((l) => (
                  <tr key={l}>
                    <td className="px-2 py-1 font-mono">{l}</td>
                    {parts.map((p) => {
                      const n = stats.matrix[l]?.[p] ?? 0;
                      return (
                        <td key={p} className="px-1 py-0.5 text-center">
                          <span className={cx('inline-block min-w-8 rounded px-1.5 py-0.5 tabular-nums', n >= TARGET_REPS ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-200' : n > 0 ? 'bg-amber-100 text-amber-800 dark:bg-amber-900/40 dark:text-amber-200' : 'text-slate-400')}>
                            {n}
                          </span>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <Card
        title="Samples"
        actions={
          <div className="flex gap-2">
            <Select label="Sign" value={label} onChange={(e) => setLabel(e.target.value)}>
              <option value="">All</option>
              {labels.map((l) => (
                <option key={l}>{l}</option>
              ))}
            </Select>
            <Select label="Participant" value={participant} onChange={(e) => setParticipant(e.target.value)}>
              <option value="">All</option>
              {parts.map((p) => (
                <option key={p}>{p}</option>
              ))}
            </Select>
          </div>
        }
      >
        {preview && <SamplePreview id={preview} onClose={() => setPreview(null)} />}
        {!samples ? (
          <Spinner />
        ) : samples.length === 0 ? (
          <p className="text-sm text-slate-500">No samples match.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-slate-500">
                <tr>
                  <th className="py-2 pr-3 font-medium">Sign</th>
                  <th className="py-2 pr-3 font-medium">Participant</th>
                  <th className="py-2 pr-3 font-medium">Recorded</th>
                  <th className="py-2 pr-3 font-medium">Frames</th>
                  <th className="py-2 pr-3 font-medium">Hands</th>
                  <th className="py-2 pr-3 font-medium">Quality</th>
                  <th className="py-2 font-medium">
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {samples.map((s) => (
                  <tr key={s.id}>
                    <td className="py-2 pr-3 font-mono">{s.label}</td>
                    <td className="py-2 pr-3 font-mono">{s.participant_id}</td>
                    <td className="py-2 pr-3 text-xs text-slate-500">{s.created_at ? new Date(s.created_at).toLocaleString() : '—'}</td>
                    <td className="py-2 pr-3 tabular-nums">{s.num_frames}</td>
                    <td className="py-2 pr-3 tabular-nums">{(s.hand_presence_ratio * 100).toFixed(0)}%</td>
                    <td className="py-2 pr-3">
                      <Badge tone={s.quality === 'ok' ? 'green' : s.quality === 'bad' ? 'red' : 'slate'}>{s.quality}</Badge>
                    </td>
                    <td className="py-2 text-right">
                      <div className="inline-flex gap-1">
                        <Button size="sm" variant="ghost" onClick={() => setPreview(s.id)}>
                          Replay
                        </Button>
                        <Button size="sm" variant="ghost" onClick={() => void mark(s.id, 'ok')}>
                          OK
                        </Button>
                        <Button size="sm" variant="ghost" onClick={() => void mark(s.id, 'bad')}>
                          Bad
                        </Button>
                        <Button size="sm" variant="ghost" onClick={() => void remove(s.id)} aria-label="Delete sample" icon={<Trash2 className="h-4 w-4" />} />
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}

/** Replays a stored landmark sequence so annotators can check it without any video. */
function SamplePreview({ id, onClose }: { id: string; onClose(): void }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [sample, setSample] = useState<{ label: string; participant_id: string; frames: RawFrame[]; metadata: { width: number; height: number; duration_ms: number } } | null>(null);
  useEffect(() => {
    api.get<typeof sample>(`/api/dataset/samples/${id}`).then(setSample);
  }, [id]);
  useEffect(() => {
    if (!sample) return;
    let raf = 0;
    const start = performance.now();
    const w = 480;
    const h = Math.round((480 * sample.metadata.height) / sample.metadata.width);
    const tick = () => {
      const t = (performance.now() - start) % (sample.metadata.duration_ms + 500);
      let frame: RawFrame | null = null;
      for (const f of sample.frames) if (f.t <= t) frame = f;
      drawLandmarks(canvasRef.current, frame, w, h);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [sample]);
  return (
    <div className="mb-4 flex flex-wrap items-start gap-4 rounded-xl bg-slate-900 p-3 text-white">
      <canvas ref={canvasRef} className="mirror w-full max-w-sm rounded-lg bg-slate-950" aria-label="Landmark replay" />
      <div className="text-sm">
        {sample ? (
          <>
            <p className="font-mono text-lg">{sample.label}</p>
            <p className="text-slate-400">participant {sample.participant_id}</p>
            <p className="text-slate-400">{sample.frames.length} frames</p>
          </>
        ) : (
          <Spinner />
        )}
        <Button size="sm" variant="secondary" className="mt-3" onClick={onClose}>
          Close
        </Button>
      </div>
    </div>
  );
}
