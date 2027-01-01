// Recognition widgets shared by the call room and the Recognition Studio.
import { AlertTriangle, X } from 'lucide-react';
import { useEffect, useRef, useState, type RefObject } from 'react';
import type { GlossItem } from '../ai/glossBuffer';
import type { DecoderEvent } from '../ai/postprocess';
import type { RecognizerStats } from '../ai/recognizer';
import type { ModelMetadata, RankedLabel } from '../ai/types';
import { Badge, cx } from './ui';

export function VideoView({ stream, muted, mirrored, videoRef, className, label }: { stream: MediaStream | null; muted?: boolean; mirrored?: boolean; videoRef?: RefObject<HTMLVideoElement | null>; className?: string; label: string }) {
  const own = useRef<HTMLVideoElement | null>(null);
  const ref = videoRef ?? own;
  const [blocked, setBlocked] = useState(false);
  useEffect(() => {
    const v = ref.current;
    if (v && v.srcObject !== stream) {
      v.srcObject = stream;
      if (stream) {
        v.play()
          .then(() => setBlocked(false))
          // Browsers may refuse to autoplay media with sound; offer a visible button instead of a silent black tile.
          .catch((err: DOMException) => setBlocked(err?.name === 'NotAllowedError'));
      }
    }
  }, [stream, ref]);
  const video = <video ref={ref} aria-label={label} autoPlay playsInline muted={muted} className={cx('h-full w-full object-cover', mirrored && 'mirror', className)} />;
  if (!blocked) return video;
  return (
    <div className="relative h-full w-full">
      {video}
      <button
        type="button"
        onClick={() => ref.current?.play().then(() => setBlocked(false)).catch(() => undefined)}
        className="absolute inset-0 m-auto h-fit w-fit rounded-xl bg-white px-5 py-3 font-medium text-slate-900 shadow-lg"
      >
        Click to start video and sound
      </button>
    </div>
  );
}

export function ConfidenceMeter({ value, threshold }: { value: number | null; threshold: number }) {
  const pct = Math.round((value ?? 0) * 100);
  const ok = value !== null && value >= threshold;
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs text-slate-500 dark:text-slate-400">
        <span>Confidence</span>
        <span className="tabular-nums">{value === null ? '—' : `${pct}%`}</span>
      </div>
      <div className="relative h-2 rounded-full bg-slate-200 dark:bg-slate-800" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct} aria-label="Recognition confidence">
        <div className={cx('h-2 rounded-full transition-all', ok ? 'bg-emerald-500' : 'bg-amber-500')} style={{ width: `${pct}%` }} />
        <div className="absolute top-[-3px] h-3.5 w-0.5 bg-slate-500" style={{ left: `${threshold * 100}%` }} title={`Threshold ${Math.round(threshold * 100)}%`} />
      </div>
    </div>
  );
}

export function TopPredictions({ top, threshold }: { top: RankedLabel[]; threshold: number }) {
  if (!top.length) return <p className="text-xs text-slate-500">No prediction (hands not visible or no model).</p>;
  return (
    <ul className="space-y-1.5" aria-label="Top predictions">
      {top.map((t) => (
        <li key={t.label} className="text-xs">
          <div className="flex justify-between">
            <span className="font-mono">{t.label}</span>
            <span className="tabular-nums text-slate-500">{(t.p * 100).toFixed(1)}%</span>
          </div>
          <div className="mt-0.5 h-1.5 rounded-full bg-slate-200 dark:bg-slate-800">
            <div className={cx('h-1.5 rounded-full', t.p >= threshold ? 'bg-brand-500' : 'bg-slate-400')} style={{ width: `${Math.max(1, t.p * 100)}%` }} />
          </div>
        </li>
      ))}
    </ul>
  );
}

export function DecoderStatus({ event }: { event: DecoderEvent | null }) {
  if (!event) return <Badge>waiting</Badge>;
  switch (event.type) {
    case 'sign':
      return <Badge tone="green">recognised {event.label}</Badge>;
    case 'candidate':
      return (
        <Badge tone="brand">
          {event.label}? ({event.streak})
        </Badge>
      );
    case 'uncertain':
      return (
        <Badge tone="amber">
          <AlertTriangle className="h-3 w-3" aria-hidden /> unknown sign ({event.reason === 'ambiguous' ? 'ambiguous' : 'low confidence'})
        </Badge>
      );
    case 'background':
      return <Badge>no sign</Badge>;
    case 'idle':
      return <Badge>hands down</Badge>;
  }
}

export function GlossChips({ glosses, onRemove }: { glosses: GlossItem[]; onRemove?(i: number): void }) {
  if (!glosses.length) return <p className="text-sm text-slate-400">Sign to start a sentence…</p>;
  return (
    <ul className="flex flex-wrap gap-1.5" aria-label="Recognised glosses in the current sentence">
      {glosses.map((g, i) => (
        <li key={`${g.gloss}-${g.t}`} className="inline-flex items-center gap-1 rounded-lg bg-brand-50 py-1 pl-2.5 pr-1 font-mono text-sm text-brand-800 dark:bg-brand-900/40 dark:text-brand-100">
          {g.gloss}
          <span className="text-[10px] text-brand-500">{Math.round(g.confidence * 100)}</span>
          {onRemove && (
            <button type="button" onClick={() => onRemove(i)} className="rounded p-0.5 hover:bg-brand-100 dark:hover:bg-brand-800" aria-label={`Remove ${g.gloss}`}>
              <X className="h-3 w-3" />
            </button>
          )}
        </li>
      ))}
    </ul>
  );
}

const fmt = (v: number | null | undefined, d = 1, unit = '') => (v === null || v === undefined || !Number.isFinite(v) || v === 0 ? '—' : `${v.toFixed(d)}${unit}`);

export function RecognitionMetrics({ stats, extra }: { stats: RecognizerStats | null; extra?: { label: string; value: string }[] }) {
  const rows = [
    { label: 'Recognition FPS', value: stats ? `${stats.achievedFps} / ${stats.currentFps}` : '—' },
    { label: 'Landmarks (MediaPipe)', value: fmt(stats?.landmarkMs, 1, ' ms') },
    { label: 'Model inference', value: fmt(stats?.inferMs, 2, ' ms') },
    { label: 'MediaPipe load', value: fmt(stats?.mediapipeLoadMs, 0, ' ms') },
    { label: 'Model load', value: stats?.hasModel ? fmt(stats.modelLoadMs, 0, ' ms') : 'no model' },
    { label: 'Delegate', value: stats?.delegate ?? '—' },
    { label: 'CPU pressure', value: stats?.cpuPressure ?? 'n/a in this browser' },
    { label: 'JS heap', value: stats?.jsHeapMb ? `${stats.jsHeapMb.toFixed(0)} MB` : 'n/a in this browser' },
    ...(extra ?? []),
  ];
  return (
    <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
      {rows.map((r) => (
        <div key={r.label} className="contents">
          <dt className="text-slate-500 dark:text-slate-400">{r.label}</dt>
          <dd className="text-right font-medium tabular-nums">{r.value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function ModelBadge({ model, modelError }: { model: ModelMetadata | null; modelError: string | null }) {
  if (modelError) return <Badge tone="red">model error</Badge>;
  if (!model) return <Badge tone="amber">no trained model · landmarks only</Badge>;
  return (
    <span className="inline-flex flex-wrap items-center gap-1">
      <Badge tone="brand">{model.version}</Badge>
      {model.synthetic && <Badge tone="red">SYNTHETIC test model · not ISL</Badge>}
      {model.pretrained && <Badge tone="slate">built-in starter model · {model.labels.filter((l) => !l.startsWith('_')).length} signs</Badge>}
    </span>
  );
}
