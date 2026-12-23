// Lightweight SVG/HTML charts (no chart library). Colours come from the
// .viz-root roles in index.css (validated categorical slots + one blue ramp).
import { useEffect, useMemo, useRef, useState } from 'react';
import { cx } from './ui';

function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T | null>(null);
  const [w, setW] = useState(600);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(280, Math.floor(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

export interface Series {
  name: string;
  slot: 1 | 2 | 3;
  points: { x: number; y: number }[];
}

const fmtNum = (v: number, digits = 3) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(digits));

/** Line chart with crosshair tooltip, legend and end labels (one y-axis only). */
export function LineChart({ title, series, xLabel, yDomain, height = 220, digits = 3 }: { title: string; series: Series[]; xLabel: string; yDomain?: [number, number]; height?: number; digits?: number }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const m = { top: 10, right: 96, bottom: 34, left: 44 };
  const innerW = width - m.left - m.right;
  const innerH = height - m.top - m.bottom;
  const xs = series.flatMap((s) => s.points.map((p) => p.x));
  const ys = series.flatMap((s) => s.points.map((p) => p.y)).filter(Number.isFinite);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const [yMin, yMax] = yDomain ?? [Math.min(0, ...ys), Math.max(...ys) * 1.05 || 1];
  const sx = (x: number) => m.left + (xMax === xMin ? innerW / 2 : ((x - xMin) / (xMax - xMin)) * innerW);
  const sy = (y: number) => m.top + innerH - ((y - yMin) / (yMax - yMin || 1)) * innerH;
  const yTicks = Array.from({ length: 5 }, (_, i) => yMin + ((yMax - yMin) * i) / 4);
  const xTicks = useMemo(() => {
    const n = Math.min(6, xMax - xMin + 1);
    return Array.from({ length: n }, (_, i) => Math.round(xMin + ((xMax - xMin) * i) / Math.max(1, n - 1)));
  }, [xMin, xMax]);

  // end labels, nudged apart so they never overlap
  const ends = series
    .map((s) => ({ s, last: s.points[s.points.length - 1] }))
    .filter((e) => e.last)
    .map((e) => ({ ...e, y: sy(e.last.y) }))
    .sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;

  const hoverX = hover !== null ? hover : null;
  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = (e.target as SVGRectElement).getBoundingClientRect();
    const x = xMin + ((e.clientX - rect.left) / rect.width) * (xMax - xMin);
    let best = xs[0];
    for (const v of xs) if (Math.abs(v - x) < Math.abs(best - x)) best = v;
    setHover(best);
  };

  if (!xs.length) return null;
  return (
    <figure className="viz-root" ref={ref}>
      <figcaption className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <span className="text-sm font-medium">{title}</span>
        {series.length > 1 && (
          <span className="flex flex-wrap gap-3 text-xs" style={{ color: 'var(--viz-ink2)' }}>
            {series.map((s) => (
              <span key={s.name} className="inline-flex items-center gap-1.5">
                <span className="inline-block h-0.5 w-4 rounded" style={{ background: `var(--viz-s${s.slot})` }} />
                {s.name}
              </span>
            ))}
          </span>
        )}
      </figcaption>
      <div className="relative">
        <svg width={width} height={height} role="img" aria-label={`${title}. Use the table below for exact values.`}>
          {yTicks.map((t) => (
            <g key={t}>
              <line x1={m.left} x2={m.left + innerW} y1={sy(t)} y2={sy(t)} stroke="var(--viz-grid)" strokeWidth={1} />
              <text x={m.left - 6} y={sy(t)} dy="0.32em" textAnchor="end" fontSize={11} fill="var(--viz-ink2)">
                {fmtNum(t, 2)}
              </text>
            </g>
          ))}
          <line x1={m.left} x2={m.left + innerW} y1={m.top + innerH} y2={m.top + innerH} stroke="var(--viz-axis)" />
          {xTicks.map((t) => (
            <text key={t} x={sx(t)} y={m.top + innerH + 16} textAnchor="middle" fontSize={11} fill="var(--viz-ink2)">
              {t}
            </text>
          ))}
          <text x={m.left + innerW / 2} y={height - 4} textAnchor="middle" fontSize={11} fill="var(--viz-ink2)">
            {xLabel}
          </text>
          {series.map((s) => (
            <polyline key={s.name} fill="none" stroke={`var(--viz-s${s.slot})`} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" points={s.points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(' ')} />
          ))}
          {ends.map(({ s, last, y }) => (
            <g key={s.name}>
              <circle cx={sx(last.x)} cy={sy(last.y)} r={4} fill={`var(--viz-s${s.slot})`} stroke="var(--viz-surface)" strokeWidth={2} />
              <text x={sx(last.x) + 8} y={y} dy="0.32em" fontSize={11} fill="var(--viz-ink)">
                {s.name}
              </text>
            </g>
          ))}
          {hoverX !== null && (
            <g pointerEvents="none">
              <line x1={sx(hoverX)} x2={sx(hoverX)} y1={m.top} y2={m.top + innerH} stroke="var(--viz-axis)" strokeDasharray="3 3" />
              {series.map((s) => {
                const p = s.points.find((q) => q.x === hoverX);
                return p ? <circle key={s.name} cx={sx(p.x)} cy={sy(p.y)} r={4.5} fill={`var(--viz-s${s.slot})`} stroke="var(--viz-surface)" strokeWidth={2} /> : null;
              })}
            </g>
          )}
          <rect x={m.left} y={m.top} width={innerW} height={innerH} fill="transparent" onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
        </svg>
        {hoverX !== null && (
          <div
            className="pointer-events-none absolute z-10 rounded-lg bg-white px-3 py-2 text-xs shadow-lg ring-1 ring-black/10 dark:bg-slate-800 dark:ring-white/10"
            style={{ left: Math.min(sx(hoverX) + 12, width - 170), top: m.top }}
          >
            <p className="mb-1 font-medium">
              {xLabel} {hoverX}
            </p>
            {series.map((s) => {
              const p = s.points.find((q) => q.x === hoverX);
              return (
                <p key={s.name} className="flex items-center gap-2 tabular-nums">
                  <span className="inline-block h-2 w-2 rounded-full" style={{ background: `var(--viz-s${s.slot})` }} />
                  <span className="text-slate-500 dark:text-slate-400">{s.name}</span>
                  <span className="ml-auto pl-3 font-medium">{p ? fmtNum(p.y, digits) : '—'}</span>
                </p>
              );
            })}
          </div>
        )}
      </div>
      <details className="mt-1 text-xs">
        <summary className="cursor-pointer text-slate-500">Table view</summary>
        <div className="max-h-48 overflow-auto">
          <table className="mt-1 w-full tabular-nums">
            <thead>
              <tr className="text-left text-slate-500">
                <th className="pr-3 font-medium">{xLabel}</th>
                {series.map((s) => (
                  <th key={s.name} className="pr-3 font-medium">
                    {s.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[...new Set(xs)].map((x) => (
                <tr key={x}>
                  <td className="pr-3">{x}</td>
                  {series.map((s) => {
                    const p = s.points.find((q) => q.x === x);
                    return (
                      <td key={s.name} className="pr-3">
                        {p ? fmtNum(p.y, digits) : '—'}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

/** Ranked horizontal bars for one measure in [0, 1] (single series: no legend). */
export function BarList({ title, rows, valueLabel }: { title: string; rows: { label: string; value: number; hint?: string }[]; valueLabel: string }) {
  const [hover, setHover] = useState<string | null>(null);
  return (
    <figure className="viz-root">
      <figcaption className="mb-2 text-sm font-medium">{title}</figcaption>
      <ul className="space-y-1" aria-label={title}>
        {rows.map((r) => (
          <li key={r.label} className="grid grid-cols-[7rem_1fr_3rem] items-center gap-2 text-xs" onMouseEnter={() => setHover(r.label)} onMouseLeave={() => setHover(null)} title={`${r.label}: ${valueLabel} ${r.value.toFixed(3)}${r.hint ? ` · ${r.hint}` : ''}`}>
            <span className="truncate font-mono" style={{ color: 'var(--viz-ink)' }}>
              {r.label}
            </span>
            <span className="relative h-3">
              <span className="absolute inset-y-0 left-0 rounded-r" style={{ width: `${Math.max(0.5, r.value * 100)}%`, background: 'var(--viz-s1)', opacity: hover && hover !== r.label ? 0.45 : 1 }} />
            </span>
            <span className="text-right tabular-nums" style={{ color: 'var(--viz-ink2)' }}>
              {r.value.toFixed(2)}
            </span>
          </li>
        ))}
      </ul>
    </figure>
  );
}

const RAMP_LIGHT = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'];
const RAMP_DARK = ['#0e3d7e', '#1757ac', '#2370cd', '#257de0', '#519ced', '#84b9f3', '#b6d5f8'];

/** Confusion matrix heatmap; colour = share of the true class (row-normalised), one blue ramp. */
export function ConfusionMatrix({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const [hover, setHover] = useState<{ r: number; c: number } | null>(null);
  const dark = typeof document !== 'undefined' && document.documentElement.classList.contains('dark');
  const ramp = dark ? RAMP_DARK : RAMP_LIGHT;
  // keep only classes that appear (as truth or prediction)
  const keep = labels.map((_, i) => i).filter((i) => matrix[i].some((v) => v > 0) || matrix.some((row) => row[i] > 0));
  const small = keep.length <= 12;
  const cell = keep.length <= 12 ? 36 : keep.length <= 20 ? 24 : 18;
  const rowSum = (i: number) => matrix[i].reduce((a, b) => a + b, 0);
  const colorFor = (v: number, total: number) => {
    if (!v || !total) return 'transparent';
    const share = v / total;
    return ramp[Math.min(ramp.length - 1, Math.floor(share * ramp.length))];
  };
  const inkFor = (v: number, total: number) => {
    const idx = total ? Math.min(ramp.length - 1, Math.floor((v / total) * ramp.length)) : 0;
    return dark ? (idx >= 4 ? '#0b0b0b' : '#efefef') : idx >= 3 ? '#ffffff' : '#191919';
  };
  if (!keep.length) return <p className="text-sm text-slate-500">No test predictions.</p>;
  return (
    <figure className="viz-root">
      <figcaption className="mb-2 text-sm font-medium">Confusion matrix (test split) — rows: true sign, columns: predicted</figcaption>
      <div className="relative overflow-x-auto">
        <table className="border-separate" style={{ borderSpacing: 2 }}>
          <thead>
            <tr>
              <th />
              {keep.map((c) => (
                <th key={c} className="align-bottom" style={{ height: 72 }}>
                  <span className="inline-block origin-bottom-left -rotate-60 translate-x-3 whitespace-nowrap font-mono text-[10px] font-normal" style={{ color: hover?.c === c ? 'var(--viz-ink)' : 'var(--viz-ink2)' }}>
                    {labels[c]}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {keep.map((r) => (
              <tr key={r}>
                <th className="pr-2 text-right font-mono text-[10px] font-normal" style={{ color: hover?.r === r ? 'var(--viz-ink)' : 'var(--viz-ink2)' }}>
                  {labels[r]}
                </th>
                {keep.map((c) => {
                  const v = matrix[r][c];
                  const total = rowSum(r);
                  return (
                    <td
                      key={c}
                      onMouseEnter={() => setHover({ r, c })}
                      onMouseLeave={() => setHover(null)}
                      title={`true ${labels[r]} → predicted ${labels[c]}: ${v} of ${total}${total ? ` (${((v / total) * 100).toFixed(0)}%)` : ''}`}
                      className={cx('rounded text-center text-[10px] tabular-nums', r === c && 'ring-1 ring-inset ring-black/10 dark:ring-white/20')}
                      style={{ width: cell, height: cell, minWidth: cell, background: colorFor(v, total) === 'transparent' ? 'var(--viz-grid)' : colorFor(v, total), color: inkFor(v, total), opacity: v ? 1 : 0.35 }}
                    >
                      {small && v ? v : ''}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-slate-500">
        Darker = larger share of that true sign. {small ? 'Numbers are sample counts.' : 'Hover a cell for counts.'} Diagonal = correct.
      </p>
    </figure>
  );
}
