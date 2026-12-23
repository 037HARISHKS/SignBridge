import { BarChart3, Cpu } from 'lucide-react';
import { useEffect, useState } from 'react';
import { benchmarkInBrowser, type BrowserBenchmark } from '../ai/benchmark';
import { loadActiveModel } from '../ai/modelLoader';
import type { ModelMetadata } from '../ai/types';
import { BarList, ConfusionMatrix, LineChart } from '../components/charts';
import { Alert, Badge, Button, Card, EmptyState, PageHeader, Select, Spinner, Stat } from '../components/ui';
import { useAuth } from '../contexts/AuthContext';
import { api, type ModelSummary } from '../services/api';

interface Report {
  num_samples: number;
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  classes_evaluated: number;
  per_class: { label: string; precision: number; recall: number; f1: number; support: number }[];
  confusion_matrix: number[][];
  labels: string[];
  selective?: { threshold: number; coverage: number; selective_accuracy: number; sign_recall: number }[];
}
interface Evaluation {
  labels: string[];
  best_epoch: number;
  val?: Report;
  test?: Report;
  dataset?: { num_samples: number; num_participants: number; split: Record<string, string[]>; split_sizes: Record<string, number> };
}
type HistoryRow = { epoch: number; train_loss: number; train_accuracy: number; val_loss?: number; val_accuracy?: number; val_macro_f1?: number };

const pct = (v: number | undefined) => (v === undefined ? '—' : `${(v * 100).toFixed(1)}%`);

export default function ModelPerformance() {
  const { user } = useAuth();
  const [models, setModels] = useState<ModelSummary[] | null>(null);
  const [version, setVersion] = useState<string>('');
  const [meta, setMeta] = useState<ModelMetadata | null>(null);
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null);
  const [history, setHistory] = useState<HistoryRow[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [bench, setBench] = useState<(BrowserBenchmark & { downloadMs: number }) | null>(null);
  const [benching, setBenching] = useState(false);

  const loadList = () =>
    api
      .get<ModelSummary[]>('/api/models')
      .then((list) => {
        setModels(list);
        setVersion((v) => v || list.find((m) => m.is_active)?.version || list[0]?.version || '');
      })
      .catch((e: Error) => setError(e.message));
  useEffect(() => {
    void loadList();
  }, []);

  useEffect(() => {
    if (!version) return;
    setMeta(null);
    setEvaluation(null);
    setHistory([]);
    const v = encodeURIComponent(version);
    Promise.all([
      api.get<ModelMetadata>(`/api/models/${v}/metadata`),
      api.get<Evaluation>(`/api/models/${v}/files/evaluation.json`),
      api.get<HistoryRow[]>(`/api/models/${v}/files/history.json`).catch(() => [] as HistoryRow[]),
    ])
      .then(([m, e, h]) => {
        setMeta(m);
        setEvaluation(e);
        setHistory(h);
      })
      .catch((e: Error) => setError(e.message));
  }, [version]);

  const activate = async () => {
    try {
      await api.post(`/api/models/${encodeURIComponent(version)}/activate`);
      await loadList();
      setMeta((m) => (m ? { ...m, is_active: true } : m));
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const runBenchmark = async () => {
    setBenching(true);
    setError(null);
    try {
      const loaded = await loadActiveModel();
      if (!loaded) throw new Error('No active model to benchmark');
      const r = await benchmarkInBrowser(loaded.bytes, loaded.meta, 200);
      setBench({ ...r, downloadMs: loaded.downloadMs });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBenching(false);
    }
  };

  if (models && models.length === 0) {
    return (
      <div>
        <PageHeader title="Model performance" />
        <EmptyState icon={<BarChart3 className="h-8 w-8" />} title="No trained model yet">
          <p>Metrics appear here after a real training run — nothing is shown until then.</p>
          <ol className="mt-3 list-decimal space-y-1 text-left">
            <li>Record consented samples in Recognition Studio → Collect data.</li>
            <li>
              Run <code>.venv/bin/python -m ai.scripts.validate_dataset</code>
            </li>
            <li>
              Run <code>.venv/bin/python -m ai.training.train</code>
            </li>
          </ol>
        </EmptyState>
      </div>
    );
  }

  const test = evaluation?.test;
  const isActive = models?.find((m) => m.version === version)?.is_active;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Model performance"
        subtitle="Every number on this page was computed by the training and evaluation scripts on held-out data."
        actions={
          models && (
            <Select label="Model version" value={version} onChange={(e) => setVersion(e.target.value)}>
              {models.map((m) => (
                <option key={m.version} value={m.version}>
                  {m.version}
                  {m.is_active ? ' (active)' : ''}
                  {m.synthetic ? ' [synthetic]' : ''}
                </option>
              ))}
            </Select>
          )
        }
      />
      {error && <Alert tone="red">{error}</Alert>}
      {!meta || !evaluation ? (
        <Spinner />
      ) : (
        <>
          {meta.synthetic && (
            <Alert tone="red" title="Synthetic test model">
              This model was trained on procedurally generated landmark data to test the pipeline. These metrics say nothing about Indian Sign Language recognition.
            </Alert>
          )}
          {(meta.split_warnings ?? []).map((w) => (
            <Alert key={w} tone="amber" title="Evaluation caveat">
              {w}
            </Alert>
          ))}

          <Card
            title={
              <span className="flex flex-wrap items-center gap-2">
                {meta.version} {isActive && <Badge tone="green">active</Badge>}
              </span>
            }
            subtitle={`Trained ${new Date(meta.created_at).toLocaleString()} · split: ${meta.split_strategy}`}
            actions={
              !isActive && user?.is_admin ? (
                <Button size="sm" variant="secondary" onClick={() => void activate()}>
                  Make active
                </Button>
              ) : undefined
            }
          >
            <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
              <Stat label="Test accuracy" value={pct(test?.accuracy)} hint={test ? `${test.num_samples} samples` : 'no test split'} />
              <Stat label="Macro precision" value={pct(test?.macro_precision)} />
              <Stat label="Macro recall" value={pct(test?.macro_recall)} />
              <Stat label="Macro F1" value={pct(test?.macro_f1)} hint={test ? `${test.classes_evaluated} classes` : undefined} />
              <Stat label="Classes" value={meta.labels.length} hint={meta.background_label ? 'incl. _background' : 'no background class'} />
            </div>
            <dl className="mt-4 grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2 lg:grid-cols-3">
              {[
                ['Architecture', `GRU hidden ${String(meta.architecture?.hidden ?? '?')}, ${String(meta.architecture?.layers ?? '?')} layer(s)`],
                ['Parameters', meta.parameters?.toLocaleString() ?? '—'],
                ['ONNX size', meta.onnx_bytes ? `${(meta.onnx_bytes / 1024).toFixed(1)} KiB` : '—'],
                ['Input', `${meta.sequence_length} frames × ${meta.feature_dim} features (${meta.window_seconds}s window)`],
                ['Recommended threshold', `${(meta.recommended_threshold * 100).toFixed(0)}% (margin ${(meta.recommended_margin * 100).toFixed(0)}%)`],
                ['CPU latency (training machine, ORT Python)', meta.python_ort_cpu_latency_ms ? `p50 ${meta.python_ort_cpu_latency_ms.p50_ms.toFixed(3)} ms` : '—'],
                ['Dataset', evaluation.dataset ? `${evaluation.dataset.num_samples} samples, ${evaluation.dataset.num_participants} participants` : '—'],
                ['Split sizes', evaluation.dataset ? Object.entries(evaluation.dataset.split_sizes).map(([k, v]) => `${k} ${v}`).join(' · ') : '—'],
                ['Best epoch', String(evaluation.best_epoch)],
              ].map(([k, v]) => (
                <div key={k} className="flex justify-between gap-3 border-b border-slate-100 py-1 dark:border-slate-800">
                  <dt className="text-slate-500 dark:text-slate-400">{k}</dt>
                  <dd className="text-right font-medium">{v}</dd>
                </div>
              ))}
            </dl>
            {evaluation.dataset && (
              <p className="mt-3 text-xs text-slate-500">
                Participants — train: {evaluation.dataset.split.train?.join(', ')} · val: {evaluation.dataset.split.val?.join(', ')} · test: {evaluation.dataset.split.test?.join(', ')}
              </p>
            )}
          </Card>

          <Card title="Browser runtime" subtitle="Measured now, in this browser, with the same worker used during calls." actions={<Cpu className="h-4 w-4 text-slate-400" aria-hidden />}>
            {isActive ? (
              <>
                <Button size="sm" variant="secondary" loading={benching} onClick={() => void runBenchmark()}>
                  Run benchmark (200 inferences)
                </Button>
                {bench && (
                  <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-5">
                    <Stat label="Download" value={`${bench.downloadMs.toFixed(0)} ms`} />
                    <Stat label="Session load" value={`${bench.loadMs.toFixed(0)} ms`} />
                    <Stat label="Mean inference" value={`${bench.meanMs.toFixed(3)} ms`} />
                    <Stat label="p50" value={`${bench.p50Ms.toFixed(3)} ms`} />
                    <Stat label="p95" value={`${bench.p95Ms.toFixed(3)} ms`} />
                  </div>
                )}
              </>
            ) : (
              <p className="text-sm text-slate-500">Benchmarking runs on the active model.</p>
            )}
          </Card>

          {history.length > 0 && (
            <div className="grid gap-6 lg:grid-cols-2">
              <Card>
                <LineChart
                  title="Loss per epoch"
                  xLabel="Epoch"
                  series={[
                    { name: 'Train loss', slot: 1, points: history.map((h) => ({ x: h.epoch, y: h.train_loss })) },
                    ...(history[0].val_loss !== undefined ? [{ name: 'Val loss', slot: 2 as const, points: history.map((h) => ({ x: h.epoch, y: h.val_loss! })) }] : []),
                  ]}
                />
              </Card>
              <Card>
                <LineChart
                  title="Accuracy and macro F1 per epoch"
                  xLabel="Epoch"
                  yDomain={[0, 1]}
                  series={[
                    { name: 'Train acc', slot: 1, points: history.map((h) => ({ x: h.epoch, y: h.train_accuracy })) },
                    ...(history[0].val_accuracy !== undefined
                      ? [
                          { name: 'Val acc', slot: 2 as const, points: history.map((h) => ({ x: h.epoch, y: h.val_accuracy! })) },
                          { name: 'Val F1', slot: 3 as const, points: history.map((h) => ({ x: h.epoch, y: h.val_macro_f1! })) },
                        ]
                      : []),
                  ]}
                />
              </Card>
            </div>
          )}

          {test && (
            <>
              <div className="grid gap-6 lg:grid-cols-2">
                <Card>
                  <BarList title="F1 per sign (test split)" valueLabel="F1" rows={test.per_class.filter((r) => r.support > 0).sort((a, b) => b.f1 - a.f1).map((r) => ({ label: r.label, value: r.f1, hint: `support ${r.support}` }))} />
                </Card>
                <Card>
                  <ConfusionMatrix labels={test.labels} matrix={test.confusion_matrix} />
                </Card>
              </div>
              <Card title="Per-sign metrics (test split)">
                <div className="overflow-x-auto">
                  <table className="w-full text-sm tabular-nums">
                    <thead className="text-left text-xs text-slate-500">
                      <tr>
                        <th className="py-1.5 pr-4 font-medium">Sign</th>
                        <th className="py-1.5 pr-4 font-medium">Precision</th>
                        <th className="py-1.5 pr-4 font-medium">Recall</th>
                        <th className="py-1.5 pr-4 font-medium">F1</th>
                        <th className="py-1.5 font-medium">Support</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                      {test.per_class.map((r) => (
                        <tr key={r.label} className={r.support === 0 ? 'text-slate-400' : ''}>
                          <td className="py-1.5 pr-4 font-mono">{r.label}</td>
                          <td className="py-1.5 pr-4">{r.support ? r.precision.toFixed(3) : '—'}</td>
                          <td className="py-1.5 pr-4">{r.support ? r.recall.toFixed(3) : '—'}</td>
                          <td className="py-1.5 pr-4">{r.support ? r.f1.toFixed(3) : '—'}</td>
                          <td className="py-1.5">{r.support}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          )}

          {(evaluation.val?.selective || test?.selective) && (
            <Card title="Unknown-sign rejection" subtitle="Predictions below the confidence threshold are shown as “unknown sign”. Higher thresholds reject more but are right more often.">
              <div className="overflow-x-auto">
                <table className="w-full text-sm tabular-nums">
                  <thead className="text-left text-xs text-slate-500">
                    <tr>
                      <th className="py-1.5 pr-4 font-medium">Threshold</th>
                      {evaluation.val?.selective && (
                        <>
                          <th className="py-1.5 pr-4 font-medium">Val coverage</th>
                          <th className="py-1.5 pr-4 font-medium">Val accuracy (accepted)</th>
                        </>
                      )}
                      {test?.selective && (
                        <>
                          <th className="py-1.5 pr-4 font-medium">Test coverage</th>
                          <th className="py-1.5 pr-4 font-medium">Test accuracy (accepted)</th>
                        </>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {(evaluation.val?.selective ?? test!.selective!).map((row, i) => (
                      <tr key={row.threshold} className={Math.abs(row.threshold - meta.recommended_threshold) < 1e-9 ? 'bg-brand-50 font-medium dark:bg-brand-900/30' : ''}>
                        <td className="py-1.5 pr-4">
                          {(row.threshold * 100).toFixed(0)}%{Math.abs(row.threshold - meta.recommended_threshold) < 1e-9 && ' (recommended)'}
                        </td>
                        {evaluation.val?.selective && (
                          <>
                            <td className="py-1.5 pr-4">{pct(evaluation.val.selective[i]?.coverage)}</td>
                            <td className="py-1.5 pr-4">{pct(evaluation.val.selective[i]?.selective_accuracy)}</td>
                          </>
                        )}
                        {test?.selective && (
                          <>
                            <td className="py-1.5 pr-4">{pct(test.selective[i]?.coverage)}</td>
                            <td className="py-1.5 pr-4">{pct(test.selective[i]?.selective_accuracy)}</td>
                          </>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
