import { ExternalLink, Search } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { Alert, Badge, Card, PageHeader, Spinner } from '../components/ui';
import { api, type VocabSign } from '../services/api';

const TARGET = 5;

export default function Vocabulary() {
  const [data, setData] = useState<{ signs: VocabSign[]; notes: string; active_model: string | null } | null>(null);
  const [q, setQ] = useState('');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.get<typeof data>('/api/vocabulary').then(setData).catch((e: Error) => setError(e.message));
  }, []);

  const groups = useMemo(() => {
    const signs = (data?.signs ?? []).filter((s) => !q || s.gloss.toLowerCase().includes(q.toLowerCase()) || s.english.toLowerCase().includes(q.toLowerCase()));
    const out = new Map<string, VocabSign[]>();
    for (const s of signs) out.set(s.category, [...(out.get(s.category) ?? []), s]);
    return [...out.entries()];
  }, [data, q]);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Vocabulary explorer"
        subtitle="The isolated ISL signs this system is designed for, with how much training data exists for each."
        actions={
          <label className="relative block">
            <span className="sr-only">Search signs</span>
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search…" className="h-9 rounded-lg bg-white pl-9 pr-3 text-sm ring-1 ring-slate-300 dark:bg-slate-900 dark:ring-slate-700" />
          </label>
        }
      />
      {error && <Alert tone="red">{error}</Alert>}
      {data && (
        <Alert tone="brand">
          This page lists glosses (labels) only — it does not teach the signs. Use the{' '}
          <a className="inline-flex items-center gap-0.5 font-medium underline" href="https://islrtc.nic.in/" target="_blank" rel="noreferrer noopener">
            ISLRTC dictionary <ExternalLink className="h-3 w-3" />
          </a>{' '}
          or a fluent signer as the reference. Active model: <strong>{data.active_model ?? 'none'}</strong>.
        </Alert>
      )}
      {!data ? (
        <Spinner />
      ) : (
        groups.map(([cat, signs]) => (
          <Card key={cat} title={cat}>
            <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
              {signs.map((s) => (
                <li key={s.gloss} className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/60">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <p className="font-mono font-semibold">{s.gloss}</p>
                      <p className="text-sm text-slate-500 dark:text-slate-400">{s.english || s.description}</p>
                    </div>
                    {s.in_active_model ? <Badge tone="green">in model</Badge> : <Badge>not trained</Badge>}
                  </div>
                  <div className="mt-3">
                    <div className="mb-1 flex justify-between text-xs text-slate-500">
                      <span>
                        {s.samples} samples · {s.participants} participant{s.participants === 1 ? '' : 's'}
                      </span>
                      <span>{s.pos}</span>
                    </div>
                    <div className="h-1.5 rounded-full bg-slate-200 dark:bg-slate-700" title={`${s.samples} of ${TARGET * 3} samples (target: ${TARGET} reps × 3 participants)`}>
                      <div className="h-1.5 rounded-full bg-brand-500" style={{ width: `${Math.min(100, (s.samples / (TARGET * 3)) * 100)}%` }} />
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          </Card>
        ))
      )}
    </div>
  );
}
