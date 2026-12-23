import { ArrowLeft, History as HistoryIcon, Trash2 } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router';
import { Alert, Badge, Button, Card, EmptyState, PageHeader, Spinner, Stat } from '../components/ui';
import { usePreferences } from '../contexts/PreferencesContext';
import { api, type CallSummary, type CaptionRecord } from '../services/api';

const dur = (s?: number) => (s === undefined ? '—' : `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`);
const num = (v: number | undefined, d = 1, u = '') => (v === undefined ? '—' : `${v.toFixed(d)}${u}`);

export default function History() {
  const { callId } = useParams();
  return callId ? <CallDetail id={Number(callId)} /> : <CallList />;
}

function CallList() {
  const { prefs } = usePreferences();
  const [calls, setCalls] = useState<CallSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => {
    api.get<CallSummary[]>('/api/calls?limit=200').then(setCalls).catch((e: Error) => setError(e.message));
  }, []);
  useEffect(load, [load]);

  const deleteAll = async () => {
    if (!confirm('Delete your entire call history, including saved captions?')) return;
    await api.del('/api/calls');
    load();
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Call history"
        subtitle={prefs.save_captions ? 'Caption history is ON — captions from your calls are saved.' : 'Caption history is OFF — only call times and performance stats are kept.'}
        actions={
          calls && calls.length > 0 ? (
            <Button variant="danger" size="sm" icon={<Trash2 className="h-4 w-4" />} onClick={() => void deleteAll()}>
              Delete all
            </Button>
          ) : undefined
        }
      />
      {error && <Alert tone="red">{error}</Alert>}
      {!calls ? (
        <Spinner />
      ) : calls.length === 0 ? (
        <EmptyState icon={<HistoryIcon className="h-8 w-8" />} title="No calls yet">
          Calls you join appear here with their measured performance.
        </EmptyState>
      ) : (
        <Card>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-slate-500">
                <tr>
                  <th className="py-2 pr-4 font-medium">Started</th>
                  <th className="py-2 pr-4 font-medium">With</th>
                  <th className="py-2 pr-4 font-medium">Role</th>
                  <th className="py-2 pr-4 font-medium">Duration</th>
                  <th className="py-2 pr-4 font-medium">Captions sent / received</th>
                  <th className="py-2 pr-4 font-medium">Avg inference</th>
                  <th className="py-2 font-medium">Saved captions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {calls.map((c) => (
                  <tr key={c.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                    <td className="py-2 pr-4">
                      <Link to={`/history/${c.id}`} className="font-medium text-brand-600">
                        {new Date(c.started_at).toLocaleString()}
                      </Link>
                    </td>
                    <td className="py-2 pr-4">{c.peer_name ?? '—'}</td>
                    <td className="py-2 pr-4">
                      <Badge>{c.role}</Badge>
                    </td>
                    <td className="py-2 pr-4 tabular-nums">{c.ended_at ? dur(c.stats.duration_seconds) : <Badge tone="amber">not ended</Badge>}</td>
                    <td className="py-2 pr-4 tabular-nums">
                      {c.stats.captions_sent ?? 0} / {c.stats.captions_received ?? 0}
                    </td>
                    <td className="py-2 pr-4 tabular-nums">{num(c.stats.avg_inference_ms, 2, ' ms')}</td>
                    <td className="py-2 tabular-nums">{c.caption_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}

function CallDetail({ id }: { id: number }) {
  const navigate = useNavigate();
  const [call, setCall] = useState<(CallSummary & { captions: CaptionRecord[] }) | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.get<CallSummary & { captions: CaptionRecord[] }>(`/api/calls/${id}`).then(setCall).catch((e: Error) => setError(e.message));
  }, [id]);

  const remove = async () => {
    if (!confirm('Delete this call and its captions?')) return;
    await api.del(`/api/calls/${id}`);
    navigate('/history');
  };

  if (error) return <Alert tone="red">{error}</Alert>;
  if (!call) return <Spinner />;
  const s = call.stats;
  return (
    <div className="space-y-6">
      <Link to="/history" className="inline-flex items-center gap-1 text-sm text-slate-500 hover:text-slate-900 dark:hover:text-white">
        <ArrowLeft className="h-4 w-4" /> Call history
      </Link>
      <PageHeader
        title={`Call with ${call.peer_name ?? 'no one'}`}
        subtitle={`${new Date(call.started_at).toLocaleString()} · meeting ${call.room_id} · ${call.role}`}
        actions={
          <Button variant="danger" size="sm" icon={<Trash2 className="h-4 w-4" />} onClick={() => void remove()}>
            Delete
          </Button>
        }
      />
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Duration" value={dur(s.duration_seconds)} />
        <Stat label="Captions sent" value={s.captions_sent ?? 0} />
        <Stat label="Captions received" value={s.captions_received ?? 0} />
        <Stat label="Signs recognised" value={s.signs_recognized ?? 0} />
        <Stat label="Avg recognition FPS" value={num(s.avg_recognition_fps)} />
        <Stat label="Avg landmarks" value={num(s.avg_landmark_ms, 1, ' ms')} />
        <Stat label="Avg inference" value={num(s.avg_inference_ms, 2, ' ms')} />
        <Stat label="Caption round trip" value={num(s.avg_caption_rtt_ms, 0, ' ms')} hint={s.connection ? `route: ${s.connection}` : undefined} />
      </div>
      <Card title="Captions" subtitle={s.model_version ? `Model ${s.model_version}` : undefined}>
        {call.captions.length === 0 ? (
          <p className="text-sm text-slate-500">No captions were saved for this call (caption history was off, or none were exchanged).</p>
        ) : (
          <ol className="space-y-2">
            {call.captions.map((c) => (
              <li key={c.id} className={c.direction === 'sent' ? 'ml-8 rounded-xl bg-brand-50 p-3 dark:bg-brand-900/30' : 'mr-8 rounded-xl bg-slate-100 p-3 dark:bg-slate-800'}>
                <p className="text-xs text-slate-500">
                  {c.direction === 'sent' ? 'You' : call.peer_name ?? 'Peer'} · {c.source} · {new Date(c.created_at).toLocaleTimeString()}
                </p>
                <p>{c.text}</p>
                {c.glosses.length > 0 && <p className="font-mono text-xs text-slate-500">{c.glosses.join(' · ')}</p>}
              </li>
            ))}
          </ol>
        )}
      </Card>
    </div>
  );
}
