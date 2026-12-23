import { ArrowRight, CheckCircle2, Cpu, Link2, Plus, ScanLine, Server, XCircle } from 'lucide-react';
import { useEffect, useState, type FormEvent } from 'react';
import { Link, useNavigate } from 'react-router';
import { Alert, Badge, Button, Card, Field, PageHeader } from '../components/ui';
import { useAuth } from '../contexts/AuthContext';
import { api, type CallSummary, type Health, type Room } from '../services/api';

/** Accepts a bare code ("abc-defg-hij") or a pasted meeting link. */
export function parseRoomInput(input: string): string | null {
  const m = input.trim().toLowerCase().match(/([a-z]{3}-[a-z]{4}-[a-z]{3})/);
  return m ? m[1] : null;
}

export default function Dashboard() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [title, setTitle] = useState('');
  const [code, setCode] = useState('');
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [recent, setRecent] = useState<CallSummary[]>([]);
  const [llm, setLlm] = useState<{ llm_configured: boolean; llm_available: boolean; llm_model: string | null } | null>(null);

  useEffect(() => {
    api.get<Health>('/api/health').then(setHealth).catch(() => setHealthError(true));
    api.get<CallSummary[]>('/api/calls?limit=5').then(setRecent).catch(() => undefined);
    api.get<typeof llm>('/api/translate/status').then(setLlm).catch(() => undefined);
  }, []);

  const create = async () => {
    setCreating(true);
    setError(null);
    try {
      const room = await api.post<Room>('/api/rooms', { title: title.trim() || null });
      navigate(`/call/${room.id}`);
    } catch (e) {
      setError((e as Error).message);
      setCreating(false);
    }
  };

  const joinRoom = (e: FormEvent) => {
    e.preventDefault();
    const id = parseRoomInput(code);
    if (!id) {
      setError('Enter a meeting code like abc-defg-hij or paste the invite link.');
      return;
    }
    navigate(`/call/${id}`);
  };

  const nav = navigator as Navigator & { deviceMemory?: number };
  const secure = window.isSecureContext;

  return (
    <div className="space-y-6">
      <PageHeader title={`Welcome, ${user?.display_name ?? ''}`} subtitle="Start a meeting, join one, or test sign recognition on your camera." />
      {error && <Alert tone="red">{error}</Alert>}
      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="New meeting" subtitle="Creates a private room for two people. Share the link with the other participant.">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <Field label="Title (optional)" className="flex-1" maxLength={80} value={title} onChange={(e) => setTitle(e.target.value)} placeholder="e.g. Doctor appointment" />
            <Button icon={<Plus className="h-4 w-4" />} loading={creating} onClick={() => void create()}>
              Create meeting
            </Button>
          </div>
        </Card>
        <Card title="Join a meeting" subtitle="Paste the invite link or type the meeting code.">
          <form onSubmit={joinRoom} className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <Field label="Meeting code or link" className="flex-1" value={code} onChange={(e) => setCode(e.target.value)} placeholder="abc-defg-hij" />
            <Button type="submit" variant="secondary" icon={<Link2 className="h-4 w-4" />}>
              Join
            </Button>
          </form>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="System status" actions={<Server className="h-4 w-4 text-slate-400" aria-hidden />}>
          <ul className="space-y-2 text-sm">
            <StatusRow ok={!healthError && health?.status === 'ok'} label="Backend API" detail={healthError ? 'unreachable' : health ? `v${health.version}` : '…'} />
            <StatusRow ok={!healthError && health?.database === 'ok'} label="Database" detail={health?.database ?? '…'} />
            <StatusRow ok={Boolean(health?.active_model)} label="Sign model" detail={health?.active_model ?? 'none trained yet'} warn />
            <StatusRow ok={Boolean(llm?.llm_available)} label="LLM refinement (optional)" detail={llm?.llm_configured ? (llm.llm_available ? llm.llm_model ?? '' : 'configured, not reachable') : 'not configured — rules only'} warn />
          </ul>
        </Card>
        <Card title="This device" actions={<Cpu className="h-4 w-4 text-slate-400" aria-hidden />}>
          <ul className="space-y-2 text-sm">
            <li className="flex justify-between">
              <span className="text-slate-500">CPU threads</span>
              <span>{navigator.hardwareConcurrency || 'unknown'}</span>
            </li>
            <li className="flex justify-between">
              <span className="text-slate-500">Memory (approx.)</span>
              <span>{nav.deviceMemory ? `${nav.deviceMemory} GB` : 'not reported'}</span>
            </li>
            <li className="flex justify-between">
              <span className="text-slate-500">Secure context (camera)</span>
              <span>{secure ? 'yes' : 'no — use HTTPS or localhost'}</span>
            </li>
            <li className="flex justify-between">
              <span className="text-slate-500">Speech synthesis</span>
              <span>{'speechSynthesis' in window ? 'available' : 'unavailable'}</span>
            </li>
          </ul>
          <Link to="/studio" className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-brand-600">
            <ScanLine className="h-4 w-4" /> Test recognition in the Studio
          </Link>
        </Card>
        <Card title="Recent calls" actions={<Link to="/history" className="text-xs font-medium text-brand-600">All</Link>}>
          {recent.length === 0 ? (
            <p className="text-sm text-slate-500">No calls yet.</p>
          ) : (
            <ul className="divide-y divide-slate-100 text-sm dark:divide-slate-800">
              {recent.map((c) => (
                <li key={c.id}>
                  <Link to={`/history/${c.id}`} className="flex items-center justify-between py-2 hover:text-brand-600">
                    <span>
                      {c.peer_name ?? 'No one joined'}
                      <span className="block text-xs text-slate-500">{new Date(c.started_at).toLocaleString()}</span>
                    </span>
                    <span className="flex items-center gap-2">
                      <Badge>{c.role}</Badge>
                      <ArrowRight className="h-4 w-4" />
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  );
}

function StatusRow({ ok, label, detail, warn }: { ok: boolean; label: string; detail: string; warn?: boolean }) {
  return (
    <li className="flex items-start justify-between gap-3">
      <span className="inline-flex items-center gap-2">
        {ok ? <CheckCircle2 className="h-4 w-4 text-emerald-600" aria-label="ok" /> : <XCircle className={warn ? 'h-4 w-4 text-amber-500' : 'h-4 w-4 text-red-600'} aria-label={warn ? 'not available' : 'error'} />}
        {label}
      </span>
      <span className="truncate text-right text-xs text-slate-500">{detail}</span>
    </li>
  );
}
