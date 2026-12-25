import {
  Activity, Captions, Check, Copy, Hand, Loader2, Mic, MicOff, MonitorUp, Pencil, PhoneOff, Send, Users, Video, VideoOff, Volume2, VolumeX, X,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { Link, useNavigate, useParams } from 'react-router';
import { Logo } from '../components/Layout';
import { ConfidenceMeter, DecoderStatus, GlossChips, ModelBadge, RecognitionMetrics, TopPredictions, VideoView } from '../components/recognition';
import { Alert, Badge, Button, Spinner, Stat, Toggle, cx } from '../components/ui';
import { useAuth } from '../contexts/AuthContext';
import { usePreferences } from '../contexts/PreferencesContext';
import { useCall } from '../hooks/useCall';
import { useSignRecognition, type SentenceResult } from '../hooks/useSignRecognition';
import { ApiError, api, type CallStats, type Room } from '../services/api';
import { SpeechManager } from '../utils/speech';
import { newCaptionId } from '../webrtc/captionProtocol';
import { getLocalMedia, getScreen, stopStream, type LocalMedia } from '../webrtc/media';

type Panel = 'captions' | 'recognition' | 'stats';

export default function CallRoom() {
  const { roomId = '' } = useParams();
  const navigate = useNavigate();
  const { user } = useAuth();
  const { prefs, update } = usePreferences();
  const [room, setRoom] = useState<Room | null>(null);
  const [roomError, setRoomError] = useState<string | null>(null);
  const [media, setMedia] = useState<LocalMedia | null>(null);
  const [micOn, setMicOn] = useState(true);
  const [camOn, setCamOn] = useState(true);
  const [aiOn, setAiOn] = useState(prefs.ai_enabled);
  const [screen, setScreen] = useState<MediaStream | null>(null);
  const [panel, setPanel] = useState<Panel>('captions');
  const [panelOpen, setPanelOpen] = useState(true);
  const [pending, setPending] = useState<SentenceResult | null>(null);
  const [pendingText, setPendingText] = useState('');
  const [typed, setTyped] = useState('');
  const [editing, setEditing] = useState<{ id: string; text: string; glosses: string[] } | null>(null);
  const [copied, setCopied] = useState(false);
  const [summary, setSummary] = useState<CallStats | null>(null);
  const [lastTranslateMs, setLastTranslateMs] = useState<number | null>(null);
  // Per-device choice: a signer may not need a microphone, and a broken audio
  // device can block camera access in some browsers.
  const [useMic, setUseMic] = useState(() => localStorage.getItem('sb-use-mic') !== '0');

  const localVideoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const partialId = useRef<string | null>(null);

  const speech = useMemo(() => new SpeechManager({ enabled: prefs.speech_enabled, voiceName: prefs.speech_voice, lang: prefs.speech_lang, rate: prefs.speech_rate }), []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    speech.options = { enabled: prefs.speech_enabled, voiceName: prefs.speech_voice, lang: prefs.speech_lang, rate: prefs.speech_rate };
    if (!prefs.speech_enabled) speech.cancel();
  }, [speech, prefs.speech_enabled, prefs.speech_voice, prefs.speech_lang, prefs.speech_rate]);

  const call = useCall({
    roomId,
    localStream: media?.stream ?? null,
    saveCaptions: prefs.save_captions,
    onReceivedFinal: (msg) => speech.speak(msg.id, msg.text),
  });
  const inCall = !['idle', 'ended', 'error'].includes(call.phase);

  const sendSentence = useCallback(
    (s: SentenceResult, text = s.text) => {
      call.sendCaption({ id: s.id, text, glosses: s.glosses, confidence: s.confidence, source: 'sign', status: 'final' });
    },
    [call],
  );

  const recognition = useSignRecognition({
    videoRef: localVideoRef,
    canvasRef,
    enabled: inCall && aiOn && camOn && Boolean(media?.hasVideo),
    onGlossesChange: (glosses) => {
      if (!glosses.length) return;
      partialId.current ??= newCaptionId();
      call.sendCaption({ id: partialId.current, status: 'partial', text: glosses.map((g) => g.gloss).join(' '), glosses: glosses.map((g) => g.gloss), source: 'sign' });
    },
    onSentence: (s) => {
      const withId = { ...s, id: partialId.current ?? s.id };
      partialId.current = null;
      setLastTranslateMs(s.translateMs);
      if (!s.text) return;
      if (prefs.auto_send_captions) sendSentence(withId);
      else {
        setPending(withId);
        setPendingText(withId.text);
      }
    },
  });

  // Room info + camera preview (lobby).
  useEffect(() => {
    api
      .get<Room>(`/api/rooms/${roomId}`)
      .then(setRoom)
      .catch((e: ApiError) => setRoomError(e.status === 410 ? 'This meeting has ended or expired.' : e.status === 404 ? 'Meeting not found. Check the code or link.' : e.message));
    let stream: MediaStream | null = null;
    let cancelled = false;
    setMedia(null);
    getLocalMedia(undefined, useMic).then((m) => {
      if (cancelled) {
        stopStream(m.stream);
        return;
      }
      stream = m.stream;
      setMedia(m);
      setCamOn(m.hasVideo);
      setMicOn(m.hasAudio);
    });
    return () => {
      cancelled = true;
      stopStream(stream);
    };
  }, [roomId, useMic]);

  // Stop screen share when leaving.
  useEffect(() => () => stopStream(screen), [screen]);

  // Tell the other side what we really send (a missing camera/mic is not "on").
  useEffect(() => {
    if (!media) return;
    call.setMediaState({ audio: media.hasAudio && micOn, video: media.hasVideo && camOn, ai: aiOn });
  }, [media, micOn, camOn, aiOn, call.setMediaState]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggleMic = useCallback(() => {
    const next = !micOn;
    media?.stream.getAudioTracks().forEach((t) => (t.enabled = next));
    setMicOn(next);
    call.setMediaState({ audio: next });
  }, [micOn, media, call]);

  const toggleCam = useCallback(() => {
    const next = !camOn;
    media?.stream.getVideoTracks().forEach((t) => (t.enabled = next));
    setCamOn(next);
    call.setMediaState({ video: next });
  }, [camOn, media, call]);

  const toggleAi = useCallback(() => {
    setAiOn((v) => {
      call.setMediaState({ ai: !v });
      return !v;
    });
  }, [call]);

  const toggleSpeech = useCallback(() => update({ speech_enabled: !prefs.speech_enabled }), [update, prefs.speech_enabled]);

  const toggleScreen = useCallback(async () => {
    if (screen) {
      stopStream(screen);
      setScreen(null);
      await call.replaceVideoTrack(media?.stream.getVideoTracks()[0] ?? null);
      call.setMediaState({ screen: false });
      return;
    }
    const s = await getScreen();
    if (!s) return;
    const track = s.getVideoTracks()[0];
    const ok = await call.replaceVideoTrack(track);
    if (!ok) {
      stopStream(s);
      return;
    }
    track.onended = () => {
      setScreen(null);
      void call.replaceVideoTrack(media?.stream.getVideoTracks()[0] ?? null);
      call.setMediaState({ screen: false });
    };
    setScreen(s);
    call.setMediaState({ screen: true });
  }, [screen, call, media]);

  const hangUp = useCallback(async () => {
    const avg = recognition.averages();
    const stats = await call.leave({
      avg_recognition_fps: avg.fps ?? undefined,
      avg_inference_ms: avg.inferMs ?? undefined,
      avg_landmark_ms: avg.landmarkMs ?? undefined,
      signs_recognized: avg.signs,
      model_version: recognition.model?.version,
    });
    stopStream(screen);
    stopStream(media?.stream);
    speech.cancel();
    setSummary(stats);
  }, [call, recognition, screen, media, speech]);

  // Keyboard shortcuts (ignored while typing).
  useEffect(() => {
    if (!inCall) return;
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (el.closest('input, textarea, select, [contenteditable]') || e.metaKey || e.ctrlKey || e.altKey) return;
      const k = e.key.toLowerCase();
      if (k === 'm') toggleMic();
      else if (k === 'v') toggleCam();
      else if (k === 'a') toggleAi();
      else if (k === 's') toggleSpeech();
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [inCall, toggleMic, toggleCam, toggleAi, toggleSpeech]);

  const shareLink = `${window.location.origin}/call/${roomId}`;
  const copyLink = async () => {
    try {
      await navigator.clipboard.writeText(shareLink);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      /* clipboard blocked */
    }
  };

  const sendTyped = (e: FormEvent) => {
    e.preventDefault();
    const text = typed.trim();
    if (!text) return;
    call.sendCaption({ text, source: 'typed' });
    setTyped('');
  };

  const clearSentence = () => {
    recognition.clear();
    if (partialId.current) call.sendCaption({ id: partialId.current, status: 'retracted', text: '', source: 'sign' });
    partialId.current = null;
  };

  // ------------------------------------------------------------------ render: errors / summary
  if (roomError) {
    return (
      <CenteredCard>
        <Alert tone="red" title="Cannot open this meeting">
          {roomError}
        </Alert>
        <Link to="/dashboard" className="mt-4 inline-block text-sm font-medium text-brand-600">
          Back to dashboard
        </Link>
      </CenteredCard>
    );
  }

  if (summary) {
    const f = (v: number | undefined, d = 1, u = '') => (v === undefined || v === null ? '—' : `${v.toFixed(d)}${u}`);
    return (
      <CenteredCard wide>
        <h1 className="text-xl font-semibold">Call ended</h1>
        <p className="mt-1 text-sm text-slate-500">These values were measured during your call.</p>
        <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-3">
          <Stat label="Duration" value={`${Math.floor((summary.duration_seconds ?? 0) / 60)}m ${Math.round((summary.duration_seconds ?? 0) % 60)}s`} />
          <Stat label="Captions sent" value={summary.captions_sent ?? 0} />
          <Stat label="Captions received" value={summary.captions_received ?? 0} />
          <Stat label="Signs recognised" value={summary.signs_recognized ?? 0} />
          <Stat label="Avg recognition FPS" value={f(summary.avg_recognition_fps)} />
          <Stat label="Avg inference" value={f(summary.avg_inference_ms, 2, ' ms')} />
          <Stat label="Avg landmarks" value={f(summary.avg_landmark_ms, 1, ' ms')} />
          <Stat label="Caption round trip" value={f(summary.avg_caption_rtt_ms, 0, ' ms')} />
          <Stat label="Connection" value={summary.connection ?? '—'} hint="host / srflx (STUN) / relay (TURN)" />
        </div>
        <div className="mt-6 flex flex-wrap gap-2">
          <Button onClick={() => navigate('/dashboard')}>Back to dashboard</Button>
          {call.callId && (
            <Button variant="secondary" onClick={() => navigate(`/history/${call.callId}`)}>
              View in history
            </Button>
          )}
        </div>
      </CenteredCard>
    );
  }

  // ------------------------------------------------------------------ render: lobby
  if (!inCall) {
    return (
      <div className="min-h-full">
        <header className="mx-auto flex max-w-5xl items-center justify-between px-6 py-5">
          <Link to="/dashboard">
            <Logo />
          </Link>
        </header>
        <main className="mx-auto grid max-w-5xl gap-8 px-6 pb-12 md:grid-cols-[1.4fr_1fr] md:items-center">
          <div className="relative aspect-[4/3] overflow-hidden rounded-2xl bg-slate-900 shadow-lg">
            {media ? (
              <VideoView stream={media.stream} muted mirrored videoRef={localVideoRef} label="Your camera preview" className="object-contain" />
            ) : (
              <div className="grid h-full place-items-center text-slate-400">
                <Spinner label="Starting camera" />
              </div>
            )}
            {media && !camOn && <div className="absolute inset-0 grid place-items-center bg-slate-900 text-slate-400">Camera off</div>}
            <div className="absolute inset-x-0 bottom-4 flex justify-center gap-3">
              <RoundButton on={micOn} onClick={toggleMic} labelOn="Mute microphone" labelOff="Unmute microphone" iconOn={<Mic />} iconOff={<MicOff />} disabled={!media?.hasAudio} />
              <RoundButton on={camOn} onClick={toggleCam} labelOn="Turn camera off" labelOff="Turn camera on" iconOn={<Video />} iconOff={<VideoOff />} disabled={!media?.hasVideo} />
            </div>
          </div>
          <div>
            <h1 className="text-2xl font-semibold">{room?.title || 'Ready to join?'}</h1>
            <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
              Meeting code <span className="font-mono font-medium text-slate-700 dark:text-slate-200">{roomId}</span>
              {room?.host_name && <> · hosted by {room.host_name}</>}
            </p>
            {media?.error && (
              <div className="mt-4">
                <Alert tone="amber" title="Media device problem">
                  {media.error}
                </Alert>
              </div>
            )}
            {call.error && (
              <div className="mt-4">
                <Alert tone="red">{call.error}</Alert>
              </div>
            )}
            <div className="mt-6 space-y-1 rounded-xl bg-white p-4 ring-1 ring-slate-200 dark:bg-slate-900 dark:ring-slate-800">
              <Toggle label="Sign recognition" description="Runs on this device; video is never uploaded." checked={aiOn} onChange={setAiOn} />
              <Toggle
                label="Use microphone"
                description="Turn off if you only sign and type."
                checked={useMic}
                onChange={(v) => {
                  localStorage.setItem('sb-use-mic', v ? '1' : '0');
                  setUseMic(v);
                }}
              />
              <Toggle label="Read incoming captions aloud" checked={prefs.speech_enabled} onChange={(v) => update({ speech_enabled: v })} disabled={!speech.supported} />
            </div>
            <div className="mt-6 flex flex-wrap gap-2">
              <Button size="lg" onClick={() => void call.start()} loading={call.phase === 'joining'} disabled={!media || !room}>
                Join now
              </Button>
              <Button size="lg" variant="secondary" icon={copied ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />} onClick={copyLink}>
                {copied ? 'Link copied' : 'Copy invite link'}
              </Button>
            </div>
            <p className="mt-3 text-xs text-slate-500">Signed in as {user?.display_name}. Each meeting supports two participants.</p>
          </div>
        </main>
      </div>
    );
  }

  // ------------------------------------------------------------------ render: in call
  const threshold = prefs.confidence_threshold ?? recognition.model?.recommended_threshold ?? 0.7;
  const received = call.transcript.filter((t) => t.direction === 'received').slice(-2);
  const lastSent = [...call.transcript].reverse().find((t) => t.direction === 'sent' && t.source === 'sign');
  const fontScale = prefs.caption_font_scale;
  const ps = call.peerStats;

  return (
    <div className="flex h-screen flex-col bg-slate-950 text-slate-100">
      <header className="flex items-center justify-between gap-3 border-b border-slate-800 px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-3">
          <Logo compact />
          <div className="min-w-0">
            <p className="truncate text-sm font-medium">{room?.title || 'Meeting'}</p>
            <p className="font-mono text-xs text-slate-400">{roomId}</p>
          </div>
        </div>
        <div className="flex flex-wrap items-center justify-end gap-1.5">
          <PhaseBadge phase={call.phase} />
          {call.dataChannelOpen && <Badge tone="green">captions P2P</Badge>}
          {aiOn && <ModelBadge model={recognition.model} modelError={recognition.modelError} />}
          <button type="button" onClick={copyLink} className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-slate-300 hover:bg-slate-800">
            {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />} {copied ? 'Copied' : 'Invite'}
          </button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        <main className="relative min-w-0 flex-1 bg-black">
          {call.remoteStream && call.peer ? (
            <>
              <VideoView stream={call.remoteStream} label={`Video from ${call.peer.name}`} className="object-contain" />
              {(call.peerMedia?.video === false || call.remoteStream.getVideoTracks().length === 0) && !call.peerMedia?.screen && (
                <div className="absolute inset-0 grid place-items-center bg-slate-900 text-center text-slate-300">
                  <div>
                    <VideoOff className="mx-auto mb-2 h-8 w-8 text-slate-500" aria-hidden />
                    <p className="font-medium">{call.peer.name}'s camera is {call.remoteStream.getVideoTracks().length === 0 ? 'not available' : 'off'}</p>
                    <p className="mt-1 text-sm text-slate-500">Captions and audio still work.</p>
                  </div>
                </div>
              )}
            </>
          ) : (
            <div className="grid h-full place-items-center p-6 text-center text-slate-400">
              <div>
                {call.phase === 'connecting' || call.phase === 'reconnecting' ? <Loader2 className="mx-auto mb-3 h-8 w-8 animate-spin" /> : <Users className="mx-auto mb-3 h-8 w-8" />}
                <p className="font-medium text-slate-200">{call.phase === 'waiting' ? 'Waiting for the other participant…' : call.phase === 'reconnecting' ? 'Reconnecting…' : 'Connecting…'}</p>
                {call.phase === 'waiting' && (
                  <p className="mt-1 text-sm">
                    Share the link: <span className="font-mono text-slate-300">{shareLink}</span>
                  </p>
                )}
              </div>
            </div>
          )}
          {call.peer && (
            <div className="absolute left-3 top-3 flex items-center gap-1.5 rounded-lg bg-black/60 px-2 py-1 text-xs">
              {call.peer.name}
              {call.peerMedia && !call.peerMedia.audio && <MicOff className="h-3.5 w-3.5 text-red-400" aria-label="muted" />}
              {call.peerMedia?.screen && <MonitorUp className="h-3.5 w-3.5" aria-label="sharing screen" />}
            </div>
          )}

          {/* live captions overlay */}
          <div className="pointer-events-none absolute inset-x-0 bottom-0 flex flex-col items-center gap-2 p-4" aria-live="polite" aria-label="Live captions from the other participant">
            {received.map((c) => (
              <p key={c.id} className="max-w-3xl rounded-xl bg-black/75 px-4 py-2 text-center font-medium" style={{ fontSize: `${1.15 * fontScale}rem` }}>
                {c.text}
                {c.status === 'corrected' && <span className="ml-2 text-xs text-slate-400">(corrected)</span>}
              </p>
            ))}
            {call.remotePartial && (
              <p className="max-w-3xl rounded-xl bg-brand-900/80 px-4 py-1.5 font-mono text-sm" style={{ fontSize: `${0.9 * fontScale}rem` }}>
                <Hand className="mr-1 inline h-4 w-4" aria-hidden /> signing: {call.remotePartial.text}
              </p>
            )}
          </div>

          {/* local picture-in-picture with landmark overlay */}
          <div className="absolute right-3 top-3 w-40 overflow-hidden rounded-xl bg-slate-900 shadow-lg ring-1 ring-white/10 sm:w-56">
            <div className="relative aspect-[4/3]">
              <VideoView stream={media?.stream ?? null} muted mirrored videoRef={localVideoRef} label="Your camera" className="object-fill" />
              <canvas ref={canvasRef} className="mirror pointer-events-none absolute inset-0 h-full w-full" aria-hidden />
              {!camOn && <div className="absolute inset-0 grid place-items-center bg-slate-900 text-xs text-slate-400">Camera off</div>}
            </div>
            {aiOn && camOn && (
              <div className="flex items-center justify-between px-2 py-1 text-[10px] text-slate-400">
                <span>{recognition.status === 'running' ? `${recognition.stats?.achievedFps ?? 0} fps` : recognition.status}</span>
                <span className={recognition.handsVisible ? 'text-emerald-400' : ''}>{recognition.handsVisible ? 'hands ✓' : 'no hands'}</span>
              </div>
            )}
            {aiOn && camOn && recognition.lastEvent?.type === 'uncertain' && !recognition.glosses.length && (
              <p className="px-2 pb-1 text-[11px] text-amber-400">Unknown sign — try again</p>
            )}
            {recognition.glosses.length > 0 && (
              <p className="bg-brand-900/80 px-2 py-1 font-mono text-xs" aria-live="polite">
                Signing: {recognition.glosses.map((g) => g.gloss).join(' ')}
              </p>
            )}
            {lastSent && (
              <p className="border-t border-white/10 px-2 py-1 text-xs text-slate-200" aria-live="polite">
                <span className="text-slate-400">You said:</span> {lastSent.text}
              </p>
            )}
            {screen && <p className="bg-brand-700 px-2 py-1 text-[10px]">You are sharing your screen</p>}
          </div>
        </main>

        {panelOpen && (
          <aside className="absolute inset-y-14 right-0 z-20 flex w-full max-w-sm flex-col border-l border-slate-800 bg-slate-900 lg:static lg:inset-auto" aria-label="Call side panel">
            <div className="flex items-center gap-1 border-b border-slate-800 p-2">
              {(['captions', 'recognition', 'stats'] as Panel[]).map((p) => (
                <button key={p} type="button" onClick={() => setPanel(p)} aria-pressed={panel === p} className={cx('rounded-lg px-3 py-1.5 text-xs font-medium capitalize', panel === p ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-white')}>
                  {p}
                </button>
              ))}
              <button type="button" onClick={() => setPanelOpen(false)} className="ml-auto rounded p-1 text-slate-400 hover:text-white lg:hidden" aria-label="Close panel">
                <X className="h-4 w-4" />
              </button>
            </div>

            {panel === 'captions' && (
              <div className="flex min-h-0 flex-1 flex-col">
                <ol className="flex-1 space-y-2 overflow-y-auto p-3" aria-label="Caption transcript">
                  {call.transcript.length === 0 && <li className="text-sm text-slate-500">Captions from both sides appear here.</li>}
                  {call.transcript.map((c) => (
                    <li key={`${c.direction}-${c.id}`} className={cx('rounded-xl px-3 py-2 text-sm', c.direction === 'sent' ? 'ml-6 bg-brand-900/50' : 'mr-6 bg-slate-800')}>
                      <div className="mb-0.5 flex items-center gap-1.5 text-[11px] text-slate-400">
                        <span>{c.direction === 'sent' ? 'You' : call.peer?.name ?? 'Peer'}</span>
                        <span>· {c.source === 'typed' ? 'typed' : 'signed'}</span>
                        {c.status === 'corrected' && <span>· corrected</span>}
                        {c.direction === 'sent' && c.source === 'sign' && (
                          <button type="button" className="ml-auto rounded p-0.5 hover:bg-slate-700" aria-label="Correct this caption" onClick={() => setEditing({ id: c.id, text: c.text, glosses: c.glosses })}>
                            <Pencil className="h-3 w-3" />
                          </button>
                        )}
                      </div>
                      {editing?.id === c.id ? (
                        <form
                          onSubmit={(e) => {
                            e.preventDefault();
                            call.sendCaption({ id: c.id, status: 'corrected', text: editing.text, glosses: editing.glosses, source: 'sign' });
                            setEditing(null);
                          }}
                          className="flex gap-1"
                        >
                          <input aria-label="Corrected caption" value={editing.text} onChange={(e) => setEditing({ ...editing, text: e.target.value })} className="h-8 flex-1 rounded bg-slate-950 px-2 text-sm ring-1 ring-slate-700" autoFocus />
                          <Button size="sm" type="submit">
                            Save
                          </Button>
                        </form>
                      ) : (
                        <p>{c.text}</p>
                      )}
                      {c.glosses.length > 0 && <p className="mt-0.5 font-mono text-[10px] text-slate-500">{c.glosses.join(' · ')}</p>}
                    </li>
                  ))}
                </ol>
                <form onSubmit={sendTyped} className="flex gap-2 border-t border-slate-800 p-3">
                  <input value={typed} onChange={(e) => setTyped(e.target.value)} maxLength={500} placeholder="Type a message as a caption…" aria-label="Type a caption" className="h-10 flex-1 rounded-lg bg-slate-950 px-3 text-sm ring-1 ring-slate-700 focus:ring-2 focus:ring-brand-500" />
                  <Button type="submit" icon={<Send className="h-4 w-4" />} aria-label="Send typed caption" disabled={!typed.trim()} />
                </form>
              </div>
            )}

            {panel === 'recognition' && (
              <div className="flex-1 space-y-4 overflow-y-auto p-3 text-sm">
                {!aiOn && <Alert tone="amber">Sign recognition is off. The call continues normally.</Alert>}
                {recognition.error && <Alert tone="red">{recognition.error}</Alert>}
                {recognition.modelError && <Alert tone="red">{recognition.modelError}</Alert>}
                {aiOn && !recognition.model && recognition.status === 'running' && (
                  <Alert tone="amber" title="No trained model">
                    Landmarks are tracked, but signs cannot be recognised until a model is trained. You can still type captions.
                  </Alert>
                )}
                {recognition.model?.synthetic && <Alert tone="red">The active model was trained on SYNTHETIC test data. Its predictions do not mean anything for real signs.</Alert>}
                <div>
                  <div className="mb-2 flex items-center justify-between">
                    <p className="text-xs font-medium uppercase tracking-wide text-slate-400">Current sentence</p>
                    <DecoderStatus event={recognition.lastEvent} />
                  </div>
                  <GlossChips glosses={recognition.glosses} onRemove={recognition.removeAt} />
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    <Button size="sm" onClick={() => void recognition.finalizeNow()} disabled={!recognition.glosses.length}>
                      Send now
                    </Button>
                    <Button size="sm" variant="secondary" onClick={recognition.removeLast} disabled={!recognition.glosses.length}>
                      Undo last
                    </Button>
                    <Button size="sm" variant="ghost" onClick={clearSentence} disabled={!recognition.glosses.length}>
                      Clear
                    </Button>
                  </div>
                </div>
                {pending && (
                  <div className="rounded-xl bg-slate-800 p-3">
                    <p className="mb-1 text-xs text-slate-400">Review before sending ({pending.source === 'offline' ? 'offline fallback' : pending.source})</p>
                    <textarea value={pendingText} onChange={(e) => setPendingText(e.target.value)} rows={2} aria-label="Caption to send" className="w-full rounded bg-slate-950 p-2 text-sm ring-1 ring-slate-700" />
                    <p className="font-mono text-[10px] text-slate-500">{pending.glosses.join(' · ')}</p>
                    <div className="mt-2 flex gap-1.5">
                      <Button
                        size="sm"
                        onClick={() => {
                          sendSentence(pending, pendingText.trim() || pending.text);
                          setPending(null);
                        }}
                      >
                        Send
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => {
                          call.sendCaption({ id: pending.id, status: 'retracted', text: '', source: 'sign' });
                          setPending(null);
                        }}
                      >
                        Discard
                      </Button>
                    </div>
                  </div>
                )}
                <ConfidenceMeter value={recognition.top[0]?.p ?? null} threshold={threshold} />
                <TopPredictions top={recognition.top} threshold={threshold} />
                <div className="rounded-xl bg-slate-800/60 p-3">
                  <Toggle label="Show landmarks" checked={prefs.show_landmarks} onChange={(v) => update({ show_landmarks: v })} />
                  <Toggle label="Send captions automatically" description="Off: review each sentence before it is sent." checked={prefs.auto_send_captions} onChange={(v) => update({ auto_send_captions: v })} />
                  <Toggle label="LLM sentence polish (Ollama)" description="Optional; falls back to rules automatically." checked={prefs.llm_refinement} onChange={(v) => update({ llm_refinement: v })} />
                </div>
              </div>
            )}

            {panel === 'stats' && (
              <div className="flex-1 space-y-4 overflow-y-auto p-3">
                <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
                  {[
                    ['Peer connection', call.connectionState],
                    ['Signaling', call.signalingStatus],
                    ['Caption channel', call.dataChannelOpen ? 'DataChannel (P2P)' : 'Socket.io fallback'],
                    ['Route', ps?.candidateType ?? '—'],
                    ['Network RTT', ps?.rttMs != null ? `${ps.rttMs.toFixed(0)} ms` : '—'],
                    ['Caption round trip', call.captionRttMs != null ? `${call.captionRttMs.toFixed(0)} ms` : '—'],
                    ['Caption one-way (est.)', call.captionRttMs != null ? `${(call.captionRttMs / 2).toFixed(0)} ms` : '—'],
                    ['Gloss → sentence', lastTranslateMs != null ? `${lastTranslateMs.toFixed(0)} ms` : '—'],
                    ['Sending video', ps?.outgoing ? `${ps.outgoing.width ?? '?'}×${ps.outgoing.height ?? '?'} @ ${ps.outgoing.fps ?? '?'} fps` : '—'],
                    ['Send bitrate', ps?.outgoing?.kbps ? `${ps.outgoing.kbps.toFixed(0)} kbps` : '—'],
                    ['Receiving video', ps?.incoming ? `${ps.incoming.width ?? '?'}×${ps.incoming.height ?? '?'} @ ${ps.incoming.fps ?? '?'} fps` : '—'],
                    ['Packet loss', ps?.incoming?.packetLoss != null ? `${(ps.incoming.packetLoss * 100).toFixed(1)}%` : '—'],
                  ].map(([k, v]) => (
                    <div key={k} className="contents">
                      <dt className="text-slate-400">{k}</dt>
                      <dd className="text-right font-medium tabular-nums">{v}</dd>
                    </div>
                  ))}
                </dl>
                <div className="border-t border-slate-800 pt-3">
                  <p className="mb-2 text-xs font-medium uppercase tracking-wide text-slate-400">
                    <Activity className="mr-1 inline h-3.5 w-3.5" aria-hidden />
                    Recognition (this device)
                  </p>
                  <RecognitionMetrics stats={recognition.stats} />
                </div>
              </div>
            )}
          </aside>
        )}
      </div>

      <footer className="flex items-center justify-center gap-2 border-t border-slate-800 px-4 py-3 sm:gap-3">
        <RoundButton on={micOn} onClick={toggleMic} labelOn="Mute microphone (M)" labelOff="Unmute microphone (M)" iconOn={<Mic />} iconOff={<MicOff />} disabled={!media?.hasAudio} />
        <RoundButton on={camOn} onClick={toggleCam} labelOn="Turn camera off (V)" labelOff="Turn camera on (V)" iconOn={<Video />} iconOff={<VideoOff />} disabled={!media?.hasVideo} />
        <RoundButton on={!screen} onClick={() => void toggleScreen()} labelOn="Share screen" labelOff="Stop sharing" iconOn={<MonitorUp />} iconOff={<MonitorUp />} />
        <RoundButton on={aiOn} onClick={toggleAi} labelOn="Turn sign recognition off (A)" labelOff="Turn sign recognition on (A)" iconOn={<Hand />} iconOff={<Hand />} accent />
        <RoundButton on={prefs.speech_enabled} onClick={toggleSpeech} labelOn="Mute caption speech (S)" labelOff="Read captions aloud (S)" iconOn={<Volume2 />} iconOff={<VolumeX />} disabled={!speech.supported} />
        <RoundButton on={panelOpen} onClick={() => setPanelOpen((v) => !v)} labelOn="Hide side panel" labelOff="Show captions and stats" iconOn={<Captions />} iconOff={<Captions />} />
        <button type="button" onClick={() => void hangUp()} className="ml-2 inline-flex h-12 items-center gap-2 rounded-full bg-red-600 px-5 font-medium text-white hover:bg-red-700" aria-label="End call">
          <PhoneOff className="h-5 w-5" /> <span className="hidden sm:inline">End</span>
        </button>
      </footer>
    </div>
  );
}

function RoundButton({ on, onClick, labelOn, labelOff, iconOn, iconOff, disabled, accent }: { on: boolean; onClick(): void; labelOn: string; labelOff: string; iconOn: React.ReactNode; iconOff: React.ReactNode; disabled?: boolean; accent?: boolean }) {
  const label = on ? labelOn : labelOff;
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-label={label}
      aria-pressed={on}
      title={label}
      className={cx(
        'grid h-12 w-12 place-items-center rounded-full transition disabled:opacity-40 [&>svg]:h-5 [&>svg]:w-5',
        on ? (accent ? 'brand-gradient text-white' : 'bg-slate-700 text-white hover:bg-slate-600') : 'bg-red-500/90 text-white hover:bg-red-500',
      )}
    >
      {on ? iconOn : iconOff}
    </button>
  );
}

function PhaseBadge({ phase }: { phase: string }) {
  const map: Record<string, ['green' | 'amber' | 'red' | 'slate' | 'brand', string]> = {
    joining: ['slate', 'joining'],
    waiting: ['brand', 'waiting for peer'],
    connecting: ['amber', 'connecting'],
    connected: ['green', 'connected'],
    reconnecting: ['amber', 'reconnecting'],
    error: ['red', 'error'],
  };
  const [tone, text] = map[phase] ?? ['slate', phase];
  return <Badge tone={tone}>{text}</Badge>;
}

function CenteredCard({ children, wide }: { children: React.ReactNode; wide?: boolean }) {
  return (
    <div className="grid min-h-full place-items-center px-4 py-10">
      <div className={cx('w-full rounded-2xl bg-white p-6 shadow-sm ring-1 ring-slate-200 dark:bg-slate-900 dark:ring-slate-800', wide ? 'max-w-2xl' : 'max-w-md')}>{children}</div>
    </div>
  );
}
