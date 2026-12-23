// Call state machine: room authorisation, signaling, the peer connection,
// caption exchange (DataChannel first, Socket.io fallback) and call history.
import { useCallback, useEffect, useRef, useState } from 'react';
import { api, type CallStats, type CallSummary, type RoomJoin } from '../services/api';
import { applyCaption, makeCaption, newCaptionId, parsePeerMessage, type CaptionMessage, type CaptionStatus, type PeerMessage, type TranscriptEntry } from '../webrtc/captionProtocol';
import { PeerSession, type PeerStats } from '../webrtc/peer';
import { SignalingClient, type MediaState, type PeerInfo, type SignalData } from '../webrtc/signaling';

export type CallPhase = 'idle' | 'joining' | 'waiting' | 'connecting' | 'connected' | 'reconnecting' | 'ended' | 'error';

const ERRORS: Record<string, string> = {
  room_full: 'This meeting already has two participants.',
  invalid_token: 'Your meeting pass was rejected. Re-open the meeting link.',
  replaced: 'You joined this meeting from another tab or device.',
  join_timeout: 'The signaling server did not respond.',
};

interface Options {
  roomId: string;
  localStream: MediaStream | null;
  saveCaptions: boolean;
  onReceivedFinal?(msg: CaptionMessage): void;
}

export function useCall({ roomId, localStream, saveCaptions, onReceivedFinal }: Options) {
  const [phase, setPhase] = useState<CallPhase>('idle');
  const [error, setError] = useState<string | null>(null);
  const [join, setJoin] = useState<RoomJoin | null>(null);
  const [peer, setPeer] = useState<PeerInfo | null>(null);
  const [peerMedia, setPeerMedia] = useState<MediaState | null>(null);
  const [remoteStream, setRemoteStream] = useState<MediaStream | null>(null);
  const [connectionState, setConnectionState] = useState<RTCPeerConnectionState | 'new'>('new');
  const [signalingStatus, setSignalingStatus] = useState<string>('idle');
  const [dataChannelOpen, setDataChannelOpen] = useState(false);
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);
  const [remotePartial, setRemotePartial] = useState<CaptionMessage | null>(null);
  const [peerStats, setPeerStats] = useState<PeerStats | null>(null);
  const [captionRttMs, setCaptionRttMs] = useState<number | null>(null);
  const [callId, setCallId] = useState<number | null>(null);

  const sigRef = useRef<SignalingClient | null>(null);
  const peerRef = useRef<PeerSession | null>(null);
  const peerInfoRef = useRef<PeerInfo | null>(null);
  const selfRef = useRef<PeerInfo | null>(null);
  const joinRef = useRef<RoomJoin | null>(null);
  const callIdRef = useRef<number | null>(null);
  const graceTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const counters = useRef({ sent: 0, received: 0, rttSum: 0, rttN: 0, startedAt: 0 });
  const mediaStateRef = useRef<MediaState>({ audio: true, video: true, screen: false, ai: true });
  const seen = useRef(new Set<string>());
  const onFinalRef = useRef(onReceivedFinal);
  onFinalRef.current = onReceivedFinal;
  const saveRef = useRef(saveCaptions);
  saveRef.current = saveCaptions;
  const streamRef = useRef(localStream);
  streamRef.current = localStream;

  const persistCaption = useCallback((msg: CaptionMessage, direction: 'sent' | 'received') => {
    if (!saveRef.current || !callIdRef.current || msg.status === 'partial' || !msg.text) return;
    api
      .post(`/api/calls/${callIdRef.current}/captions`, { direction, source: msg.source, text: msg.text, glosses: msg.glosses.slice(0, 30), confidence: msg.confidence ?? null })
      .catch(() => undefined);
  }, []);

  const deliver = useCallback((msg: PeerMessage) => {
    if (peerRef.current?.send(msg)) return;
    sigRef.current?.sendCaption(msg); // fallback while the DataChannel is not open
  }, []);

  const handleIncoming = useCallback(
    (msg: PeerMessage) => {
      if (msg.kind === 'ack') {
        const rtt = Date.now() - msg.sentAt;
        if (rtt >= 0 && rtt < 60000) {
          const c = counters.current;
          c.rttSum += rtt;
          c.rttN++;
          setCaptionRttMs((prev) => (prev === null ? rtt : prev * 0.7 + rtt * 0.3));
        }
        return;
      }
      const key = `${msg.id}:${msg.status}:${msg.text}`;
      if (seen.current.has(key)) return; // same message via both transports
      seen.current.add(key);
      if (msg.status === 'partial') {
        setRemotePartial(msg.text || msg.glosses.length ? msg : null);
        return;
      }
      setRemotePartial((p) => (p?.id === msg.id || msg.status === 'final' ? null : p));
      setTranscript((list) => applyCaption(list, msg, 'received'));
      if (msg.status === 'final' || msg.status === 'corrected') {
        counters.current.received++;
        deliver({ v: 1, kind: 'ack', id: msg.id, sentAt: msg.sentAt });
        persistCaption(msg, 'received');
        onFinalRef.current?.(msg);
      }
    },
    [deliver, persistCaption],
  );

  const closePeer = useCallback(() => {
    peerRef.current?.close();
    peerRef.current = null;
    peerInfoRef.current = null;
    setPeer(null);
    setPeerMedia(null);
    setRemoteStream(null);
    setDataChannelOpen(false);
    setConnectionState('new');
    setRemotePartial(null);
  }, []);

  const createPeer = useCallback(
    (info: PeerInfo) => {
      closePeer();
      const self = selfRef.current!;
      const j = joinRef.current!;
      peerInfoRef.current = info;
      setPeer(info);
      setPhase('connecting');
      const session = new PeerSession(j.ice_servers, self.userId > info.userId, streamRef.current, {
        sendSignal: (data: SignalData) => {
          const target = peerInfoRef.current?.id;
          if (target) sigRef.current?.sendSignal(target, data);
        },
        onRemoteStream: setRemoteStream,
        onConnectionState: (s) => {
          setConnectionState(s);
          if (s === 'connected') setPhase('connected');
          else if (s === 'disconnected' || s === 'failed') setPhase('reconnecting');
        },
        onDataChannel: setDataChannelOpen,
        onMessage: handleIncoming,
      });
      peerRef.current = session;
      sigRef.current?.sendMediaState(mediaStateRef.current);
      api.patch(`/api/calls/${callIdRef.current}`, { peer_name: info.name }).catch(() => undefined);
    },
    [closePeer, handleIncoming],
  );

  const start = useCallback(async () => {
    setPhase('joining');
    setError(null);
    try {
      const j = await api.post<RoomJoin>(`/api/rooms/${roomId}/join`);
      joinRef.current = j;
      setJoin(j);
      const call = await api.post<CallSummary>('/api/calls', { room_id: roomId });
      callIdRef.current = call.id;
      setCallId(call.id);
      counters.current.startedAt = Date.now();
      const sig = new SignalingClient(j.signaling_url, j.room_token, {
        onJoined(self, peers) {
          selfRef.current = self;
          const existing = peerInfoRef.current;
          const other = peers[0];
          if (!other) {
            if (!existing) setPhase('waiting');
            return;
          }
          // Signaling reconnect while media still flows: keep the peer connection.
          if (existing && existing.userId === other.userId && peerRef.current && peerRef.current.pc.connectionState !== 'failed') {
            peerInfoRef.current = other;
            setPeer(other);
            return;
          }
          createPeer(other);
        },
        onPeerJoined(p) {
          clearTimeout(graceTimer.current);
          const existing = peerInfoRef.current;
          if (existing && existing.userId === p.userId && peerRef.current?.pc.connectionState === 'connected') {
            peerInfoRef.current = p; // same person, new socket (their network blipped)
            setPeer(p);
            sig.sendMediaState(mediaStateRef.current);
            return;
          }
          createPeer(p);
        },
        onPeerLeft(id, reason) {
          if (id !== peerInfoRef.current?.id) return;
          const pc = peerRef.current?.pc;
          if (reason !== 'left' && pc && pc.connectionState === 'connected') {
            // give them a few seconds to come back before tearing the call down
            clearTimeout(graceTimer.current);
            graceTimer.current = setTimeout(() => {
              closePeer();
              setPhase('waiting');
            }, 8000);
            return;
          }
          closePeer();
          setPhase('waiting');
        },
        onSignal(from, data) {
          if (from === peerInfoRef.current?.id) void peerRef.current?.handleSignal(data);
        },
        onCaption(from, message) {
          if (from !== peerInfoRef.current?.id) return;
          const msg = parsePeerMessage(message);
          if (msg) handleIncoming(msg);
        },
        onPeerMediaState(from, state) {
          if (from === peerInfoRef.current?.id) setPeerMedia(state);
        },
        onStatus(s) {
          setSignalingStatus(s);
          if (s === 'reconnecting' && !peerRef.current) setPhase('reconnecting');
        },
        onError(code) {
          setError(ERRORS[code] ?? `Signaling error: ${code}`);
          if (code === 'room_full' || code === 'invalid_token' || code === 'replaced') setPhase('error');
        },
      });
      sigRef.current = sig;
      sig.connect();
    } catch (e) {
      setError((e as Error).message);
      setPhase('error');
    }
  }, [roomId, createPeer, closePeer, handleIncoming]);

  /** Send a caption to the peer. Returns the caption id (reuse it for corrections). */
  const sendCaption = useCallback(
    (c: { text: string; glosses?: string[]; confidence?: number; source: 'sign' | 'typed'; status?: CaptionStatus; id?: string }) => {
      const msg = makeCaption({ id: c.id ?? newCaptionId(), status: c.status ?? 'final', text: c.text.slice(0, 500), glosses: c.glosses ?? [], confidence: c.confidence, source: c.source });
      deliver(msg);
      if (msg.status !== 'partial') {
        setTranscript((list) => applyCaption(list, msg, 'sent'));
        if (msg.status === 'final') counters.current.sent++;
        persistCaption(msg, 'sent');
      }
      return msg.id;
    },
    [deliver, persistCaption],
  );

  const setMediaState = useCallback((s: Partial<MediaState>) => {
    mediaStateRef.current = { ...mediaStateRef.current, ...s };
    sigRef.current?.sendMediaState(mediaStateRef.current);
  }, []);

  const replaceVideoTrack = useCallback((track: MediaStreamTrack | null) => peerRef.current?.replaceVideoTrack(track) ?? Promise.resolve(false), []);

  const leave = useCallback(
    async (extraStats: CallStats = {}) => {
      clearTimeout(graceTimer.current);
      const c = counters.current;
      const id = callIdRef.current;
      const stats: CallStats = {
        duration_seconds: c.startedAt ? (Date.now() - c.startedAt) / 1000 : 0,
        captions_sent: c.sent,
        captions_received: c.received,
        avg_caption_rtt_ms: c.rttN ? c.rttSum / c.rttN : undefined,
        connection: peerStats?.candidateType ?? undefined,
        ...extraStats,
      };
      sigRef.current?.close();
      sigRef.current = null;
      closePeer();
      setPhase('ended');
      if (id) {
        const clean = Object.fromEntries(Object.entries(stats).filter(([, v]) => v !== undefined && v !== null && !(typeof v === 'number' && !Number.isFinite(v))));
        await api.patch(`/api/calls/${id}`, { ended: true, stats: clean }).catch(() => undefined);
      }
      return stats;
    },
    [closePeer, peerStats],
  );

  // Poll WebRTC stats while connected.
  useEffect(() => {
    if (phase !== 'connected' && phase !== 'reconnecting') return;
    const timer = setInterval(() => {
      peerRef.current?.stats().then(setPeerStats).catch(() => undefined);
    }, 2000);
    return () => clearInterval(timer);
  }, [phase]);

  // Hard cleanup if the component unmounts mid-call (navigation, tab close).
  useEffect(() => {
    const onUnload = () => {
      sigRef.current?.close();
      peerRef.current?.close();
    };
    window.addEventListener('pagehide', onUnload);
    return () => {
      window.removeEventListener('pagehide', onUnload);
      clearTimeout(graceTimer.current);
      onUnload();
    };
  }, []);

  return {
    phase,
    error,
    join,
    peer,
    peerMedia,
    remoteStream,
    connectionState,
    signalingStatus,
    dataChannelOpen,
    transcript,
    remotePartial,
    peerStats,
    captionRttMs,
    callId,
    start,
    leave,
    sendCaption,
    setMediaState,
    replaceVideoTrack,
  };
}
