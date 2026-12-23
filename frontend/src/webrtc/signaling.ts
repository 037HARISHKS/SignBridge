// Socket.io signaling client. Re-joins the room automatically after reconnects.
import { io, type Socket } from 'socket.io-client';
import type { PeerMessage } from './captionProtocol';

export interface PeerInfo {
  id: string;
  userId: string;
  name: string;
  role: 'host' | 'guest';
}

export interface SignalData {
  description?: RTCSessionDescriptionInit | null;
  candidate?: RTCIceCandidateInit | null;
}

export interface MediaState {
  audio: boolean;
  video: boolean;
  screen: boolean;
  ai: boolean;
}

export interface SignalingHandlers {
  onJoined(self: PeerInfo, peers: PeerInfo[]): void;
  onPeerJoined(peer: PeerInfo): void;
  onPeerLeft(id: string, reason: string): void;
  onSignal(from: string, data: SignalData): void;
  onCaption(from: string, message: unknown): void;
  onPeerMediaState(from: string, state: MediaState): void;
  onStatus(status: 'connecting' | 'connected' | 'reconnecting' | 'disconnected'): void;
  onError(code: string): void;
}

export class SignalingClient {
  readonly socket: Socket;
  private closed = false;

  constructor(url: string, private token: string, private h: SignalingHandlers) {
    this.socket = io(url || undefined, {
      path: '/socket.io',
      transports: ['websocket', 'polling'],
      autoConnect: false,
      reconnection: true,
      reconnectionDelay: 500,
      reconnectionDelayMax: 4000,
      timeout: 8000,
    });
    const s = this.socket;
    s.on('connect', () => this.join());
    s.on('disconnect', (reason) => {
      if (!this.closed) h.onStatus(reason === 'io client disconnect' ? 'disconnected' : 'reconnecting');
    });
    s.io.on('reconnect_attempt', () => h.onStatus('reconnecting'));
    s.on('connect_error', () => h.onStatus('reconnecting'));
    s.on('peer-joined', (p: PeerInfo) => h.onPeerJoined(p));
    s.on('peer-left', (p: { id: string; reason: string }) => h.onPeerLeft(p.id, p.reason));
    s.on('signal', (p: { from: string; data: SignalData }) => h.onSignal(p.from, p.data));
    s.on('caption', (p: { from: string; message: unknown }) => h.onCaption(p.from, p.message));
    s.on('peer-media-state', (p: MediaState & { from: string }) => h.onPeerMediaState(p.from, p));
    s.on('replaced', () => {
      this.closed = true;
      h.onError('replaced');
    });
    s.on('error-message', (p: { code: string }) => h.onError(p.code));
  }

  connect(): void {
    this.h.onStatus('connecting');
    this.socket.connect();
  }

  private async join(): Promise<void> {
    try {
      const res = await this.socket.timeout(6000).emitWithAck('join', { token: this.token });
      if (!res?.ok) {
        this.h.onError(res?.error ?? 'join_failed');
        return;
      }
      this.h.onStatus('connected');
      this.h.onJoined(res.self, res.peers);
    } catch {
      this.h.onError('join_timeout');
    }
  }

  get id(): string | undefined {
    return this.socket.id;
  }

  sendSignal(to: string, data: SignalData): void {
    this.socket.emit('signal', { to, data });
  }

  sendCaption(message: PeerMessage): void {
    this.socket.emit('caption', message);
  }

  sendMediaState(state: MediaState): void {
    if (this.socket.connected) this.socket.emit('media-state', state);
  }

  close(): void {
    this.closed = true;
    if (this.socket.connected) this.socket.emit('leave');
    this.socket.removeAllListeners();
    this.socket.io.removeAllListeners();
    this.socket.disconnect();
  }
}
