// One RTCPeerConnection to the remote participant, using the "perfect
// negotiation" pattern (https://w3c.github.io/webrtc-pc/#perfect-negotiation-example)
// so either side can (re)negotiate without offer collisions.
import { parsePeerMessage, type PeerMessage } from './captionProtocol';
import type { SignalData } from './signaling';

export interface PeerCallbacks {
  sendSignal(data: SignalData): void;
  onRemoteStream(stream: MediaStream): void;
  onConnectionState(state: RTCPeerConnectionState): void;
  onDataChannel(open: boolean): void;
  onMessage(msg: PeerMessage): void;
}

export interface PeerStats {
  rttMs: number | null;
  candidateType: string | null;
  outgoing: { width?: number; height?: number; fps?: number; kbps?: number } | null;
  incoming: { width?: number; height?: number; fps?: number; kbps?: number; packetLoss?: number } | null;
}

export class PeerSession {
  readonly pc: RTCPeerConnection;
  readonly dc: RTCDataChannel;
  private makingOffer = false;
  private ignoreOffer = false;
  private settingRemoteAnswer = false;
  private restartTimer: ReturnType<typeof setTimeout> | undefined;
  private watchdog: ReturnType<typeof setTimeout> | undefined;
  private watchdogRestarts = 0;
  private remoteStream = new MediaStream();
  private lastBytes = { out: 0, in: 0, t: 0 };
  private closed = false;
  private videoSender: RTCRtpSender | undefined;

  constructor(
    iceServers: RTCIceServer[],
    readonly polite: boolean,
    localStream: MediaStream | null,
    private cb: PeerCallbacks,
  ) {
    this.pc = new RTCPeerConnection({ iceServers, bundlePolicy: 'max-bundle' });
    const tracks = localStream?.getTracks() ?? [];
    for (const track of tracks) {
      const sender = this.pc.addTrack(track, localStream!);
      if (track.kind === 'video') this.videoSender = sender;
    }
    // Still receive audio/video if we have no camera or microphone.
    if (!tracks.some((t) => t.kind === 'audio')) this.pc.addTransceiver('audio', { direction: 'recvonly' });
    if (!tracks.some((t) => t.kind === 'video')) this.pc.addTransceiver('video', { direction: 'recvonly' });

    // Negotiated channel: both sides create it with the same id, no extra signaling.
    this.dc = this.pc.createDataChannel('captions', { negotiated: true, id: 0, ordered: true });
    this.dc.onopen = () => cb.onDataChannel(true);
    this.dc.onclose = () => cb.onDataChannel(false);
    this.dc.onmessage = (e) => {
      const msg = parsePeerMessage(e.data);
      if (msg) cb.onMessage(msg);
    };

    this.pc.onnegotiationneeded = async () => {
      try {
        this.makingOffer = true;
        await this.pc.setLocalDescription();
        cb.sendSignal({ description: this.pc.localDescription?.toJSON() });
      } catch (err) {
        console.warn('[peer] negotiation failed', err);
      } finally {
        this.makingOffer = false;
      }
    };
    this.pc.onicegatheringstatechange = () => console.info(`[peer] gathering=${this.pc.iceGatheringState}`);
    this.pc.onicecandidate = ({ candidate }) => {
      if (candidate) {
        console.debug(`[peer] local candidate ${candidate.type ?? '?'} ${candidate.protocol ?? ''}`);
        cb.sendSignal({ candidate: candidate.toJSON() });
      }
    };
    this.pc.ontrack = ({ track }) => {
      this.remoteStream.getTracks().filter((t) => t.kind === track.kind).forEach((t) => this.remoteStream.removeTrack(t));
      this.remoteStream.addTrack(track);
      // new MediaStream object so <video> elements and React state update
      this.remoteStream = new MediaStream(this.remoteStream.getTracks());
      cb.onRemoteStream(this.remoteStream);
    };
    this.pc.oniceconnectionstatechange = () => console.info(`[peer] ice=${this.pc.iceConnectionState}`);
    this.pc.onsignalingstatechange = () => console.info(`[peer] signaling=${this.pc.signalingState}`);
    this.pc.onconnectionstatechange = () => {
      const state = this.pc.connectionState;
      console.info(`[peer] connection=${state} (polite=${this.polite})`);
      cb.onConnectionState(state);
      clearTimeout(this.restartTimer);
      if (state === 'connected') {
        this.watchdogRestarts = 0;
        clearTimeout(this.watchdog);
      }
      if (state === 'failed') {
        this.restartIce();
        this.armWatchdog();
      }
      if (state === 'disconnected') this.restartTimer = setTimeout(() => this.pc.connectionState === 'disconnected' && this.restartIce(), 4000);
    };
    this.armWatchdog();
  }

  /**
   * A connection can sit in "connecting" indefinitely (lost ICE candidates
   * during an offer collision, flaky mDNS, NAT rebinding) without ever reaching
   * "failed". If it is not up a while after negotiation settled, restart ICE.
   * The impolite peer acts first; the polite one later, so they rarely collide.
   */
  private armWatchdog(delay = this.polite ? 14000 : 10000): void {
    clearTimeout(this.watchdog);
    this.watchdog = setTimeout(() => {
      if (this.closed || this.pc.connectionState === 'connected') return;
      if (this.pc.signalingState !== 'stable') return this.armWatchdog(3000); // still negotiating
      if (this.watchdogRestarts >= 3) return;
      this.watchdogRestarts++;
      this.restartIce();
      this.armWatchdog(10000 * (this.watchdogRestarts + 1));
    }, delay);
  }

  restartIce(): void {
    if (this.closed) return;
    console.info('[peer] restarting ICE');
    this.pc.restartIce();
  }

  async handleSignal({ description, candidate }: SignalData): Promise<void> {
    if (this.closed) return;
    try {
      if (description) {
        const readyForOffer = !this.makingOffer && (this.pc.signalingState === 'stable' || this.settingRemoteAnswer);
        const collision = description.type === 'offer' && !readyForOffer;
        this.ignoreOffer = !this.polite && collision;
        if (collision) console.info(`[peer] offer collision (${this.ignoreOffer ? 'ignoring' : 'accepting'} remote offer)`);
        if (this.ignoreOffer) return;
        this.settingRemoteAnswer = description.type === 'answer';
        await this.pc.setRemoteDescription(description);
        this.settingRemoteAnswer = false;
        if (description.type === 'offer') {
          await this.pc.setLocalDescription();
          this.cb.sendSignal({ description: this.pc.localDescription?.toJSON() });
        }
      } else if (candidate) {
        console.debug(`[peer] remote candidate received (remoteDescription=${Boolean(this.pc.remoteDescription)})`);
        try {
          await this.pc.addIceCandidate(candidate);
        } catch (err) {
          if (!this.ignoreOffer) throw err;
        }
      }
    } catch (err) {
      console.warn('[peer] signal handling error', err);
    }
  }

  /** Swap the outgoing video (camera <-> screen share) without renegotiation. */
  async replaceVideoTrack(track: MediaStreamTrack | null): Promise<boolean> {
    if (!this.videoSender) return false;
    await this.videoSender.replaceTrack(track);
    return true;
  }

  send(msg: PeerMessage): boolean {
    if (this.dc.readyState !== 'open') return false;
    this.dc.send(JSON.stringify(msg));
    return true;
  }

  get dataChannelOpen(): boolean {
    return this.dc.readyState === 'open';
  }

  async stats(): Promise<PeerStats> {
    const report = await this.pc.getStats();
    const out: PeerStats = { rttMs: null, candidateType: null, outgoing: null, incoming: null };
    let pairLocal: string | undefined;
    let bytesOut = 0;
    let bytesIn = 0;
    report.forEach((s) => {
      if (s.type === 'candidate-pair' && s.state === 'succeeded' && s.nominated) {
        if (typeof s.currentRoundTripTime === 'number') out.rttMs = s.currentRoundTripTime * 1000;
        pairLocal = s.localCandidateId;
      }
      if (s.type === 'outbound-rtp' && s.kind === 'video') {
        out.outgoing = { width: s.frameWidth, height: s.frameHeight, fps: s.framesPerSecond };
        bytesOut += s.bytesSent ?? 0;
      }
      if (s.type === 'inbound-rtp' && s.kind === 'video') {
        const lost = s.packetsLost ?? 0;
        const recv = s.packetsReceived ?? 0;
        out.incoming = { width: s.frameWidth, height: s.frameHeight, fps: s.framesPerSecond, packetLoss: recv + lost ? lost / (recv + lost) : 0 };
        bytesIn += s.bytesReceived ?? 0;
      }
    });
    if (pairLocal) {
      const local = report.get(pairLocal);
      out.candidateType = local?.candidateType ?? null; // host | srflx | relay
    }
    const now = performance.now();
    if (this.lastBytes.t) {
      const dt = (now - this.lastBytes.t) / 1000;
      if (out.outgoing) out.outgoing.kbps = ((bytesOut - this.lastBytes.out) * 8) / 1000 / dt;
      if (out.incoming) out.incoming.kbps = ((bytesIn - this.lastBytes.in) * 8) / 1000 / dt;
    }
    this.lastBytes = { out: bytesOut, in: bytesIn, t: now };
    return out;
  }

  close(): void {
    this.closed = true;
    clearTimeout(this.restartTimer);
    clearTimeout(this.watchdog);
    this.pc.onnegotiationneeded = null;
    this.pc.onicecandidate = null;
    this.pc.ontrack = null;
    this.pc.onconnectionstatechange = null;
    this.dc.onopen = this.dc.onclose = this.dc.onmessage = null;
    try {
      this.dc.close();
    } catch {
      /* ignore */
    }
    this.pc.close();
  }
}
