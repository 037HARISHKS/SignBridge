// SignBridge AI signaling server.
//
// Responsibilities (and nothing more): authorise sockets into rooms with the
// short-lived room token issued by the backend, relay WebRTC offers / answers /
// ICE candidates between the two peers of a room, relay captions when a peer's
// RTCDataChannel is not open yet, and announce joins / leaves. Audio and video
// never pass through this server - they flow peer-to-peer over WebRTC.

import { createServer as createHttpServer } from 'node:http';
import express from 'express';
import jwt from 'jsonwebtoken';
import { Server } from 'socket.io';

const ROOM_ID_RE = /^[a-z]{3}-[a-z]{4}-[a-z]{3}$/;
const MAX_SIGNAL_BYTES = 64 * 1024;
const MAX_CAPTION_BYTES = 4 * 1024;

/** Simple token bucket per socket: protects against event floods. */
class TokenBucket {
  constructor(ratePerSec, burst) {
    this.rate = ratePerSec;
    this.capacity = burst;
    this.tokens = burst;
    this.last = Date.now();
  }
  take() {
    const now = Date.now();
    this.tokens = Math.min(this.capacity, this.tokens + ((now - this.last) / 1000) * this.rate);
    this.last = now;
    if (this.tokens < 1) return false;
    this.tokens -= 1;
    return true;
  }
}

function byteSize(value) {
  try {
    return Buffer.byteLength(JSON.stringify(value) ?? '', 'utf8');
  } catch {
    return Infinity;
  }
}

/**
 * @param {{ jwtSecret: string, corsOrigins?: string[], maxParticipants?: number,
 *           joinTimeoutMs?: number, eventsPerSecond?: number, eventBurst?: number,
 *           logger?: Pick<Console, 'info'|'warn'> }} config
 */
export function createSignalingServer(config) {
  if (!config.jwtSecret) throw new Error('JWT_SECRET is required (same value as the backend)');
  const maxParticipants = config.maxParticipants ?? 2;
  const joinTimeoutMs = config.joinTimeoutMs ?? 15000;
  const log = config.logger ?? console;

  /** @type {Map<string, Map<string, {userId: string, name: string, role: string, joinedAt: number}>>} */
  const rooms = new Map();

  const app = express();
  app.disable('x-powered-by');
  app.get('/health', (_req, res) => {
    let sockets = 0;
    for (const r of rooms.values()) sockets += r.size;
    res.json({ status: 'ok', rooms: rooms.size, participants: sockets });
  });

  const httpServer = createHttpServer(app);
  const io = new Server(httpServer, {
    cors: { origin: config.corsOrigins?.length ? config.corsOrigins : false },
    maxHttpBufferSize: 256 * 1024,
    pingInterval: 10000,
    pingTimeout: 8000,
  });

  function peersOf(roomId, exceptId) {
    const members = rooms.get(roomId);
    if (!members) return [];
    return [...members.entries()]
      .filter(([id]) => id !== exceptId)
      .map(([id, m]) => ({ id, userId: m.userId, name: m.name, role: m.role }));
  }

  function leave(socket, reason) {
    const roomId = socket.data.roomId;
    if (!roomId) return;
    const members = rooms.get(roomId);
    members?.delete(socket.id);
    if (members && members.size === 0) rooms.delete(roomId);
    socket.leave(roomId);
    socket.to(roomId).emit('peer-left', { id: socket.id, reason });
    socket.data.roomId = undefined;
  }

  io.on('connection', (socket) => {
    const bucket = new TokenBucket(config.eventsPerSecond ?? 60, config.eventBurst ?? 150);
    const joinTimer = setTimeout(() => {
      if (!socket.data.roomId) socket.disconnect(true);
    }, joinTimeoutMs);

    socket.use((packet, next) => {
      if (!bucket.take()) {
        socket.emit('error-message', { code: 'rate_limited' });
        return; // drop the event
      }
      next();
    });

    socket.on('join', (payload, ack) => {
      const reply = typeof ack === 'function' ? ack : () => {};
      let claims;
      try {
        claims = jwt.verify(String(payload?.token ?? ''), config.jwtSecret, {
          algorithms: ['HS256'],
          issuer: 'signbridge-api',
        });
      } catch {
        return reply({ ok: false, error: 'invalid_token' });
      }
      if (claims.typ !== 'room' || !ROOM_ID_RE.test(String(claims.room))) {
        return reply({ ok: false, error: 'invalid_token' });
      }
      const roomId = claims.room;
      const userId = String(claims.sub);
      if (socket.data.roomId && socket.data.roomId !== roomId) leave(socket, 'switched');

      let members = rooms.get(roomId);
      if (!members) {
        members = new Map();
        rooms.set(roomId, members);
      }
      // Same user reconnecting (network change, refresh, second tab): the newest socket wins.
      for (const [id, m] of members) {
        if (m.userId === userId && id !== socket.id) {
          const old = io.sockets.sockets.get(id);
          members.delete(id);
          socket.to(roomId).emit('peer-left', { id, reason: 'replaced' });
          if (old) {
            old.data.roomId = undefined;
            old.leave(roomId);
            old.emit('replaced');
            old.disconnect(true);
          }
        }
      }
      if (!members.has(socket.id) && members.size >= maxParticipants) {
        if (members.size === 0) rooms.delete(roomId);
        return reply({ ok: false, error: 'room_full' });
      }
      const self = { userId, name: String(claims.name ?? 'Guest').slice(0, 64), role: claims.role === 'host' ? 'host' : 'guest', joinedAt: Date.now() };
      members.set(socket.id, self);
      socket.data.roomId = roomId;
      socket.data.userId = userId;
      socket.join(roomId);
      clearTimeout(joinTimer);
      reply({ ok: true, self: { id: socket.id, ...self }, peers: peersOf(roomId, socket.id) });
      socket.to(roomId).emit('peer-joined', { id: socket.id, userId, name: self.name, role: self.role });
      log.info?.(`[signal] join room=${roomId.slice(0, 3)}*** members=${members.size}`);
    });

    // Relay SDP / ICE to one peer in the same room.
    socket.on('signal', (payload) => {
      const roomId = socket.data.roomId;
      const to = payload?.to;
      if (!roomId || typeof to !== 'string' || !rooms.get(roomId)?.has(to)) return;
      const data = payload?.data;
      if (!data || typeof data !== 'object' || byteSize(data) > MAX_SIGNAL_BYTES) return;
      if (!('description' in data) && !('candidate' in data) && !('restart' in data)) return;
      io.to(to).emit('signal', { from: socket.id, data });
    });

    // Caption fallback path (preferred path is the peer-to-peer RTCDataChannel).
    socket.on('caption', (payload) => {
      const roomId = socket.data.roomId;
      if (!roomId || !payload || typeof payload !== 'object' || byteSize(payload) > MAX_CAPTION_BYTES) return;
      socket.to(roomId).emit('caption', { from: socket.id, message: payload });
    });

    socket.on('media-state', (state) => {
      const roomId = socket.data.roomId;
      if (!roomId || !state || typeof state !== 'object') return;
      socket.to(roomId).emit('peer-media-state', {
        from: socket.id,
        audio: Boolean(state.audio),
        video: Boolean(state.video),
        screen: Boolean(state.screen),
        ai: Boolean(state.ai),
      });
    });

    socket.on('leave', () => leave(socket, 'left'));
    socket.on('disconnect', (reason) => {
      clearTimeout(joinTimer);
      leave(socket, reason === 'client namespace disconnect' ? 'left' : 'disconnected');
    });
  });

  return { app, httpServer, io, rooms };
}
