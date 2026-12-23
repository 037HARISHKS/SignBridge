import assert from 'node:assert/strict';
import { after, before, describe, test } from 'node:test';
import jwt from 'jsonwebtoken';
import { io as connect } from 'socket.io-client';
import { createSignalingServer } from '../src/server.js';

const SECRET = 'test-secret-' + 'x'.repeat(40);
const ROOM = 'abc-defg-hij';
let server;
let url;
const sockets = [];

function token(userId, { room = ROOM, typ = 'room', name = `User ${userId}`, secret = SECRET, expiresIn = '1h' } = {}) {
  return jwt.sign({ sub: String(userId), typ, room, name, role: userId === 1 ? 'host' : 'guest' }, secret, {
    issuer: 'signbridge-api',
    expiresIn,
  });
}

function client() {
  const s = connect(url, { transports: ['websocket'], forceNew: true, reconnection: false });
  sockets.push(s);
  return new Promise((resolve, reject) => {
    s.once('connect', () => resolve(s));
    s.once('connect_error', reject);
  });
}

const join = (s, t) => s.timeout(2000).emitWithAck('join', { token: t });
const once = (s, event, ms = 2000) =>
  new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`timeout waiting for ${event}`)), ms);
    s.once(event, (payload) => {
      clearTimeout(timer);
      resolve(payload);
    });
  });
const nothing = (s, event, ms = 300) =>
  new Promise((resolve, reject) => {
    const handler = () => reject(new Error(`unexpected ${event}`));
    s.once(event, handler);
    setTimeout(() => {
      s.off(event, handler);
      resolve();
    }, ms);
  });

before(async () => {
  server = createSignalingServer({ jwtSecret: SECRET, corsOrigins: ['http://localhost:5173'], logger: {}, joinTimeoutMs: 1000 });
  await new Promise((r) => server.httpServer.listen(0, '127.0.0.1', r));
  url = `http://127.0.0.1:${server.httpServer.address().port}`;
});

after(async () => {
  for (const s of sockets) s.close();
  server.io.close();
  await new Promise((r) => server.httpServer.close(r));
});

describe('signaling server', () => {
  test('health endpoint does not leak room ids', async () => {
    const res = await fetch(`${url}/health`);
    const body = await res.json();
    assert.equal(res.status, 200);
    assert.equal(body.status, 'ok');
    assert.ok(!JSON.stringify(body).includes('-'));
  });

  test('rejects invalid, expired, wrong-type and forged tokens', async () => {
    const s = await client();
    assert.deepEqual(await join(s, 'garbage'), { ok: false, error: 'invalid_token' });
    assert.equal((await join(s, token(9, { typ: 'access' }))).error, 'invalid_token');
    assert.equal((await join(s, token(9, { secret: 'other-secret-' + 'y'.repeat(32) }))).error, 'invalid_token');
    assert.equal((await join(s, token(9, { expiresIn: -10 }))).error, 'invalid_token');
    assert.equal((await join(s, token(9, { room: '../etc' }))).error, 'invalid_token');
    s.close();
  });

  test('two peers join, exchange SDP/ICE, captions and media state; third is refused', async () => {
    const a = await client();
    const b = await client();
    const ra = await join(a, token(1));
    assert.equal(ra.ok, true);
    assert.deepEqual(ra.peers, []);

    const joined = once(a, 'peer-joined');
    const rb = await join(b, token(2));
    assert.equal(rb.ok, true);
    assert.equal(rb.peers.length, 1);
    assert.equal(rb.peers[0].id, a.id);
    assert.equal(rb.peers[0].role, 'host');
    assert.equal((await joined).id, b.id);

    // offer / answer / candidate relay
    const gotOffer = once(b, 'signal');
    a.emit('signal', { to: b.id, data: { description: { type: 'offer', sdp: 'v=0...' } } });
    assert.deepEqual(await gotOffer, { from: a.id, data: { description: { type: 'offer', sdp: 'v=0...' } } });
    const gotCand = once(a, 'signal');
    b.emit('signal', { to: a.id, data: { candidate: { candidate: 'candidate:1', sdpMid: '0' } } });
    assert.equal((await gotCand).data.candidate.candidate, 'candidate:1');

    // malformed / oversized signals are dropped
    const silent = nothing(b, 'signal');
    a.emit('signal', { to: b.id, data: { evil: true } });
    a.emit('signal', { to: b.id, data: { description: 'x'.repeat(70 * 1024) } });
    a.emit('signal', { to: 'someone-else', data: { candidate: {} } });
    await silent;

    // caption fallback relay
    const cap = once(b, 'caption');
    a.emit('caption', { v: 1, kind: 'caption', id: 'c1', text: 'Hello.', glosses: ['HELLO'], status: 'final' });
    const got = await cap;
    assert.equal(got.from, a.id);
    assert.equal(got.message.text, 'Hello.');

    const media = once(b, 'peer-media-state');
    a.emit('media-state', { audio: false, video: true, screen: false, ai: true });
    assert.deepEqual(await media, { from: a.id, audio: false, video: true, screen: false, ai: true });

    // room is limited to two participants
    const c = await client();
    assert.deepEqual(await join(c, token(3)), { ok: false, error: 'room_full' });
    const intruderSilence = nothing(c, 'caption');
    a.emit('caption', { text: 'private' });
    await intruderSilence;

    // leaving notifies the other peer
    const left = once(a, 'peer-left');
    const bId = b.id;
    b.close();
    const info = await left;
    assert.equal(info.id, bId);

    // the freed slot can now be used
    assert.equal((await join(c, token(3))).ok, true);
    a.close();
    c.close();
  });

  test('same user reconnecting replaces the stale socket', async () => {
    const a1 = await client();
    const b = await client();
    await join(a1, token(1, { room: 'zzz-yyyy-xxx' }));
    await join(b, token(2, { room: 'zzz-yyyy-xxx' }));
    const replaced = once(a1, 'replaced');
    const bSawLeave = once(b, 'peer-left');
    const a2 = await client();
    const r = await join(a2, token(1, { room: 'zzz-yyyy-xxx' }));
    assert.equal(r.ok, true);
    assert.equal(r.peers.length, 1);
    await replaced;
    assert.equal((await bSawLeave).reason, 'replaced');
    a2.close();
    b.close();
  });

  test('sockets that never join are disconnected', async () => {
    const s = await client();
    await once(s, 'disconnect', 3000);
  });

  test('event floods are rate limited', async () => {
    const s = await client();
    await join(s, token(7, { room: 'qqq-wwww-eee' }));
    const limited = once(s, 'error-message', 3000);
    for (let i = 0; i < 400; i++) s.emit('media-state', { audio: true });
    assert.equal((await limited).code, 'rate_limited');
    s.close();
  });
});
