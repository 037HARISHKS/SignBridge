# Deployment, HTTPS and STUN/TURN

## Production checklist

1. `APP_ENV=production`. The backend then refuses to start without a
   `JWT_SECRET` of at least 32 characters, and disables `/api/docs`.
2. Generate a fresh `JWT_SECRET` and share it only between the backend and the
   signaling server: `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
3. Serve everything over **HTTPS**. Browsers block the camera and microphone on
   plain HTTP (except `localhost`).
4. Set `CORS_ORIGINS` to your exact site origin.
5. Configure a TURN server (below) so calls work across restrictive NATs.
6. Back up `backend/data/` (SQLite) and `ai/dataset/raw/` (landmark recordings).
   For more users, set `DATABASE_URL` to PostgreSQL and add Alembic migrations.
7. Keep `ai/dataset/raw` private. It is personal data of consenting
   participants.

## Single-host layout (reverse proxy)

```
browser ──HTTPS──> nginx :443 ─┬─ /            -> frontend/dist (static)
                               ├─ /api/        -> uvicorn 127.0.0.1:8000
                               └─ /socket.io/  -> node    127.0.0.1:4000 (WebSocket upgrade)
```

```bash
cd frontend && npm ci && npm run assets && npm run build      # -> frontend/dist
cd backend && ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
cd signaling && NODE_ENV=production node src/index.js
```

Use one uvicorn worker: the rate limiter and dataset index are in-memory per
process. Run both services under systemd, pm2 or similar.

```nginx
server {
  listen 443 ssl http2;
  server_name signbridge.example.org;
  ssl_certificate     /etc/letsencrypt/live/signbridge.example.org/fullchain.pem;
  ssl_certificate_key /etc/letsencrypt/live/signbridge.example.org/privkey.pem;

  root /srv/signbridge/frontend/dist;
  location / { try_files $uri /index.html; }
  location ~* \.(wasm|task)$ { add_header Cache-Control "public, max-age=604800"; }

  location /api/ {
    proxy_pass http://127.0.0.1:8000;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $remote_addr;
    client_max_body_size 1m;
  }
  location /socket.io/ {
    proxy_pass http://127.0.0.1:4000;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
  }
}
```

Behind a proxy, client IPs come from `X-Forwarded-For`. Run uvicorn with
`--proxy-headers --forwarded-allow-ips 127.0.0.1` so per-IP rate limits apply to
real clients.

## STUN and TURN

WebRTC connects peers directly when it can:

- **host** candidates: same LAN
- **srflx** candidates, discovered with **STUN**: works for most home and mobile
  NATs. Public Google STUN servers are configured by default (`STUN_URLS`).
- **relay** candidates through **TURN**: needed when both sides are behind
  symmetric NAT or firewalls that block UDP (many campus and corporate
  networks). Without TURN, those calls fail to connect.

The call Stats tab shows which route is used (`host` / `srflx` / `relay`).

### coturn with short-lived credentials (recommended)

`/etc/turnserver.conf`:

```
listening-port=3478
tls-listening-port=5349
fingerprint
use-auth-secret
static-auth-secret=<long random secret>
realm=signbridge.example.org
cert=/etc/letsencrypt/live/turn.example.org/fullchain.pem
pkey=/etc/letsencrypt/live/turn.example.org/privkey.pem
no-cli
no-multicast-peers
denied-peer-ip=10.0.0.0-10.255.255.255
denied-peer-ip=172.16.0.0-172.31.255.255
denied-peer-ip=192.168.0.0-192.168.255.255
denied-peer-ip=127.0.0.0-127.255.255.255
total-quota=100
user-quota=12
```

`.env`:

```
TURN_URLS=turn:turn.example.org:3478?transport=udp,turn:turn.example.org:3478?transport=tcp,turns:turn.example.org:5349
TURN_SECRET=<same static-auth-secret>
```

The backend then issues **time-limited** credentials per user (TURN REST scheme:
`username = <expiry>:<user-id>`, `credential = base64(HMAC-SHA1(secret, username))`,
valid 6 h) in `POST /api/rooms/{id}/join` and `GET /api/rtc/ice-servers`. The
long-term secret never reaches browsers.

### TURN security notes

- Never publish a TURN server with static, long-lived credentials in frontend
  code: anyone could use it as a free relay. `TURN_USERNAME`/`TURN_CREDENTIAL`
  exist only for quick lab setups.
- Block relaying to private and loopback ranges (`denied-peer-ip`, above).
  Otherwise the relay can be used to reach your internal network.
- Set quotas and bandwidth limits, and keep TLS (`turns:`) available for
  networks that only allow 443/TCP.
- Media is end-to-end encrypted with DTLS-SRTP even when relayed. The TURN
  server sees only encrypted packets and metadata (IPs, timing, volume).
- STUN servers learn your public IP address; self-host STUN if that matters.

## Privacy notes for deployment

- Sign recognition runs on the user's device; no video is uploaded.
- The signaling server sees SDP and ICE candidates (which contain IP addresses)
  and caption text only when the DataChannel is not open yet. It does not
  store them.
- The backend stores captions only if a user turns on caption history, and
  users can delete their history or account at any time.
- Access logs contain request paths, including room IDs. Rotate them and keep
  them short-lived.
- The JWT is kept in `localStorage`, which is simple but readable by any script
  on the page. Keep the CSP strict, never inject untrusted HTML, or move to
  httpOnly cookies with CSRF protection for a production service.
