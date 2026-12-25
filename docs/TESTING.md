# Testing

## Automated suites

| Suite | Command | Tests | What it covers |
|---|---|---|---|
| Backend (pytest) | `.venv/bin/python -m pytest backend/tests` | 63 | health; register/login/me; bcrypt; JWT tampering and token-type confusion; login rate limit; preferences validation; room create/join/end/expiry and room tokens; TURN REST credentials; call history; caption privacy (off by default, owner-only); account deletion; 35 gloss→English rule cases; LLM output validation; Ollama accepted / hallucination rejected / unreachable fallback; dataset upload validation (shapes, NaN, order, consent, label, pseudonym), ownership, path traversal; vocabulary; model registry (synthetic never auto-activated, admin-only activation, file whitelist) |
| AI pipeline (pytest) | `.venv/bin/python -m pytest ai/tests` | 25 | feature layout; translation/scale invariance; wrist-relative hand shape; fallback body frame; missing/degenerate hands; gap interpolation; **fixture drift check**; sample validation; duplicate / bad-quality handling; participant-independent splits (3, 2, 1 participants); metrics vs a hand-computed confusion matrix; selective accuracy / threshold; **end-to-end train → ONNX → parity → ONNX re-evaluation** |
| Signaling (node:test) | `cd signaling && npm test` | 6 | invalid/expired/forged/wrong-type tokens; two peers exchange SDP/ICE/captions/media state; oversized or malformed signals dropped; third participant refused; leave notification; reconnect replaces stale socket; join timeout; event-flood rate limit |
| Frontend (vitest) | `cd frontend && npx vitest run` | 25 | **browser features = Python features** (shared fixture, 1e-9 / 1e-6); live sliding window = offline window; buffer trimming; **ONNX Runtime Web runs the exported GRU = PyTorch output**; SignDecoder unknown-sign handling (low confidence, ambiguous, background, idle, stability, no repeats); sentence builder (dedupe, pause, max length, corrections); offline fallback sentence; caption protocol validation; transcript corrections/retractions; speech duplicate suppression and unsupported-browser no-op |
| Typecheck | `cd frontend && npx tsc --noEmit -p .` | — | strict TypeScript |
| **End-to-end** (Playwright + local Chrome) | `tests/e2e/run.sh` | 5 | see below |

`scripts/test.sh` runs everything except the E2E suite. All suites passed on
23 Dec 2026 (88 + 6 + 25 + typecheck + 5 E2E).

### End-to-end suite (`tests/e2e/`)

`run.sh` starts an **isolated** backend (8001), signaling server (4001) and
Vite (5174). They use a temporary database, dataset and models folder, so a
running dev stack and your data are untouched. It then trains a tiny
**synthetic** model for the inference test, turns the hand photo
`fixtures/hand_victory.jpg` into a looping fake webcam clip, and drives the
local Google Chrome with fake media devices:

1. **MediaPipe extracts real hand landmarks in the browser**: the "hands detected"
   badge appears and the overlay canvas has landmarks drawn on it.
2. **Data collection stores a consented landmark sample**: recording stays
   disabled until consent is given; the sample is saved; the stored JSON has 21
   points per hand and no image data; the hand is labelled as the signer's
   right hand, matching the Python video extractor.
3. **A trained model runs in the browser worker**: an admin activates the model;
   the Model page benchmark runs in ONNX Runtime Web; live predictions appear in
   the Studio; the "synthetic" warning is visible.
4. **Two users, one meeting**: both register through the UI; A creates a room and
   B joins by link; both reach `connected` with the DataChannel open; each
   remote `<video>` is playing (`videoWidth > 0`, `currentTime` advancing); typed
   captions arrive both ways in the caption overlay; the caption round trip is
   measured; recognition FPS is non-zero during the call; camera-off is applied;
   hang-up shows the summary and the peer returns to "waiting"; the call appears
   in history.
5. **Room capacity**: a third participant gets "This meeting already has two
   participants."

After Playwright, `run.sh` loads the **browser-recorded** sample with the
Python training loader and computes its feature tensor (30 × 147).

The suite runs **without** Chrome's autoplay override, so the browser's real
autoplay rules apply as they do for users. The call test also checks that turning
the camera off shows "<name>'s camera is off" on the other side instead of a black
tile. On 23 Dec 2026 the call tests also passed in visible Chrome with
microphones on (`E2E_HEADED=1 E2E_EXPECT_AUDIO=1`), which checks the audio track
and mute signalling.

**Observed browser-environment flake (headless Chrome, macOS):** in roughly 2 of 5
full-suite runs, one browser context in the room-capacity test gathered **no**
local ICE candidates at all. ICE gathering started but never completed, while
the other side's candidates all arrived. Even ICE restarts could not recover it.
Console logging (`E2E_DEBUG=1`) showed every signaling message delivered, so the
app and the signaling server were not at fault. That test checks the 2-person
limit, which is enforced at signaling join, so it now waits for room membership
rather than a media connection. Media connectivity is covered by the call test,
which passed in every run. The app also gained an ICE watchdog: if a connection
is not up 10–14 s after negotiation, it restarts ICE, up to 3 times. Real
networks benefit from this, even though it cannot fix a browser that gathers
nothing.

**Known limitation:** headless Chrome on macOS never resolves fake
*microphone* capture, and queues later `getUserMedia` calls behind it. By
default the E2E tests therefore join with the lobby's "Use microphone" switch
off, and do not assert the audio track. Audio is checked when you run
`E2E_HEADED=1 E2E_EXPECT_AUDIO=1 tests/e2e/run.sh` (visible windows) or on
Linux CI, and in the manual test below. The app itself now times out a stuck
device request after 10 s instead of hanging in the lobby.

## Manual two-browser test

### A. One computer (5 minutes)

1. `scripts/dev.sh`, then open **http://localhost:5173** in Chrome.
2. Open a second, separate session: a **guest/incognito window** or another
   browser (Edge/Firefox). It must not share the first window's localStorage.
3. Window 1: register *Asha* → **Create meeting** → **Join now**.
4. Window 2: register *Bala* → paste the invite link → **Join now**.
5. Check:
   - [ ] both show **connected** and **captions P2P**
   - [ ] each sees the other's video; with headphones, each hears the other
   - [ ] mute in window 1 → the mic-off icon appears next to Asha's name in window 2
   - [ ] type a caption in window 2 → it appears over the video in window 1 (and
         is spoken if *Read captions aloud* is on)
   - [ ] **Share screen** in window 1 → window 2 sees the screen; stopping it
         returns to the camera
   - [ ] Stats tab: route `host`, RTT, caption round trip, recognition FPS
   - [ ] the hand button switches recognition off; video continues
   - [ ] **End** → summary in window 1; window 2 shows "Waiting…"
   - [ ] reload window 2 during a call → it re-joins automatically

### B. Two computers on the same Wi-Fi/LAN

Browsers allow the camera only on **HTTPS** or `localhost`, so serve the
frontend over HTTPS:

```bash
brew install mkcert && mkcert -install         # or download mkcert for Windows/Linux
mkcert 192.168.1.20 localhost                  # use the host machine's LAN IP
# .env:
#   VITE_HTTPS_KEY=/path/192.168.1.20+1-key.pem
#   VITE_HTTPS_CERT=/path/192.168.1.20+1.pem
#   CORS_ORIGINS=https://192.168.1.20:5173,http://localhost:5173
cd frontend && npx vite --host 0.0.0.0
```

Open `https://192.168.1.20:5173` on both machines. On the second machine, accept
the certificate warning, or install the mkcert root CA there. Only port 5173
needs to be reachable, because Vite proxies the API and Socket.io.

Peers on different networks need STUN (configured by default) and sometimes
TURN; see `docs/DEPLOYMENT.md`.

### C. Recognition (after training a real model)

- [ ] Studio → Live test: the model badge shows your version, not "synthetic"
- [ ] sign a trained word → candidate → **recognised**; hands down → the sentence is translated
- [ ] sign something untrained or move randomly → **unknown sign**, nothing added
- [ ] in a call, the other side sees "signing: …" and then the English caption
- [ ] edit a sent caption (pencil) → the other side shows "(corrected)"
- [ ] turn *Send captions automatically* off → review panel → edit → send

## Performance testing

- Live: the Studio "Performance" card and the call "Stats" tab show recognition
  FPS, MediaPipe ms, inference ms, load times, CPU pressure (Chrome) and JS heap.
- Repeatable: `E2E_PERF_OUT=$PWD/docs/results/browser-perf.json tests/e2e/run.sh perf.spec.ts`.
- Model: the Model page **Run benchmark** button (200 inferences in this browser).
- Training-machine latency is in `metadata.json` (`python_ort_cpu_latency_ms`).

Run these on the **target low-spec laptop** and report those numbers;
`docs/RESULTS.md` has the development-machine values.

## Security checks performed

| Check | How it is verified |
|---|---|
| Passwords hashed (bcrypt, cost 12), never returned | `test_password_hashing`, `test_register_login_me` |
| JWT signature, expiry, issuer, type | `test_tampered_token_rejected`, `test_room_token_cannot_be_used_as_access_token`, signaling token tests |
| Room authorisation (room token, max 2) | `test_room_lifecycle`, signaling + E2E capacity tests |
| Input validation | Pydantic schemas; dataset/translate/preferences 422 tests; signaling drops malformed/oversized events |
| Path traversal | UUID-only sample IDs, model-file whitelist, tests with `../` |
| Rate limiting | auth 10/min/IP (test), uploads 120/min/IP, signaling token bucket (test) |
| Privacy | caption history off by default (test); landmarks only, no image data (E2E); signaling logs show only a room prefix |
| Remote peer is untrusted | `parsePeerMessage` validation tests |
| Open redirect | `safeNext` allows relative paths only |
| Security headers | `X-Content-Type-Options`, `Referrer-Policy`, `X-Frame-Options` on API responses |

## Acceptance criteria status

| # | Criterion | Status |
|---|---|---|
| 1 | Two users can join the same video call | ✅ E2E + manual guide |
| 2 | Audio and video over WebRTC | ✅ video automated; audio: manual / `E2E_EXPECT_AUDIO=1` (macOS headless limitation) |
| 3 | MediaPipe extracts real hand landmarks | ✅ E2E on a real hand photo (browser) + Python extractor test |
| 4 | A genuinely trained model runs in the browser | ⚠️ pipeline proven with a *synthetic* model; a **real ISL model needs collected data** |
| 5 | ≥ 20 validated ISL signs testable | ❌ **not met yet**: no labelled ISL data. Vocabulary (30) and collection tooling are ready |
| 6 | Unknown signs handled safely | ✅ threshold + margin + stability + background class (unit tests) |
| 7 | Recognised signs produce captions | ✅ decoder → sentence builder → translator (unit/API tests); needs a real model to show live |
| 8 | Captions synchronise with the other participant | ✅ E2E (DataChannel, acks, corrections) |
| 9 | Optional speech works | ✅ Web Speech API (unit tests + manual) |
| 10 | Runs without a GPU | ✅ CPU training; WASM inference; MediaPipe falls back to CPU |
| 11 | No paid APIs | ✅ |
| 12 | Automated tests pass | ✅ 119 unit/integration + 5 E2E |
| 13 | Performance measured and documented | ✅ `docs/RESULTS.md` (re-measure on target hardware) |
| 14 | Installation and training instructions | ✅ README, `docs/DATASETS.md` |
