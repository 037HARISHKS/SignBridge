# SignBridge AI — architecture

Four independent systems, each runnable and testable on its own:

| System | Tech | Port | Responsibility |
|---|---|---|---|
| **Frontend** | React 19, TypeScript, Vite 8, Tailwind 4, React Router 7, lucide-react | 5173 | UI, camera/mic, WebRTC peer connection, **in-browser** MediaPipe + ONNX recognition, captions, speech |
| **Backend API** | Python 3.12, FastAPI, SQLAlchemy 2, Pydantic 2, SQLite | 8000 | Accounts (bcrypt + JWT), preferences, rooms + room tokens, ICE/TURN config, call history, caption history (opt-in), dataset storage, translation engine, model registry |
| **Signaling** | Node.js, Express 5, Socket.io 4 | 4000 | Room membership (max 2), SDP/ICE relay, caption fallback relay, presence. **No media.** |
| **AI pipeline** | PyTorch (CPU), ONNX, ONNX Runtime, NumPy, pandas | — (CLI) | Dataset validation, participant-independent splits, GRU training, evaluation, ONNX export |

In development, Vite proxies `/api` → 8000 and `/socket.io` → 4000, so the
browser talks to **one origin** (simpler CORS, one TLS certificate for LAN tests).

```mermaid
flowchart LR
  subgraph BrowserA["Browser A (signer)"]
    CamA[Webcam] --> MP[MediaPipe Hands + Pose<br/>main thread, adaptive FPS]
    MP --> W[Inference worker<br/>features → 2 s window → ONNX GRU]
    W --> DEC[SignDecoder<br/>threshold · margin · stability]
    DEC --> SB[SentenceBuilder<br/>dedupe · pause = end]
    SB -->|glosses| API
    SB -->|caption| DC
  end
  subgraph BrowserB["Browser B (hearing)"]
    DCB[DataChannel] --> CAP[Captions + Web Speech TTS]
  end
  CamA -. "audio/video (SRTP, P2P)" .-> BrowserB
  DC[RTCDataChannel 'captions'] -. "P2P (SCTP/DTLS)" .-> DCB
  API[FastAPI :8000<br/>rules engine · optional Ollama] --> DB[(SQLite)]
  API --> FS[(ai/dataset/raw<br/>ai/models)]
  SIG[Socket.io :4000] <-->|SDP / ICE / fallback captions| BrowserA
  SIG <--> BrowserB
  API -->|room token JWT| BrowserA
```

## Key design decisions

### 1. Recognition runs in the browser
Webcam frames never leave the device for recognition. MediaPipe Tasks Vision
extracts 21 landmarks per hand plus 7 upper-body pose points; the browser sends
only resulting **text** to the other peer. This removes server GPU cost, keeps
latency low and protects privacy.

### 2. One feature specification, two implementations, one fixture
`shared/feature_spec.json` defines the 147-value per-frame feature vector and the
30-frame / 2-second window. It is implemented in `ai/training/features.py`
(training) and `frontend/src/ai/features.ts` (browser). The Python code
generates `shared/fixtures/feature_fixture.json`, and **both** test suites check
against it, so training/serving skew is caught by CI.

Per frame (aspect-corrected, so x/y/z share height units):

| Block | Size | Contents |
|---|---|---|
| left hand | 66 | present flag · 21×(x,y,z) relative to the wrist, divided by wrist→middle-MCP length (shape, scale-invariant) · wrist (x,y) relative to the shoulder centre, divided by shoulder width (position) |
| right hand | 66 | same |
| pose | 15 | present flag · 7×(x,y) relative to the shoulder centre / shoulder width |

Missing hands are zeros with flag 0. If the shoulders are not reliable, a fixed
fallback body frame is used. Short detection drop-outs (≤ 300 ms) are filled by
interpolating between the nearest frames where that hand was detected.

### 3. Time-based windows, adaptive frame rate
Training samples are 2-second recordings; live recognition keeps the last 2
seconds of frames. Both are **resampled by timestamp** to 30 steps, so the model
sees the same time span whether the laptop managed 4 FPS or 15 FPS. The sampler
starts at the user's target (8 FPS by default), lowers the rate when MediaPipe
takes more than half the frame budget or the Compute Pressure API reports
`serious`/`critical`, and raises it again when there is headroom. Training adds
frame-drop augmentation to match.

### 4. Small GRU, exported to ONNX
`Linear(147→64) → ReLU → GRU(64) → [last ‖ mean] → Linear → softmax`, about 35k
parameters (≈ 140 KiB ONNX). Training-set feature mean/std are stored inside the
model, so the browser feeds raw features. PyTorch-vs-ONNX parity is checked at
export (max |Δp| < 1e-4). The browser runs it with ONNX Runtime Web (WASM,
1 thread) inside a Web Worker.

### 5. Unknown signs are rejected, not guessed
`SignDecoder` emits a sign only if: hands are visible in ≥ 35 % of the window;
top-1 probability ≥ threshold (the model's recommendation from validation data,
clamped to ≥ 0.5, user-adjustable); top-1 − top-2 ≥ margin (0.15); the same
label wins `stability_frames` consecutive inferences (default 3); it is not the
`_background` class; and it is not a repeat inside the cooldown window.
Everything else is reported as "unknown sign" in the UI.

### 6. Translation: deterministic rules first, LLM optional
`backend/app/services/translation/rules.py` maps ISL gloss order (time–topic–comment,
question word last, no copula/articles) to English: moves question words and
time expressions, inflects tense from YESTERDAY/TOMORROW, adds auxiliaries,
articles and possessives, and handles negation and PLEASE. It only rearranges and
inflects; it never adds content words. If enabled, a local Ollama model may
polish the sentence. Its output is **rejected** if it adds a content word that was
not signed or drops one that was, and the rule-based sentence is used. The app
works without Ollama.

### 7. WebRTC: perfect negotiation + negotiated DataChannel
Each browser holds one `RTCPeerConnection` that follows the W3C "perfect negotiation"
pattern (the polite peer is chosen deterministically by user ID), so renegotiation
and ICE restarts cannot deadlock. A negotiated DataChannel (`id 0`) carries
caption messages and acknowledgements; until it opens, captions go through
Socket.io. Screen sharing replaces the outgoing video track (no renegotiation),
while recognition keeps using the camera. ICE restarts on `failed`, or after 4 s
`disconnected`. A signaling reconnect keeps a working media path: the new socket
of the same user is re-associated with the existing connection.

### 8. Authorisation chain
`POST /api/rooms/{id}/join` checks the user and the room (exists, active, not
expired), then issues a **room token**: an HS256 JWT with `typ=room`, room ID,
user ID, display name and role, valid for 6 hours. The signaling server verifies it
with the shared `JWT_SECRET` before a socket may join. A room holds at most 2
users. Access tokens and room tokens are not interchangeable (`typ` claim).

## Data model

```mermaid
erDiagram
  users ||--o| user_preferences : has
  users ||--o{ rooms : creates
  users ||--o{ call_sessions : logs
  rooms ||--o{ call_sessions : "is held in"
  call_sessions ||--o{ caption_entries : "stores (opt-in)"
  users {
    int id PK
    string email UK
    string display_name
    string password_hash "bcrypt"
    bool is_active
    datetime created_at
  }
  user_preferences {
    int user_id PK,FK
    json data "validated by Preferences schema"
    datetime updated_at
  }
  rooms {
    string id PK "abc-defg-hij, CSPRNG"
    int created_by FK
    string title
    datetime expires_at
    bool is_active
  }
  call_sessions {
    int id PK
    string room_id FK
    int user_id FK
    string role "host|guest"
    string peer_name
    datetime started_at
    datetime ended_at
    json stats "measured fps, latency, RTT..."
  }
  caption_entries {
    int id PK
    int session_id FK
    string direction "sent|received"
    string source "sign|typed"
    text text
    json glosses
    float confidence
  }
  model_versions {
    int id PK
    string version UK
    string path
    json labels
    json metrics
    bool synthetic
    bool is_active
  }
```

Dataset samples are **files** (`ai/dataset/raw/<uuid>.json`), not rows: the
backend and the training scripts read the same files, so there is no export step
and nothing to keep in sync. The backend keeps an in-memory index. Only generic
column types are used, so `DATABASE_URL=postgresql+psycopg://…` works after
installing a driver. Add Alembic migrations before running production on PostgreSQL.

## Sequence: a signed sentence reaches the other participant

```mermaid
sequenceDiagram
  participant Cam as Camera (A)
  participant MP as MediaPipe (A, main thread)
  participant W as Worker (A)
  participant UI as Call UI (A)
  participant API as FastAPI
  participant B as Browser B
  loop every 1/FPS s (adaptive)
    Cam->>MP: video frame
    MP->>W: RawFrame (landmarks only)
    W->>W: features → 2 s buffer
    W-->>UI: probabilities (every 200 ms)
    UI->>UI: SignDecoder → gloss (if confident & stable)
    UI-->>B: partial caption "TOMORROW MEETING" (DataChannel)
  end
  UI->>UI: hands down ≥ 1.5 s → sentence ends
  UI->>API: POST /api/translate {glosses}
  API-->>UI: "What time is the meeting tomorrow?"
  UI-->>B: final caption (DataChannel)
  B-->>UI: ack(sentAt) → round-trip time
  B->>B: show caption · speak (Web Speech API)
```

## Use cases

```mermaid
flowchart LR
  S((Deaf signer)) --- UC1[Join video call]
  H((Hearing participant)) --- UC1
  S --- UC2[Sign → live captions]
  H --- UC3[Read / hear captions]
  H --- UC4[Type reply captions]
  S --- UC5[Correct a sent caption]
  R((Researcher)) --- UC6[Record consented samples]
  R --- UC7[Annotate & validate dataset]
  R --- UC8[Train / evaluate / export model]
  A((Admin)) --- UC9[Activate model version]
  S --- UC10[Manage privacy & history]
```

## Resource budget (target: dual/quad-core, 4–8 GB, integrated GPU)

- Runtime: one Python process (~60–100 MB RSS) and one Node process (~50 MB). No
  Docker, Redis or GPU needed.
- Browser: MediaPipe hand (7.8 MB) + pose-lite (5.8 MB) models and WASM, loaded
  only when recognition is switched on. The sign model is ~140 KiB.
- Code splitting: each page is its own chunk; `@mediapipe/tasks-vision` and ONNX
  Runtime load only on pages that recognise signs.
- Training: CPU, ~35k parameters; threads and batch size are picked from the
  detected core count and RAM (`hardware_profile()`).
