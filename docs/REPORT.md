# SignBridge AI — Real-Time Indian Sign Language Video Call Translator Using WebRTC and Edge AI

*Final-year project report: draft generated from the implementation. Sections
marked **[fill in]** need results that do not exist yet: model accuracy on
real ISL data, measurements on your target laptop, user feedback. Do not
replace them with estimates.*

---

## Abstract

Deaf and hard-of-hearing people who use Indian Sign Language (ISL) often cannot
communicate directly with hearing people who do not sign, and video-calling
tools offer them no translation. SignBridge AI is a browser-based video-calling
system that recognises isolated ISL signs from the signer's webcam **on the
signer's own device** and delivers them to the other participant as live
captions and, optionally, synthesised speech. Two participants connect
peer-to-peer with WebRTC; a Node.js/Socket.io server only exchanges connection
metadata. In the browser, MediaPipe extracts hand and upper-body landmarks.
These are normalised into a 147-dimensional per-frame feature vector, collected
over a 2-second time window, and classified by a compact GRU network (≈ 35k
parameters) exported to ONNX and executed by ONNX Runtime Web in a Web Worker.
Confidence, margin and stability checks reject unknown or ambiguous input
instead of forcing a guess. Recognised glosses are turned into English
sentences by a deterministic rule engine that reorders ISL grammar; an optional
local LLM may polish them but is rejected if it adds or drops signed content.
A FastAPI backend handles accounts, rooms, consented landmark-only data
collection, translation and a model registry. The system needs no GPU and no paid
services. On the development machine, the in-browser pipeline sustained 7.9
recognition frames/s at the default 8 FPS target, with ≈ 29 ms landmark
extraction and < 1 ms model inference per window; captions reached the other
peer in ≈ 34 ms round trip on a local network. Recognition accuracy on real ISL
data **[fill in after data collection]**.

## 1. Introduction

### 1.1 Problem statement
Video calls have become the default for appointments, interviews and family
contact, but they assume that both people speak and hear. A Deaf ISL signer
calling a hearing person who does not know ISL has to rely on typing, a human
interpreter (scarce and costly) or not calling at all. Automatic captioning
handles speech only. The problem is to build an accessible video-calling
application that turns a signer's isolated ISL signs into readable captions
for the other participant in real time. It must run on ordinary laptops without
dedicated GPUs and without sending continuous webcam video to a server.

### 1.2 Objectives
1. Real-time peer-to-peer audio/video calls between two users (WebRTC).
2. Browser-side extraction of hand and body landmarks (MediaPipe).
3. A lightweight, genuinely trained recogniser for an initial vocabulary of
   20–30 ISL signs, with safe handling of unknown signs.
4. Conversion of recognised glosses into readable English captions,
   synchronised with the other participant, with optional speech.
5. CPU-only operation on low-spec laptops, with measured performance.
6. A consented, privacy-preserving data collection and evaluation workflow.

### 1.3 Scope
In scope: **isolated**-sign recognition of a small trained vocabulary; 1:1 calls;
captions; speech; typed replies. Out of scope: continuous/natural ISL translation,
facial grammar (non-manual markers), fingerspelling, multi-party calls.

## 2. Existing systems

| Approach | Limitation for this problem |
|---|---|
| General video-call platforms (with speech captions) | Caption speech only; no sign-language input |
| Human interpreters / relay services | Limited availability and cost; scheduling required |
| Research ISL recognisers (e.g. on INCLUDE, FDMSE-ISL) | Usually offline, GPU-trained video models, evaluated on clips, not integrated into calls |
| Server-side recognition | Uploads continuous video (privacy, bandwidth); needs server GPUs |
| Glove/sensor-based systems | Extra hardware; not usable in a normal video call |

## 3. Proposed system

A web application in which the signer's browser performs recognition locally
and sends only text to the peer:

- **Edge AI:** MediaPipe + ONNX Runtime Web run in the browser. Video stays on the
  device for recognition.
- **Landmarks, not pixels:** the classifier sees normalised keypoints. This makes it
  small, fast and robust to background and lighting, and data collection stores no
  images.
- **Time-normalised windows + adaptive sampling:** the same model works whether a
  laptop manages 4 or 15 frames per second.
- **Safety first:** confidence threshold, top-2 margin, temporal stability and a
  background class; uncertain input is shown as "unknown sign".
- **Transparent translation:** deterministic grammar rules with the original
  glosses always visible; optional LLM output is validated against the glosses.
- **Participant-independent evaluation:** test results report accuracy on signers
  the model has never seen.

## 4. Literature survey

*(Verify each reference and add the papers you actually read.)*

1. **Lugaresi et al., 2019, "MediaPipe: A Framework for Building Perception
   Pipelines"** (arXiv:1906.08172), and **Zhang et al., 2020, "MediaPipe Hands:
   On-device Real-time Hand Tracking"** (arXiv:2006.10214). Real-time 21-point
   hand landmark detection on mobile/CPU. This project uses its Tasks Vision web
   API.
2. **Sridhar, Ganesan, Kumar & Khapra, 2020, "INCLUDE: A Large Scale Dataset for
   Indian Sign Language Recognition"** (ACM Multimedia 2020). 263 isolated ISL
   word signs, ~4.3k videos; pose-based baselines. The closest open dataset
   (CC BY 4.0).
3. **Patra et al., 2024, "Hierarchical Windowed Graph Attention Network and a
   Large Scale Dataset for Isolated Indian Sign Language Recognition"**
   (arXiv:2407.14224). The FDMSE-ISL dataset (2,002 words, 20 Deaf signers),
   keypoint-based graph attention model.
4. **Joshi et al., 2024, "iSign: A Benchmark for Indian Sign Language
   Processing"** (Findings of ACL 2024). Large sentence-level ISL–English
   corpus. It shows continuous translation is an open problem, beyond this
   project's isolated-sign scope.
5. **Li, Rodriguez, Yu & Li, 2020, "Word-level Deep Sign Language Recognition
   from Video: A New Large-scale Dataset and Methods Comparison"** (WACV 2020,
   WLASL). Compares appearance-based and pose-based models for isolated ASL;
   pose-based recurrent models are much lighter.
6. **Camgöz et al., 2018, "Neural Sign Language Translation"** (CVPR 2018). Sign
   language translation as gloss-mediated sequence-to-sequence learning. This
   motivates keeping glosses as an intermediate representation.
7. **Cho et al., 2014, "Learning Phrase Representations using RNN
   Encoder–Decoder for Statistical Machine Translation"** (EMNLP 2014). Introduces
   the GRU, which needs fewer parameters than the LSTM (Hochreiter & Schmidhuber,
   1997), a good fit for CPU inference.
8. **W3C, "WebRTC 1.0: Real-Time Communication Between Browsers"**
   (Recommendation, 2021). Peer connections, data channels and the
   perfect-negotiation pattern used here.
9. **ONNX / ONNX Runtime** (onnx.ai, onnxruntime.ai). An interoperable model
   format and a cross-platform runtime, including WebAssembly for browsers.

**Gap addressed:** published ISL work is mostly offline benchmarking. This
project integrates a lightweight landmark-based recogniser into a working
privacy-preserving call application. It is CPU-only, measured on real hardware
and evaluated on unseen participants.

## 5. System architecture

See `docs/ARCHITECTURE.md` for the full design: component diagram, design
decisions, feature specification, ER diagram and sequence diagram.

| Layer | Technology |
|---|---|
| Presentation | React 19 + TypeScript, Vite, Tailwind CSS, React Router, lucide-react |
| Real-time | WebRTC (native), Socket.io signaling, RTCDataChannel |
| Edge AI | MediaPipe Tasks Vision (hands, pose-lite), ONNX Runtime Web (WASM) in a Web Worker |
| Application | FastAPI, Pydantic, SQLAlchemy, SQLite (PostgreSQL-ready) |
| Learning | PyTorch (CPU), ONNX export, NumPy, pandas |
| Translation | Rule engine (Python); optional Ollama; Web Speech API |

## 6. UML diagrams

### 6.1 Use case diagram
```mermaid
flowchart LR
  S((Signer)) --- U1([Join / host call])
  H((Hearing user)) --- U1
  S --- U2([Sign → captions])
  H --- U3([Read / hear captions])
  H --- U4([Type replies])
  S --- U5([Correct caption])
  R((Researcher)) --- U6([Record consented samples])
  R --- U7([Annotate dataset])
  R --- U8([Train & evaluate model])
  A((Admin)) --- U9([Activate model version])
  S --- U10([Privacy settings & history])
```

### 6.2 Class diagram (core classes)
```mermaid
classDiagram
  class Recognizer {
    +init(model)
    +start()
    +stop()
    +benchmark(runs)
    -adapt()
  }
  class Landmarker {
    +create(options)$
    +detect(video, t) RawFrame
  }
  class SequenceBuffer {
    +push(frame, aspect)
    +window() Float32Array
    +handRatio() number
  }
  class SignDecoder {
    +update(probs, handRatio, t) DecoderEvent
  }
  class SentenceBuilder {
    +add(gloss, conf, t) bool
    +tick(t, handsVisible) bool
    +finalize()
  }
  class PeerSession {
    +handleSignal(data)
    +send(msg) bool
    +replaceVideoTrack(track)
    +stats()
  }
  class SignalingClient {
    +connect()
    +sendSignal(to, data)
    +sendCaption(msg)
  }
  class SpeechManager {
    +speak(id, text) bool
  }
  Recognizer --> Landmarker
  Recognizer --> SequenceBuffer : via worker
  Recognizer ..> SignDecoder : predictions
  SignDecoder ..> SentenceBuilder : signs
  PeerSession ..> SignalingClient : SDP/ICE
```

### 6.3 Activity diagram: recognising a sentence
```mermaid
flowchart TD
  A[Sample frame at adaptive FPS] --> B{Hands in frame?}
  B -- no --> P{Glosses pending and hands down ≥ pause?}
  B -- yes --> C[Extract landmarks → features → 2 s window]
  C --> D[GRU probabilities]
  D --> E{conf ≥ threshold and margin ok and not background?}
  E -- no --> U[Show 'unknown sign'] --> A
  E -- yes --> F{Same label N times and not a repeat?}
  F -- no --> A
  F -- yes --> G[Add gloss · send partial caption] --> A
  P -- no --> A
  P -- yes --> T[Translate glosses → English] --> S[Send final caption · peer speaks it] --> A
```

### 6.4 Sequence diagram
See `docs/ARCHITECTURE.md` → "Sequence: a signed sentence reaches the other participant".

### 6.5 Deployment diagram
```mermaid
flowchart LR
  subgraph Client1[Signer laptop · browser]
    FE1[React app + Worker + WASM]
  end
  subgraph Client2[Hearing user · browser]
    FE2[React app]
  end
  subgraph Server[Small VPS / college server]
    NG[nginx TLS] --> API[FastAPI]
    NG --> SIG[Socket.io]
    API --> DB[(SQLite/PostgreSQL)]
  end
  TURN[(coturn, optional)]
  FE1 <-- HTTPS / WSS --> NG
  FE2 <-- HTTPS / WSS --> NG
  FE1 <-. SRTP + DataChannel P2P .-> FE2
  FE1 <-. relay if needed .-> TURN <-.-> FE2
```

## 7. Database design
Tables: `users`, `user_preferences`, `rooms`, `call_sessions`, `caption_entries`,
`model_versions` (ER diagram in `docs/ARCHITECTURE.md`). Design points:

- Preferences are a JSON document validated by a Pydantic schema, so new settings
  need no migration.
- Each participant logs their **own** call session, with measured statistics as JSON.
- Captions are stored only when the user opts in. Deleting a session cascades to
  its captions; deleting a user cascades to everything they own.
- Dataset samples are versionable JSON files that training reads directly.
- Generic SQL types allow moving to PostgreSQL by changing `DATABASE_URL`.

## 8. Implementation details

### 8.1 Feature engineering
For each hand: a presence flag; 21 landmarks relative to the wrist, scaled by the
wrist–middle-finger-MCP distance (shape); and the wrist position relative to the
shoulder midpoint, scaled by shoulder width (location). For the pose: a flag and
7 points relative to the same body frame. Coordinates are aspect-corrected. The
same code exists in Python and TypeScript and is checked against a shared
fixture (max difference < 1e-9 per frame).

### 8.2 Model and training
GRU classifier (§ ARCHITECTURE 4); Adam (lr 1e-3, weight decay 1e-4),
cross-entropy, dropout 0.2, gradient clipping, early stopping on validation
macro-F1 (tie-break: validation loss). Training-only augmentation: temporal
(frame dropping to simulate 4–15 FPS, ±150 ms shift, ±10 % speed), spatial
(±8° rotation, ±12 % scale, shift, jitter) and hand drop-out; optional mirroring.
The recommended threshold comes from validation selective accuracy, clamped to
[0.5, 0.95].

### 8.3 Translation rules
Examples (all are unit-tested):

| Glosses | Output |
|---|---|
| TOMORROW MEETING TIME WHAT | What time is the meeting tomorrow? |
| YOU NAME WHAT | What is your name? |
| YESTERDAY I HOME GO | I went home yesterday. |
| I UNDERSTAND NOT | I do not understand. |
| I HOME GO WANT | I want to go home. |
| HELLO HOW YOU | Hello. How are you? |

### 8.4 Real-time communication
Perfect negotiation; negotiated DataChannel with a Socket.io fallback; ICE
restart on failure; signaling reconnects keep a working media path; screen
sharing by track replacement; caption acknowledgements to measure delivery
time; corrections and retractions keyed by caption ID.

### 8.5 Privacy and security
bcrypt, JWT with token types, short-lived room tokens verified by the signaling
server, rate limits, Pydantic validation, UUID-only file access, opt-in caption
history, landmark-only datasets with recorded consent and pseudonymous
participant IDs, ephemeral TURN credentials (see `docs/DEPLOYMENT.md`).

## 9. Testing
119 automated unit/integration tests plus 5 end-to-end browser tests, all
passing (see `docs/TESTING.md`). The E2E tests use two real Chrome sessions,
real WebRTC and a real hand photo as the camera. A manual two-browser test
guide and an acceptance-criteria matrix are included there.

## 10. Experimental results

### 10.1 System performance (measured, development machine)
From `docs/RESULTS.md` (Apple M1, headless Chrome 159):

| Metric | Value |
|---|---|
| Recognition rate at 8 / 15 FPS target | 7.9 / 13.8 frames/s achieved |
| Landmark extraction | ≈ 27–30 ms per frame |
| GRU inference (browser worker) | ≈ 0.14 ms mean (benchmark), < 1 ms live |
| Model / MediaPipe load | ≈ 0.2–0.3 s / ≈ 0.5–0.6 s |
| Caption round trip (local network) | ≈ 34 ms |
| ONNX model size | ≈ 140 KiB |

**[fill in]** The same table measured on your target low-spec laptop (Studio
page, or `perf.spec.ts`).

### 10.2 Recognition accuracy
**[fill in after collecting data]** From `ai/models/<version>/evaluation.json`
and the Model page, report: number of signs, participants (train/val/test),
samples, test accuracy, macro precision/recall/F1, the confusion matrix, the
weakest signs, and coverage/accuracy at the recommended unknown-sign threshold.
State that the test participants were unseen during training.

The pipeline itself was verified on **synthetic** data (`docs/RESULTS.md`). That
run is a software test, not an ISL result.

## 11. Limitations
- Isolated signs only; no continuous signing, co-articulation or sign boundaries
  beyond pauses.
- No non-manual features (facial expressions, mouthing); yes/no questions marked
  only by the face become statements.
- Accuracy depends entirely on the amount and diversity of collected data; small
  datasets give high-variance estimates.
- Fixed 2-second window: very long or very short signs may be cut or diluted.
- Handedness follows MediaPipe labels; mirror augmentation for left-dominant
  signers is optional, because some signs are not mirror-symmetric.
- 1:1 calls only; TURN is required on restrictive networks.
- Rule-based English covers common patterns; unusual gloss orders fall back to a
  literal rendering.
- Browser support: tested on Chrome. Safari/Firefox support for WebRTC and WASM
  exists but is not verified here. Headless macOS Chrome cannot provide a fake
  microphone, so automated audio checks need headed runs.

## 12. Future enhancements
- Larger vocabulary using INCLUDE / FDMSE-ISL (with permission) plus
  transfer learning; leave-one-signer-out cross-validation.
- Continuous recognition with CTC or segment detection; temporal convolution or
  small transformer models where hardware allows.
- Face landmarks for non-manual grammar; fingerspelling for names.
- Speech-to-text for the hearing participant (on-device where possible) for
  fully two-way captioning.
- Multi-party rooms through an SFU; mobile apps; INT8-quantised models.
- User studies with Deaf ISL users and interpreters to evaluate usefulness,
  caption timing and error tolerance.

## 13. Conclusion
SignBridge AI shows that a privacy-preserving, CPU-only sign-to-caption video
call is practical with current web technology. Landmark extraction and a
compact recurrent classifier run comfortably in a browser, captions travel
peer-to-peer within tens of milliseconds, and the whole system runs on ordinary
hardware without paid services. The engineering pipeline (consented collection,
validation, participant-independent evaluation, ONNX export, in-browser
inference, unknown-sign rejection and caption synchronisation) is complete and
tested. The remaining step is to collect diverse ISL data from multiple signers
and train and evaluate the recogniser on it. The results reported then, on
unseen signers, are the true measure of the system.
