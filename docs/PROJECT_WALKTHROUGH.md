# SignBridge AI: how the project works, top to bottom

This guide explains SignBridge from the idea down to the code. Read it in order
to explain the project to someone else. For more detail, see
[ARCHITECTURE.md](ARCHITECTURE.md) (design decisions),
[DATASETS.md](DATASETS.md) (data collection) and [RESULTS.md](RESULTS.md)
(measured numbers).

---

## 1. The one-minute explanation

SignBridge is a **video-call app for a Deaf person who signs Indian Sign
Language (ISL) and a hearing person who doesn't**.

- The Deaf person signs in front of their webcam.
- Their **own browser** recognises the signs, turns them into an English
  sentence and sends it to the other person.
- The hearing person sees the sentence as a **caption** on the video and
  **hears it read aloud**.
- The hearing person replies by typing, and the Deaf person sees the reply as
  a caption.

Two ideas make it different from a normal video call:

1. **The recognition runs on the user's own laptop, on the CPU.** No GPU and no
   cloud AI service are needed, and the video never goes to a server for
   recognition. Only the finished text is sent.
2. **The video goes directly between the two browsers (peer-to-peer, WebRTC).**
   The servers only help the browsers find each other.

---

## 2. The big picture: four parts

| Part | Built with | Runs on | What it does |
|---|---|---|---|
| **Frontend** (the app people use) | React, TypeScript, Vite, Tailwind | The browser (port 5173) | Screens, camera and mic, the video call, **sign recognition**, captions, speech |
| **Backend API** | Python, FastAPI, SQLite | Server (port 8000) | Accounts and login, rooms, call history, storing training samples, serving the trained model, **turning signs into English** (rules, with an optional LLM) |
| **Signaling server** | Node.js, Express, Socket.io | Server (port 4000) | Introduces the two browsers to each other so they can connect directly. **It never sees the video.** |
| **AI pipeline** | Python, PyTorch (CPU), ONNX | Command line | Checks the recorded data, **trains the sign model**, tests it and exports it for the browser |

```mermaid
flowchart LR
  subgraph A["Deaf user's browser"]
    Cam[Webcam] --> MP[MediaPipe<br/>finds hand + body points]
    MP --> GRU[GRU model in ONNX Runtime<br/>points → sign probabilities]
    GRU --> DEC[Decoder<br/>keeps only confident, stable signs]
    DEC --> SENT[Sentence builder<br/>a pause ends the sentence]
  end
  SENT -->|"glosses: TOMORROW MEETING TIME WHAT"| API[Backend API<br/>rules engine + optional LLM]
  API -->|"What time is the meeting tomorrow?"| SENT
  SENT -->|caption, peer-to-peer| B
  subgraph B["Hearing user's browser"]
    CAP[Caption on video] --> TTS[Read aloud<br/>browser text-to-speech]
  end
  A <-. "video + audio, peer-to-peer" .-> B
  SIG[Signaling server] <-->|"connection setup only"| A
  SIG <--> B
```

Simple version: **Camera → hand points → sign model → confident signs →
sentence → English → caption + voice on the other side.**

---

## 3. Where the AI is, and where the LLM is

People often assume "AI translator" means a big language model such as ChatGPT.
**SignBridge uses three different pieces of AI, and only the last one is an
LLM. That one is optional and switched off by default.**

| # | AI piece | Type | Where it runs | Required? |
|---|---|---|---|---|
| 1 | **MediaPipe Hands + Pose** (Google) | Pre-trained vision model | Browser | Yes |
| 2 | **SignBridge GRU** (our own model) | Small recurrent neural network, about 35,000 parameters, about 140 KB | Browser (ONNX Runtime Web, in a Web Worker) | Yes |
| 3 | **Ollama LLM** (for example `llama3.2:1b`) | Large language model | Backend machine, local, not cloud | **No: optional, off by default** |

### 3.1 What the LLM does, exactly

The LLM appears in **one place only**: polishing the English sentence after the
rules engine has already written it.

```
glosses ──► Rules engine ──► draft sentence ──► (optional) LLM polish ──► checker ──► final sentence
            rules.py          "What time is      llm.py                   accept or
                               the meeting        Ollama                   reject
                               tomorrow?"
```

- **File:** `backend/app/services/translation/llm.py`, called from
  `backend/app/services/translation/engine.py`.
- **Switched on by:**
  1. setting `OLLAMA_URL` in `.env` (for example `http://127.0.0.1:11434`) and
     running Ollama, **and**
  2. the user turning on **"LLM sentence polish (Ollama)"** in Settings or the
     call's settings panel.
- **The prompt** tells the model to use only the meaning of the signs, add only
  grammar words, and return one sentence.
- **The safety check (`validate_refinement`)** rejects the LLM's answer if it:
  - adds a content word that was not signed (for example, a new person, place
    or number),
  - drops a word that was signed,
  - is empty, multi-line or longer than 200 characters,
  - is slow (timeout 4 s) or Ollama is not running.

  When the answer is rejected, the **rules-engine sentence is used instead**, so
  the app always works without the LLM.
- **Why this design:** an LLM can "hallucinate", inventing words the person
  never signed. In a translator that would put words in a Deaf person's mouth.
  So the LLM can only rephrase, never add meaning, and the deterministic rules
  are always the fallback.

### 3.2 What the LLM does NOT do

- It does **not** recognise signs. That is the GRU model, in the browser.
- It does **not** see the video or the camera.
- It is **not** a cloud service. Ollama runs on your own machine.
- It is **not needed**. The default setup uses only the rules engine.

---

## 4. Workflow A: teaching the model a new sign (data → training → browser)

The model only knows the signs it was trained on. This is the full loop.

```mermaid
flowchart LR
  R["1. Record<br/>Recognition Studio"] --> S["2. Store<br/>ai/dataset/raw/*.json"]
  S --> T["3. Train<br/>python -m ai.training.train"]
  T --> M["4. Model folder<br/>ai/models/isl-gru-…/"]
  M --> REG["5. Registry<br/>backend picks the active model"]
  REG --> L["6. Browser downloads<br/>model.onnx"]
```

### Step 1: Record samples (Recognition Studio page)
1. The signer ticks the **consent** box. Samples are stored as body points
   only, never video.
2. They choose a sign (for example HELLO) from the vocabulary and a participant
   ID (for example P01).
3. They press record and sign for **2 seconds**.
4. MediaPipe turns each video frame into **landmarks**: 21 points per hand plus
   7 upper-body points. **Only these numbers are kept.** The video frames are
   thrown away.
5. The browser sends the sample to `POST /api/dataset/samples`.

Record a **`_background`** class too: hands moving without signing. It teaches
the model to say "this is not a sign".

### Step 2: Store
The backend checks the sample and saves it as one JSON file in
`ai/dataset/raw/<uuid>.json` (format `signbridge-sample/1`). The training code
reads the same files, so there is no export step. This folder is git-ignored
because it is participants' personal data.

### Step 3: Train
```bash
scripts/train.sh      # macOS/Linux
scripts\train.cmd     # Windows
```
Both run `python -m ai.training.train` with the project's own Python (`.venv`).
What happens inside `ai/training/train.py`:
1. **Validate** every sample (shape, values, labels).
2. **Turn landmarks into features.** Each frame becomes 147 numbers. Each
   recording becomes 30 time steps covering 2 seconds. Features are
   position- and size-independent, so it doesn't matter where you sit or how
   far you are from the camera. (`ai/training/features.py`)
3. **Split by person (participant-independent).** With 3 or more signers,
   whole people go to train, validation or test, so the test measures how well
   the model works on **someone it has never seen**. With only 1 signer, this
   isn't possible. The script says so and the result is labelled
   participant-*dependent*.
4. **Augment.** Make extra training copies with small changes: slight rotation,
   scaling, shifting and jitter, dropped frames (a lower frame rate), slightly
   faster or slower signing, and briefly missing hands. (`ai/training/augment.py`)
5. **Train the GRU** on the CPU, keeping the version with the best
   validation score.
6. **Evaluate** on the test set: accuracy, macro-F1, a confusion matrix and a
   recommended confidence threshold.
7. **Export to ONNX** and check that the ONNX model gives the same answers as
   PyTorch.

### Step 4: The model folder
`ai/models/isl-gru-YYYYMMDD-HHMMSS/` contains:

| File | What it is |
|---|---|
| `model.onnx` | The model the browser runs |
| `model.pt` | The PyTorch weights |
| `metadata.json` | Sign labels, feature-spec version, recommended threshold, whether the data was synthetic |
| `evaluation.json` | Test-set results (accuracy, F1, confusion matrix) |
| `splits.json` | Which samples went to train, validation and test |
| `history.json` | The loss and score for each training epoch |

### Step 5: Registry
`backend/app/services/model_registry.py` scans `ai/models/` every time the
active model is requested. If no model is active, it activates the newest real
model. Models trained on synthetic test data are **never** activated
automatically. You can also switch models on the **Model performance** page.

### Step 6: The browser loads it
When recognition starts, `frontend/src/ai/modelLoader.ts`:
1. asks `GET /api/models/active/metadata`,
2. checks that the feature-spec version matches the browser's code,
3. downloads `model.onnx`, cached per version, so a new model is picked up
   without restarting anything.

---

## 5. Workflow B: a full call, step by step

### 5.1 Before the call
1. **Register or log in.** The backend stores the password as a bcrypt hash and
   returns a **JWT access token**. (`backend/app/api/auth.py`)
2. **Create a meeting.** `POST /api/rooms` creates a room with an ID like
   `abc-defg-hij`. The user shares this link.
3. **Join.** In the lobby, each person checks camera and mic and presses Join.
   `POST /api/rooms/{id}/join` checks the room and returns a **room token**, a
   short-lived JWT for that room only.

### 5.2 Connecting the two browsers (WebRTC)
4. Each browser connects to the **signaling server** (Socket.io) using its room
   token. The signaling server checks the token and allows **at most 2 people**
   per room.
5. Through the signaling server, the browsers exchange:
   - an **offer/answer (SDP)**: "this is the video/audio I can send",
   - **ICE candidates**: "these are the network addresses where you might
     reach me".

   STUN (and TURN, if configured) helps them get through home routers.
   (`frontend/src/webrtc/peer.ts`, `signaling/src/server.js`)
6. Once connected, **video and audio flow directly browser to browser**,
   encrypted (SRTP). A **data channel** is opened on the same connection for
   captions.

The signaling server is like a receptionist who introduces two people and then
leaves. It never carries the video.

### 5.3 The Deaf user signs: recognition, inside their own browser
This loop runs continuously while sign recognition is on.

| Step | What happens | Where in the code |
|---|---|---|
| 7 | Grab a camera frame, about 8 times a second by default. It drops automatically if the laptop is struggling. | `frontend/src/ai/recognizer.ts` |
| 8 | **MediaPipe** finds hand and body landmarks in the frame. | `frontend/src/ai/landmarker.ts` |
| 9 | Landmarks are sent to a **Web Worker**, a background thread, so the video doesn't stutter. | `frontend/src/workers/inference.worker.ts` |
| 10 | The worker turns them into the same **147 features** used in training and keeps the **last 2 seconds**. | `frontend/src/ai/features.ts` |
| 11 | Every 200 ms, the **GRU model** (ONNX Runtime Web) outputs a probability for each sign. | `frontend/src/ai/onnxModel.ts` |
| 12 | The **SignDecoder** accepts a sign only if it is confident (above the threshold), clearly ahead of the second guess (margin 0.15), the same for 3 checks in a row, not `_background`, and not a repeat. Otherwise the UI shows "Unknown sign — try again". | `frontend/src/ai/postprocess.ts` |
| 13 | Accepted signs collect into a sentence. The Deaf user sees **"Signing: TOMORROW MEETING…"** under their own video, and the other person sees the raw signs as a grey partial caption. | `frontend/src/ai/glossBuffer.ts`, `frontend/src/pages/CallRoom.tsx` |
| 14 | When the hands are down for **1.5 seconds** (or the user presses **Send now**), the sentence is finished. | `frontend/src/ai/glossBuffer.ts` |

The same feature code exists in Python (training) and TypeScript (browser).
Both are tested against one shared test file (`shared/fixtures/`), so the
browser sees exactly what the model was trained on.

### 5.4 Turning signs into English
15. The signer's browser sends the signs (**glosses**) to `POST /api/translate`.
16. The **rules engine** (`backend/app/services/translation/rules.py`) converts
    ISL word order into English:
    - ISL puts time first and the question word last, and has no "is/the".
    - The rules move the question word, set the tense from words like
      YESTERDAY/TOMORROW, and add "is", "the", "will" and so on.
    - The rules only rearrange and add grammar words. **They never add
      meaning.**

    | Signed glosses | English |
    |---|---|
    | `HELLO` | Hello. |
    | `SORRY` | Sorry. |
    | `YOU GOOD` | You are good. |
    | `TOMORROW MEETING TIME WHAT` | What time is the meeting tomorrow? |

17. **(Optional) LLM polish.** See [section 3](#3-where-the-ai-is-and-where-the-llm-is).
    If it's off, unavailable or rejected, the rules sentence is used.
18. The English sentence comes back to the signer's browser. The signer sees
    **"You said: …"** under their video.

### 5.5 The hearing user receives it
19. The caption goes **peer-to-peer over the data channel**. If the data
    channel isn't open yet, it goes through the signaling server instead.
20. The hearing user sees the caption **on top of the video** and **hears it
    read aloud**, using the browser's built-in text-to-speech (Web Speech
    API). The speech speed and voice can be set in Settings. The same sentence
    is never spoken twice.
21. Both sides can see a **transcript** panel. The signer can **correct** or
    **retract** a caption if it was recognised wrongly.

### 5.6 The hearing user replies
22. The hearing user types into **"Type a message as a caption…"**. It's sent
    the same way and appears as a caption for the Deaf user.

### 5.7 After the call
23. Hang up. The call's length and measured stats (frame rate, latency,
    round-trip time) are saved to **History**. The caption text is saved only
    if the user opted in.

---

## 6. Where things live (folder map)

```
signbridge/
├── frontend/          React app (what users see)
│   └── src/
│       ├── pages/        Landing, Login, Dashboard, CallRoom, Studio, ModelPerformance, History, Settings…
│       ├── ai/           Browser AI: features, landmarker, recognizer, decoder, sentence builder, model loader
│       ├── workers/      inference.worker.ts: runs the ONNX model off the main thread
│       ├── webrtc/       peer.ts (WebRTC), signaling.ts (Socket.io), captionProtocol.ts
│       └── hooks/        useCall, useSignRecognition: connect the pieces to the UI
├── backend/           FastAPI server
│   └── app/
│       ├── api/          auth, rooms, calls, preferences, ai (translate, dataset, models)
│       ├── services/
│       │   ├── translation/  rules.py (gloss → English), llm.py (optional Ollama), engine.py
│       │   ├── model_registry.py   finds and activates trained models
│       │   ├── dataset_store.py    reads/writes training sample files
│       │   └── ice.py              STUN/TURN settings for WebRTC
│       └── core/         config, security (JWT, bcrypt), rate limiting
├── signaling/         Node.js Socket.io server (room join, offer/answer/ICE relay)
├── ai/                Training pipeline
│   ├── training/         features.py, dataset.py, augment.py, model.py, train.py, export.py
│   ├── evaluation/       metrics and evaluation reports
│   ├── dataset/          raw/ (recorded samples, git-ignored), annotations/vocabulary.json
│   └── models/           trained models (git-ignored)
├── shared/            feature_spec.json + test fixtures used by BOTH Python and TypeScript
├── tests/e2e/         Playwright tests: two real browsers make a call
├── scripts/           setup/dev/test: .sh for macOS/Linux, .cmd for Windows
└── docs/              this guide + architecture, datasets, testing, results, deployment, report
```

---

## 7. Key numbers to remember

| What | Value |
|---|---|
| Landmarks per frame | 21 per hand × 2 hands + 7 body points |
| Features per frame | 147 |
| Window length | 2 seconds, resampled to 30 time steps |
| Model | GRU, about 35k parameters, about 140 KB ONNX |
| Camera sampling | About 8 FPS by default, adaptive |
| Prediction rate | Every 200 ms |
| Decoder rules | Threshold (model's recommendation, 0.5–0.95) · margin 0.15 · 3 stable checks |
| End of sentence | Hands down for 1.5 s, or "Send now" |
| People per room | 2 |
| GPU needed | None. Everything runs on the CPU. |

---

## 8. Security and privacy in one list
- Passwords are stored as **bcrypt** hashes. Login returns a **JWT**.
- Joining a room needs a separate **room token**, which the signaling server
  verifies before the user may join.
- Video and audio are **peer-to-peer and encrypted**. No server records them.
- Sign recognition happens **on the device**. Only text leaves the browser.
- Training data stores **landmark numbers only, never video**, and only with
  **consent**.
- Caption history is **opt-in**.
- The optional LLM runs **locally** (Ollama), and its output is checked against
  what was signed.

---

## 9. Honest limitations (say these before someone asks)
- **Small vocabulary.** The model knows only the signs it was trained on. At
  the time of writing that is **5 signs** (HELLO, THANK-YOU, SORRY, PLEASE,
  GOOD), recorded by **one signer**.
- **The current accuracy is not participant-independent.** The 23 Dec model
  scored 73% accuracy (macro-F1 0.59) on 11 test samples from the same person
  it was trained on. That shows it learned that person's signing. It does not
  show how it works for new people. A fair result needs **3 or more signers**.
- **Isolated signs, not continuous signing.** It recognises one sign at a time
  in a 2-second window, not fluent conversational ISL. Facial expressions
  (important in ISL grammar) are not used.
- **Names and fingerspelling are not supported.**
- **One direction is automatic.** Sign → text/voice is automatic. The hearing
  person currently types their reply (speech-to-text is a planned
  improvement).
- **Calls across different networks need a TURN server.** This is supported in
  configuration, but none is deployed by default.

---

## 10. Questions you may be asked

**Is this using ChatGPT / an LLM to translate?**
No. Signs are recognised by our own small GRU model in the browser. English is
produced by a rules engine. An LLM (local Ollama) can optionally polish the
sentence, but it's off by default, and its output is rejected if it adds or
drops meaning.

**Why not send the video to a server and use a big model?**
Privacy (video stays on the device), cost (no GPU server) and latency (no
upload). It also works on an ordinary laptop's CPU.

**Why a GRU and not a Transformer?**
The input is short (30 time steps) and small (147 numbers per step), and there
is little training data. A small GRU trains in minutes on a CPU, runs in a few
milliseconds in the browser and is less likely to overfit than a large model.

**Why landmarks instead of raw images?**
Landmarks remove background, lighting and skin-tone differences. They are tiny
(147 numbers instead of a full image), and storing them protects privacy.

**How do you stop it from guessing wrong?**
The decoder requires high confidence, a clear lead over the second guess, and
the same answer several times in a row. There is also a `_background` class for
"not a sign". Otherwise it says "Unknown sign".

**What does the signaling server do if the video is peer-to-peer?**
It only introduces the two browsers (it relays the offer/answer and network
addresses) and checks that they are allowed in the room. After that, media
flows directly.

**How do you know the browser and Python compute the same features?**
Both implementations are tested against the same fixture file in `shared/`.
If they disagree, the tests fail.

**How do you test it?**
- Unit tests in Python (88), signaling (6) and frontend (27).
- End-to-end tests where two automated Chrome browsers make a real call,
  exchange captions and run the model.

Run `scripts/test.sh` and `tests/e2e/run.sh`.

---

## 11. Running it (quick reference)
```bash
scripts/setup.sh        # first time only: Python venv, npm installs
scripts/dev.sh          # starts frontend :5173, backend :8000, signaling :4000
# open http://localhost:5173

.venv/bin/python -m ai.training.train   # train a model from recorded samples
scripts/test.sh                          # all unit tests
tests/e2e/run.sh                         # two-browser end-to-end tests
```

On Windows (Command Prompt or PowerShell):
```bat
scripts\setup.cmd                          :: first time only
scripts\dev.cmd                            :: start everything, then open http://localhost:5173
scripts\train.cmd                          :: train a model
scripts\test.cmd                           :: all unit tests
```
