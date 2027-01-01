# SignBridge AI

**Real-time Indian Sign Language video-call translator using WebRTC and edge AI.**

Two people join a peer-to-peer video call. The signer's browser recognises
isolated ISL signs from the webcam (MediaPipe landmarks → small GRU in ONNX
Runtime Web). It turns them into English captions and sends them to the other
participant, whose browser can read them aloud. No GPU, no paid APIs, and no
webcam video is uploaded for recognition.

> **Scope:** an isolated-sign recognition prototype for a small vocabulary
> (30 signs defined). It is **not** a general or continuous ISL translator.
> No trained ISL model ships with the project: you must collect consented data
> and train one (instructions below). Until then, the app runs landmark tracking,
> calls, typed captions and speech, and says clearly that no model is active.

## Features

- **Video calls:** create/join by link; P2P audio and video; mic/camera
  controls; screen sharing; connection status; ICE restart and signaling
  reconnect; STUN by default, TURN with short-lived credentials.
- **Edge recognition:** MediaPipe hands + pose-lite, adaptive 3–15 FPS sampling,
  a Web Worker running the ONNX model, landmark overlay, live FPS and latency
  metrics, and a switch to turn recognition off while the call continues.
- **Safe decoding:** confidence threshold, top-2 margin, stability, a background
  class and duplicate suppression. Anything uncertain is shown as "unknown sign".
- **Captions:** a gloss sentence builder; ISL-to-English rule engine; optional
  local LLM polish (Ollama) that is rejected if it changes the content; partial
  captions while signing; review/edit before sending; corrections; typed
  replies; delivery acknowledgements.
- **Speech:** Web Speech API voice, language, rate and on/off, with duplicate
  suppression.
- **Data and model tooling:** consented landmark-only collection studio;
  annotation (replay, ok/bad, relabel); validation; participant-independent
  splits; CPU training with augmentation; metrics (accuracy, macro P/R/F1,
  confusion matrix, unknown-sign threshold table); ONNX export with a parity
  check; model registry; model performance dashboard.
- **Accounts and privacy:** bcrypt + JWT, room tokens, rate limits, opt-in
  caption history, delete history/account.
- **UI:** landing, register, login, dashboard, call room, recognition studio,
  vocabulary explorer, model performance, call history, settings; light/dark
  theme; keyboard shortcuts in calls (M, V, A, S); accessible markup.

## Requirements

Python 3.11+ · Node.js 20.12+ · Chrome/Edge (recommended) · ~1.5 GB disk for
dependencies. Optional: `ffmpeg` (E2E tests) and Ollama (LLM polish).
Developed on an Apple M1 (16 GB); defaults target dual/quad-core, 4–8 GB laptops
with integrated graphics. See `docs/RESULTS.md` for the environment inspection
and measured performance.

## Quick start

```bash
cd signbridge
scripts/setup.sh      # venv + Python deps (CPU-only torch), npm installs, MediaPipe models, .env with a random JWT_SECRET
scripts/dev.sh        # backend :8000, signaling :4000, frontend :5173
```

Open **http://localhost:5173**, register, and create a meeting. For a second
participant, use an incognito/guest window or another browser, with a second
account.

Or start each service yourself:

```bash
cd backend   && ../.venv/bin/uvicorn app.main:app --reload --port 8000
cd signaling && npm start
cd frontend  && npm run dev
```

### Windows

Use **Command Prompt or PowerShell** in the project folder. The `.cmd` files
run the matching PowerShell scripts without changing the execution policy.

```bat
cd signbridge
scripts\setup.cmd    :: first time only: venv, Python + npm packages, MediaPipe models, .env
scripts\dev.cmd      :: backend :8000, signaling :4000, frontend :5173 (Ctrl+C stops all)
scripts\test.cmd     :: all unit test suites + typecheck
```

Then open **http://localhost:5173**. Install [Python 3.11+](https://www.python.org/downloads/)
(tick *Add python.exe to PATH*) and [Node.js 20.12+](https://nodejs.org/) first.

Or start each service yourself, in three terminals:

```bat
cd backend   && ..\.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000
cd signaling && npm start
cd frontend  && npm run dev
```

| macOS / Linux | Windows |
|---|---|
| `scripts/setup.sh` | `scripts\setup.cmd` |
| `scripts/dev.sh` | `scripts\dev.cmd` |
| `scripts/test.sh` | `scripts\test.cmd` |
| `scripts/train.sh` | `scripts\train.cmd` |
| `.venv/bin/python -m ai.training.train` | `.venv\Scripts\python -m ai.training.train` |
| `.venv/bin/python -m ai.scripts.validate_dataset` | `.venv\Scripts\python -m ai.scripts.validate_dataset` |
| `tests/e2e/run.sh` | Run it from Git Bash or WSL (needs `ffmpeg`); there is no Windows-native version |

The Windows scripts have not yet been run on a Windows machine. If one fails,
the manual commands above do the same thing.

## Train the recogniser on real ISL data

1. **Collect:** Recognition Studio → *Collect data*. Enter a pseudonymous
   participant ID, confirm consent, pick a sign and record 5 repetitions (2 s
   each). Repeat for every sign and `_background`, with **at least 3 people**.
   Use the ISLRTC dictionary or a fluent signer as the reference.
2. **Review:** Studio → *Dataset* (replay, mark bad samples).
3. **Validate:** `.venv/bin/python -m ai.scripts.validate_dataset`
4. **Train:** `scripts/train.sh` (CPU; writes `ai/models/<version>/`).
   On Windows: `scripts\train.cmd`. Both run `python -m ai.training.train` with the
   project's `.venv`; plain `python` is a different Python without PyTorch.
5. **Use:** the backend picks up the newest real model automatically (Model page
   → *Make active* for admins in `ADMIN_EMAILS`). Recognition then works in the
   Studio and in calls.
6. **Report:** the Model page and `ai/models/<version>/evaluation.json` contain
   participant-independent test metrics.

External datasets (e.g. INCLUDE, CC BY 4.0) can be converted with
`ai/scripts/extract_landmarks_from_video.py`. See `docs/DATASETS.md` for the
dataset investigation, licences, the consent workflow and split rules.

## Built-in starter model (public dataset)

SignBridge can ship a model that already knows some ISL signs, trained on a
public dataset, so recognition works on a fresh install without recording.

1. Download the 8 `*_Cropped.zip` files (about 790 MB) of the
   [ISL emergency-words dataset](https://data.mendeley.com/datasets/2vfdm42337/1)
   (CC BY 4.0; 8 words, 26 signers) in a browser into one folder.
2. `pip install -r ai/requirements-video.txt` (once; `.venv/bin/pip` or `.venv\Scripts\pip`).
3. `python -m ai.scripts.import_isl_emergency --zips <that folder>`: converts the
   videos to landmarks in `ai/dataset/external/isl-emergency/` (a few MB; the
   zips can be deleted afterwards).
4. `python -m ai.training.train --pretrained`: writes `ai/pretrained/isl-starter-*`.

Commit `ai/dataset/external/` and `ai/pretrained/`; every clone then has the
starter model. A model you train yourself always replaces it and, by default,
also includes the public data. See `ai/pretrained/README.md`.

## Tests

```bash
scripts/test.sh                 # 88 Python + 6 signaling + 27 frontend unit tests + typecheck
tests/e2e/run.sh                # 5 end-to-end tests: two real Chrome sessions, real WebRTC, real hand landmarks
```

See `docs/TESTING.md` for coverage, the manual two-browser guide (same machine
and LAN/HTTPS), performance testing, security checks and the acceptance-criteria
status.

## Project structure

```
signbridge/
├── frontend/              React + TS + Vite + Tailwind
│   └── src/
│       ├── ai/            features.ts (= Python), landmarker, recognizer, decoder, sentence builder, ONNX
│       ├── workers/       inference.worker.ts (features → window → ONNX)
│       ├── webrtc/        peer (perfect negotiation), signaling, media, caption protocol
│       ├── hooks/         useCall, useSignRecognition
│       ├── pages/ components/ contexts/ services/ utils/
├── backend/               FastAPI
│   ├── app/{api,core,models,schemas,services,database}
│   │   └── services/translation/   rule engine, lexicon, optional Ollama
│   └── tests/
├── signaling/             Node + Express + Socket.io (src/, test/)
├── ai/
│   ├── training/          features.py, dataset.py, augment.py, model.py, train.py, export.py
│   ├── evaluation/        metrics.py, evaluate.py
│   ├── scripts/           validate/split/annotate, synthetic data, video extraction, fixtures
│   ├── dataset/{raw,processed,annotations/vocabulary.json}
│   ├── models/            exported model versions (git-ignored)
│   └── tests/
├── shared/                feature_spec.json + cross-language fixtures
├── tests/e2e/             Playwright two-browser tests
├── docs/                  ARCHITECTURE, DATASETS, TESTING, RESULTS, DEPLOYMENT, REPORT
└── scripts/               setup.sh, dev.sh, test.sh (macOS/Linux) · setup.cmd, dev.cmd, test.cmd, train.cmd (Windows)
```

## Documentation

| File | Contents |
|---|---|
| `docs/ARCHITECTURE.md` | Components, design decisions, feature spec, ER/sequence/use-case diagrams |
| `docs/DATASETS.md` | ISL dataset investigation (availability, licences), collection workflow, splits |
| `docs/TESTING.md` | Automated and manual tests, security checks, acceptance criteria |
| `docs/RESULTS.md` | Environment inspection and all measured numbers |
| `docs/DEPLOYMENT.md` | HTTPS, reverse proxy, STUN/TURN setup and security |
| `docs/REPORT.md` | Final-year report draft (abstract → conclusion, UML) |

## Troubleshooting

- **Windows: `ImportError: cannot import name ... from 'pip._internal...'` or
  `Ignoring invalid distribution ~ip` during setup:** the `.venv` has a
  half-installed pip. Delete it (`rmdir /s /q .venv` in Command Prompt, or
  `Remove-Item -Recurse -Force .venv` in PowerShell) and run `scripts\setup.cmd`
  again. Newer versions of the setup script do this automatically.
- **Windows: training fails.** Run `scripts\train.cmd` (not plain `python -m …`,
  which uses a Python without PyTorch). If the error mentions a missing DLL
  (`c10.dll`, `fbgemm.dll`, `WinError 126`), install the
  [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).
- **Camera shows a black picture with a crossed-out camera (Windows):** the
  laptop's camera is turned off: a privacy shutter, a camera key (often F8/F10),
  *Settings → Privacy & security → Camera*, or another app (Zoom, Teams, the
  Camera app) is using it. Recognition sees no hands until the real picture shows.
- **Windows: `No .env - run scripts\setup.cmd first`:** setup stopped before
  its last step. Fix the setup error above and run it again; it creates `.env`.
- **Camera blocked on another device:** browsers require HTTPS except on
  localhost. See *Manual test B* in `docs/TESTING.md`.
- **Calls connect on the same Wi-Fi but not across networks:** configure TURN
  (`docs/DEPLOYMENT.md`).
- **"No trained model":** expected until you train one. Landmarks, calls,
  typed captions and speech still work.
- **Slow laptop:** lower *Target sampling rate*, keep *Adaptive sampling* on,
  switch off *Track upper body* only if your model was trained without pose, or
  turn recognition off during the call.
- **Ports in use:** change `SIGNALING_PORT`, uvicorn `--port`, or Vite `--port`
  (the Vite proxy reads `BACKEND_URL` / `SIGNALING_URL`).
