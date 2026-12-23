# Measured results

Everything on this page was **measured**. No value is estimated or copied from
literature. Raw output: `docs/results/browser-perf.json`. Re-run with:

```bash
E2E_PERF_OUT=$PWD/docs/results/browser-perf.json tests/e2e/run.sh perf.spec.ts
```

## Development machine (environment inspection, 22 Dec 2026)

| Item | Detected |
|---|---|
| OS | macOS 26.7.3 (arm64) |
| CPU | Apple M1, 8 cores |
| RAM | 16 GB |
| GPU | Apple M1 integrated (no NVIDIA / CUDA) |
| Disk free | 113 GB |
| Python | 3.12.14 (Homebrew; system 3.9.6 is too old and was not used) |
| Node.js / npm | 26.10.0 / 11.19.1 |
| Browser | Google Chrome 159 |
| Ollama | not installed, so translation uses the rule engine (LLM refinement is optional) |

This machine is **stronger** than the project's baseline (dual/quad-core, 4–8 GB,
integrated graphics). Defaults therefore target the baseline, not this laptop:
8 FPS sampling with adaptive reduction down to 3 FPS, a single-thread WASM
model, pose detection only every 3rd frame, and a 35k-parameter model. Training
picks 1–4 threads and batch 16/32 from the detected cores and RAM
(`ai/training/train.py::hardware_profile`). On this machine that gave 4 threads
and batch 32.

## Browser recognition pipeline (headless Chrome 159, fake camera = hand photo 640×480)

| Metric | Target 8 FPS | Target 15 FPS |
|---|---|---|
| Achieved recognition FPS (avg, steady state) | **7.9** | **13.8** |
| MediaPipe landmarks per frame (hands + pose-lite every 3rd frame) | 29.5 ms | 27.4 ms |
| GRU inference per window (worker, ORT Web WASM, 1 thread) | 0.71 ms | 0.46 ms |
| MediaPipe load (WASM + 2 models, local files) | 608 ms | 509 ms |
| Sign model session load | 325 ms | 226 ms |
| MediaPipe delegate | GPU (WebGL) | GPU (WebGL) |
| JS heap | 48 MB | 45 MB |
| CPU pressure (Compute Pressure API) | nominal | nominal |

In-browser benchmark (Model page, 200 inferences on random input): download 6 ms
(localhost), session load 216 ms, **mean 0.138 ms**, p50 0.1 ms, p95 0.3 ms.
Browsers coarsen worker timers to ~0.1 ms without cross-origin isolation, so
sub-millisecond values are approximate.

**Reading:** MediaPipe landmark extraction dominates: about 98 % of the
per-frame compute. The GRU is negligible. On a dual-core laptop expect landmark
time to grow several-fold; the adaptive sampler then lowers the FPS, and the
time-based 2-second window keeps the model input consistent. *This must be
measured on the target laptop.* The Studio page shows the same numbers live.

## WebRTC / captions (two browser sessions on one machine)

| Metric | Value |
|---|---|
| ICE route | host (same machine, no STUN/TURN needed) |
| Outgoing video | 640×480 @ 15 fps (fake camera) |
| Caption delivery round trip (DataChannel send → remote render → ack) | **34 ms** (EMA over 10 captions) |
| 10 typed captions, send → visible on the other page (Playwright wall clock, incl. typing automation) | 1,651 ms total |

Over the internet, add the network RTT (shown live in the call's Stats tab).
The end-to-end "sign → caption on the other screen" time also includes
the 2-second recognition window, the stability requirement (3 × 200 ms) and the
sentence pause (1.5 s by default, configurable). This is *not* a sub-100 ms
system, and it does not claim to be.

## Model pipeline (SYNTHETIC data, pipeline verification only)

The training → export → browser path was run on **synthetic** landmark data
(`ai/scripts/make_synthetic_dataset.py`: 6 procedurally generated classes,
4 synthetic "participants", 144 samples). These numbers show that the pipeline
works. **They are not ISL recognition results** and must not be reported as such.

| Item | Value |
|---|---|
| Parameters | 35,206 |
| ONNX size | 141.8 KiB (opset 17) |
| PyTorch vs ONNX Runtime max abs. difference | 1.19 × 10⁻⁷ |
| ONNX Runtime CPU latency, Python, 1 thread (p50) | 0.073 ms |
| Training wall time (40 epochs max, early stop at 18, 4 threads) | ≈ 4.9 s total process time |
| Split | participant-independent (train P01+P04, val P02, test P03) |

## ISL recognition accuracy

**Not yet measured, because no labelled ISL data has been collected.** No real
ISL dataset was available or authorised at implementation time (see
`docs/DATASETS.md`), and synthetic data says nothing about real signs.

After recording data (≥ 3 participants recommended), the training script writes
`ai/models/<version>/evaluation.json`, and the Model page shows accuracy, macro
precision/recall/F1, per-sign F1, the confusion matrix and the unknown-sign
threshold table **for unseen participants**. Copy those numbers into the report
together with the number of test participants and samples.

## Process footprint (idle, macOS `ps` RSS)

| Process | RSS |
|---|---|
| FastAPI backend (uvicorn, SQLite) | ≈ 18 MB |
| Signaling server (Node) | ≈ 40 MB |
| Vite dev server (development only) | ≈ 62 MB |

## Frontend bundle (production build)

| Chunk | Size (gzip) | Loaded |
|---|---|---|
| React + router | 81.6 KB | always |
| App shell | 5.2 KB | always |
| Each page | 0.3–11.9 KB | on navigation |
| Socket.io client | 13.0 KB | call page |
| MediaPipe Tasks JS | 50.1 KB | when recognition starts |
| MediaPipe WASM + hand/pose models | ≈ 14 MB WASM + 13.6 MB models | when recognition starts (cached) |
| ONNX Runtime WASM | ≈ 3.9 MB gzip | when recognition starts (cached) |
| Sign model | ≈ 140 KiB | when recognition starts |
