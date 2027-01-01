# Dataset strategy

SignBridge AI recognises **isolated** Indian Sign Language (ISL) signs. The
model is trained only on landmark sequences (hand + upper-body keypoints), so
any data source must be converted to the landmark format in
`ai/training/features.py` before training.

This document records what was checked about public ISL datasets (December
2026), why the project ships a custom collection workflow, and the limits of a
small dataset.

> Nothing here was downloaded. Availability and licence terms change: re-check
> the source pages before using any dataset, and keep the licence text with the
> data.

## 1. Public ISL resources investigated

| Dataset | Type | Size (as published) | Licence | Access | Fit for this project |
|---|---|---|---|---|---|
| **INCLUDE** (AI4Bharat / IIT Madras, ACM MM 2020) | Isolated words | 263 signs, 15 categories, ~4,292 videos (about 16 per sign), ≈ 56.8 GB | CC BY 4.0 on the Zenodo record (one third-party page says CC BY-NC-SA 4.0 — cite the Zenodo licence and note the conflict) | Open download, per-category zip files | **Best match.** Everyday categories (greetings, pronouns, days/time, people, home). Videos can be converted with `ai/scripts/extract_landmarks_from_video.py`. |
| **FDMSE-ISL** (RKMVERI Belur & FDMSE Coimbatore; arXiv 2407.14224, 2024) | Isolated words | 2,002 words, 40,033 videos, 20 Deaf native signers, multi-view 1080p + Kinect depth | No licence named; "research use upon request" | Request form; approval required | Very good if access is granted (many signers, balanced). Do **not** use without written approval. |
| **iSign** (IIT Kanpur, ACL Findings 2024) | **Continuous** sentences | 118k video–sentence pairs, ≈ 252 h, ≈ 228 GB | CC BY-NC-SA 4.0 | Gated on Hugging Face | Poor: sentence-level, not isolated signs. |
| **ISLRTC ISL Dictionary** (Govt. of India) | Dictionary videos | ~10,000 terms | No named licence; ISLRTC FAQ permits research/teaching/technology use with acknowledgement and no profiteering; site copyright policy requires permission for reproduction | Free (YouTube, Drive, DIKSHA) | Reference for how each sign is performed; roughly one demonstration per term, too few for training. Good as a reference, not as training data. |
| CISLR (IIT Kanpur, EMNLP 2022) | Isolated words | 4,765 words, ≈ 1.5 videos per word | Conflicting (CC BY-NC 4.0 vs AFL-3.0) | Gated / form | One-shot setting; too few samples per word. |
| ISL-50 (IEEE DataPort, 2026) | Isolated words | 50 classes, 800 clips | CC BY 4.0 | Needs IEEE DataPort subscription | Possible, but access is paid. |

Primary sources: zenodo.org/records/4010759 (INCLUDE), arxiv.org/abs/2407.14224
and cs.rkmvu.ac.in/~isl (FDMSE-ISL), aclanthology.org/2024.findings-acl.643 and
huggingface.co/datasets/Exploration-Lab/iSign (iSign), islrtc.nic.in/faq
(ISLRTC), aclanthology.org/2022.emnlp-main.707 (CISLR).

Details not confirmed from primary sources: INCLUDE's signer count (7, from a
secondary table) and resolution; FDMSE-ISL's word list. Check them before
quoting them in the report.

### Small public dataset used for the built-in starter model

| Dataset | Size | Licence | Content |
|---|---|---|---|
| **ISL emergency words** (Mendeley Data, DOI 10.17632/2vfdm42337.1) | 790 MB cropped videos (2.6 GB raw) | CC BY 4.0, open download | 8 words (accident, call, doctor, help, hot, lose, pain, thief), 26 signers (12 male, 14 female, aged 22–26), two videos per signer and word |

Also checked (January 2027): *Amrita SLR Real-Time ISL* (Mendeley, CC BY 4.0,
1.47 GB, 50 signs, 7 signers, about 16 videos per sign; word list not
published); *Silent Voice* (IEEE DataPort, 95 MB of INCLUDE landmarks, but
login required, licence stated as both CC BY and CC BY-NC-SA, and a different
landmark layout); an ISL alphabet NumPy set (IEEE DataPort, letters only,
login required).

`python -m ai.scripts.import_isl_emergency` converts the emergency-words zips
to landmark samples in `ai/dataset/external/isl-emergency/`, with one
pseudonymous participant id per signer, so train/test splits keep each signer
on one side. No video is stored or redistributed. Training uses these samples
together with your own recordings by default (`--no-external` to exclude them).
When one person's recordings are mixed with the public data, the split never
holds out a signer whose signs nobody else performed, and reports those signs
as having no test score.

## 2. Custom collection workflow (implemented)

Because the most suitable large dataset needs approval and the open one needs
conversion and is ~57 GB, the project includes its own **consented** collection
pipeline:

1. **Recognition Studio → Collect data** (browser). The operator enters a
   pseudonymous participant ID (e.g. `P03`, never a name) and confirms the
   participant's consent; recording is disabled until consent is ticked.
2. Each sample is a **2-second window** (countdown 3-2-1). MediaPipe runs in the
   browser at up to 15 FPS; **only landmark coordinates are stored — no video or
   images.**
3. Automatic quality gate: samples with hands visible in < 50 % of frames, or
   fewer than 8 frames, are not saved (unless the operator overrides).
4. The backend validates shapes, numbers, timestamps, label and consent, then
   writes one JSON file per sample to `ai/dataset/raw/<uuid>.json`.
5. **Annotation:** Studio → Dataset lets the recorder (or an admin) replay the
   landmarks, mark samples `ok`/`bad` and relabel. `python -m ai.scripts.annotate`
   does the same from the command line. `bad` samples are kept but excluded from
   training.

Stored per sample: sample ID, sign label, participant ID, consent flag and time,
recorder account ID, recording metadata (frame size, duration, achieved FPS,
MediaPipe delegate, browser), annotation (quality, notes, reviewer) and the
landmark sequence.

Vocabulary: 30 everyday signs in `ai/dataset/annotations/vocabulary.json`,
plus a `_background` class (resting hands, scratching, adjusting glasses…)
that teaches the model to reject non-signs. The file lists glosses only; use
the ISLRTC dictionary or a fluent signer as the reference for each sign.

### Collection target

- 20–30 signs + `_background`
- **at least 3 participants** (more is better; 5+ recommended)
- at least **5 repetitions per participant and sign**
- vary clothing, lighting, background and distance between sessions

That is roughly 31 × 5 × 3 ≈ 465 samples, about 25–30 minutes of recording per
participant.

### Scripts

```bash
.venv/bin/python -m ai.scripts.validate_dataset          # checks + coverage table (CSV)
.venv/bin/python -m ai.scripts.split_dataset             # participant-independent split
.venv/bin/python -m ai.training.train                    # train, evaluate, export ONNX
.venv/bin/python -m ai.evaluation.evaluate ai/models/<v> # re-evaluate the exported ONNX
```

## 3. Splits and leakage prevention

`ai/training/dataset.py::make_split` splits **by participant**: no person's
samples appear in more than one of train / validation / test.

| Participants | Strategy | What the reported numbers mean |
|---|---|---|
| ≥ 3 | whole participants go to test (~20 %), validation (~20 %) and train | Test = accuracy on **unseen signers** |
| 2 | one participant is the test set; validation is 20 % of the other's samples | Test is participant-independent; validation is optimistic (warning saved with the model) |
| 1 | per-label 60/20/20 split | **Participant-dependent** — overestimates real-world accuracy; a loud warning is saved and shown on the Model page |

Other leakage guards: feature normalisation statistics come from the training
split only; augmentation is applied to training samples only; duplicate sample
IDs are rejected; the exact split is saved next to every model (`splits.json`).

## 4. Using an external dataset (e.g. INCLUDE)

1. Download only the categories you need and keep the licence file.
2. `pip install -r ai/requirements-video.txt` (OpenCV + MediaPipe, optional).
3. `python -m ai.scripts.extract_landmarks_from_video --videos <dir> --label-from parent --participant-from <rule>`
   converts each clip with the **same** MediaPipe models as the browser.
4. Map the dataset's labels to the glosses in `vocabulary.json`.
5. Validate, split and train as above. Report which data each model used.

## 5. Limitations of a small dataset

- With 3–5 signers, results have **high variance**. One signer's style can move
  test accuracy by tens of points. Report the number of test signers and
  samples with every metric, and prefer several runs or leave-one-participant-out
  evaluation.
- Recordings from one camera, room or skin-tone group may not generalise.
- A 2-second isolated window does not model co-articulation between signs.
  Continuous signing is out of scope.
- Non-manual markers (facial grammar, mouthing) are not captured; signs that
  differ only by them cannot be told apart.
- A model never outputs a sign it was not trained on: anything else should be
  rejected as "unknown", and `_background` data helps with that.
