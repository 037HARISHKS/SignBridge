"""Import the public "ISL words used in emergency situations" video dataset as landmark samples.

Dataset: "A Video Dataset of the Hand Gestures of Indian Sign Language Words used in
Emergency Situations", Mendeley Data, v1, DOI 10.17632/2vfdm42337.1, licence CC BY 4.0.
8 words (accident, call, doctor, help, hot, lose, pain, thief), 26 signers.
https://data.mendeley.com/datasets/2vfdm42337/1

1. Download the *_Cropped.zip files (about 790 MB in total) in a browser into one folder.
2. pip install -r ai/requirements-video.txt         (OpenCV + MediaPipe, once)
3. python -m ai.scripts.import_isl_emergency --zips <that folder>

Each zip is unpacked into a temporary folder, every video becomes one 2-second
landmark sample (same MediaPipe models and format as the browser), and the
temporary videos are deleted again. Only landmarks are written, to
ai/dataset/external/isl-emergency/ (a few MB, kept in git with the licence
attribution). Re-running skips videos that were already imported.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import uuid
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ai.scripts.extract_landmarks_from_video import VIDEO_EXT, Extractor, best_window, extract_clip
from ai.training.features import FEATURE_SPEC_VERSION, WINDOW_MS

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "ai" / "dataset" / "external" / "isl-emergency"
WORDS = ("accident", "call", "doctor", "help", "hot", "lose", "pain", "thief")
DATASET = "isl-emergency"
CITATION = ("A Video Dataset of the Hand Gestures of Indian Sign Language Words used in Emergency Situations. "
            "Mendeley Data, V1, doi: 10.17632/2vfdm42337.1. Licence: CC BY 4.0 "
            "(https://creativecommons.org/licenses/by/4.0/). Converted to MediaPipe landmarks by SignBridge; "
            "no video is redistributed.")
SOURCE_MD = f"""# ISL emergency words (landmarks only)

Source: https://data.mendeley.com/datasets/2vfdm42337/1

{CITATION}

Changes: each video was converted to hand and upper-body landmarks with MediaPipe
(the 2-second span with the most hand detections), by
`python -m ai.scripts.import_isl_emergency`. Signer ids are pseudonymous
(`EMG-<n>`), derived from the original file names.
"""


def participant_of(video: Path, inner_root: Path, pattern: re.Pattern[str] | None) -> str:
    """A stable, pseudonymous signer id. With --participant-regex, group 1 of the pattern (matched against the
    path inside the zip); otherwise the first folder below the word folder if there is one, else the first
    number in the file name."""
    rel = video.relative_to(inner_root).as_posix()
    if pattern:
        m = pattern.search(rel)
        if not m:
            raise ValueError(f"--participant-regex does not match {rel}")
        return f"EMG-{m.group(1)}"
    parts = [p for p in Path(rel).parts[:-1] if p.lower() not in WORDS and "crop" not in p.lower()]
    if parts:
        return "EMG-" + re.sub(r"[^A-Za-z0-9]+", "", parts[-1])[:20]
    m = re.search(r"\d+", video.stem)
    return f"EMG-{int(m.group()):02d}" if m else "EMG-unknown"


def word_of(zip_path: Path) -> str | None:
    name = zip_path.stem.lower()
    return next((w for w in WORDS if name.startswith(w)), None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", type=Path, required=True, help="folder with the downloaded <word>_Cropped.zip files")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--participant-regex", default=None,
                    help="regex with one group that identifies the signer in each path inside the zip")
    ap.add_argument("--fps", type=float, default=15.0, help="sampling rate (the browser records at up to 15 FPS)")
    ap.add_argument("--dry-run", action="store_true", help="list videos and detected signers, convert nothing")
    a = ap.parse_args()

    zips = sorted(p for p in a.zips.glob("*.zip") if word_of(p))
    if not zips:
        raise SystemExit(f"no <word>_Cropped.zip files found in {a.zips} (words: {', '.join(WORDS)})")
    raw = [p.name for p in zips if "raw" in p.stem.lower()]
    if raw:
        print(f"note: {raw} are the large uncropped versions; the *_Cropped.zip files are enough")
    pattern = re.compile(a.participant_regex) if a.participant_regex else None
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "SOURCE.md").write_text(SOURCE_MD, encoding="utf-8")
    done = {json.loads(p.read_text(encoding="utf-8"))["id"] for p in a.out.glob("*.json")}

    ex = None if a.dry_run else Extractor(use_pose=True)
    ts = 0
    written = skipped = 0
    per_word: dict[str, Counter[str]] = defaultdict(Counter)
    try:
        for zp in zips:
            label = word_of(zp).upper()  # type: ignore[union-attr]
            with tempfile.TemporaryDirectory(prefix="sb-import-") as tmp, zipfile.ZipFile(zp) as zf:
                videos_in_zip = [n for n in zf.namelist() if Path(n).suffix.lower() in VIDEO_EXT
                                 and not Path(n).name.startswith("._") and "__MACOSX" not in n]
                print(f"== {zp.name}: {len(videos_in_zip)} videos -> {label}")
                for name in videos_in_zip:
                    sid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{DATASET}/{zp.stem}/{name}"))
                    video = Path(tmp) / name
                    participant = participant_of(video, Path(tmp), pattern)
                    per_word[label][participant] += 1
                    if a.dry_run or sid in done:
                        skipped += sid in done
                        continue
                    zf.extract(name, tmp)
                    try:
                        frames, w, h, ts = extract_clip(video, ex, a.fps, ts)
                    except ValueError as exc:
                        print(f"  skip {name}: {exc}")
                        continue
                    finally:
                        video.unlink(missing_ok=True)  # keep at most one video on disk
                    frames = best_window(frames)
                    hands = sum(1 for f in frames if f["lh"] or f["rh"])
                    if len(frames) < 8 or hands / len(frames) < 0.5:
                        print(f"  skip {name}: hands in {hands}/{len(frames)} frames")
                        continue
                    now = datetime.now(timezone.utc).isoformat()
                    sample = {
                        "schema": "signbridge-sample/1", "id": sid, "label": label, "participant_id": participant,
                        "consent": True, "consent_at": now, "recorded_by": None, "created_at": now,
                        "feature_spec": FEATURE_SPEC_VERSION,
                        "metadata": {"width": w, "height": h, "duration_ms": min(WINDOW_MS, frames[-1]["t"]) or WINDOW_MS,
                                     "fps": a.fps, "source": "video", "dataset": DATASET,
                                     "source_file": f"{zp.name}/{name}", "consent_note": CITATION},
                        "annotation": {"quality": "unreviewed", "notes": f"hands in {hands / len(frames):.0%} of frames"},
                        "frames": frames,
                    }
                    (a.out / f"{sid}.json").write_text(json.dumps(sample, separators=(",", ":")), encoding="utf-8")
                    written += 1
    finally:
        if ex:
            ex.close()

    signers = sorted({p for c in per_word.values() for p in c})
    print(f"\nsigners detected: {len(signers)} ({', '.join(signers[:30])}{' ...' if len(signers) > 30 else ''})")
    for word, c in sorted(per_word.items()):
        print(f"  {word:9} {sum(c.values()):3} videos from {len(c)} signers")
    if len(signers) < 10:
        print("warning: fewer signers than the 26 the dataset describes; check the file names and pass "
              "--participant-regex so the train/test split keeps each signer on one side")
    print(f"wrote {written} new sample(s), {skipped} already imported -> {a.out}")


if __name__ == "__main__":
    main()
