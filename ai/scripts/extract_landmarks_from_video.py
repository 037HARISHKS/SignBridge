"""Convert existing sign videos (e.g. a licensed ISL dataset) into SignBridge samples.

    pip install -r ai/requirements-video.txt        # OpenCV + MediaPipe (optional extras)
    .venv/bin/python -m ai.scripts.extract_landmarks_from_video \\
        --videos /data/INCLUDE/Greetings --label-from parent --participant P-INC01 --out ai/dataset/raw

Uses the SAME MediaPipe Tasks models as the browser (hand_landmarker.task,
pose_landmarker_lite.task from frontend/public/models/mediapipe) and the same
raw frame format, so extracted samples and browser-recorded samples are
interchangeable. Frames are processed in VIDEO mode on the unmirrored image,
matching the browser convention (handedness = the signer's own hand).

Each clip becomes one sample: the clip is sampled at --fps, and if it is longer
than the model window (2 s) the most active 2-second span (most hand detections)
is kept. Only landmarks are written; no video or images are stored.

Only use data you are licensed to use, and set --consent-note to record the
basis (e.g. the dataset licence).
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ai.training.features import FEATURE_SPEC_VERSION, SPEC, WINDOW_MS

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "frontend" / "public" / "models" / "mediapipe"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def _r(v: float) -> float:
    return round(float(v), 5)


class Extractor:
    def __init__(self, use_pose: bool = True):
        try:
            import mediapipe as mp  # noqa: F401
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise SystemExit("mediapipe is not installed: pip install -r ai/requirements-video.txt") from exc
        hand_path = MODEL_DIR / "hand_landmarker.task"
        pose_path = MODEL_DIR / "pose_landmarker_lite.task"
        if not hand_path.exists():
            raise SystemExit(f"{hand_path} missing: run `npm run assets` in frontend/")
        self.vision = vision
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_path)), running_mode=vision.RunningMode.VIDEO,
            num_hands=2, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5))
        self.pose = None
        if use_pose and pose_path.exists():
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(pose_path)), running_mode=vision.RunningMode.VIDEO,
                num_poses=1))

    def close(self) -> None:
        self.hand.close()
        if self.pose:
            self.pose.close()

    def frame(self, rgb, ts_ms: int, t_rel: float) -> dict:
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.hand.detect_for_video(image, ts_ms)
        hands = []
        for lms, handed in zip(res.hand_landmarks, res.handedness):
            hands.append({"pts": [[_r(p.x), _r(p.y), _r(p.z)] for p in lms], "label": handed[0].category_name})
        lh = rh = None
        if len(hands) == 2 and hands[0]["label"] == hands[1]["label"]:
            a, b = sorted(hands, key=lambda h: h["pts"][0][0])  # signer's right hand is on the image's left
            rh, lh = a["pts"], b["pts"]
        else:
            for h in hands:
                if h["label"] == "Left":
                    lh = h["pts"]
                elif h["label"] == "Right":
                    rh = h["pts"]
        pose = None
        if self.pose:
            pr = self.pose.detect_for_video(image, ts_ms)
            if pr.pose_landmarks:
                lm = pr.pose_landmarks[0]
                pose = [[_r(lm[k].x), _r(lm[k].y), _r(lm[k].z), _r(lm[k].visibility or 0.0)] for k in SPEC["pose_indices"]]
        return {"t": round(t_rel, 1), "lh": lh, "rh": rh, "pose": pose}


def extract_clip(path: Path, ex: Extractor, fps: float, ts_offset: int) -> tuple[list[dict], int, int, int]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("cannot open video")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(src_fps / fps))
    frames, idx = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            t_rel = idx / src_fps * 1000.0
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(ex.frame(rgb, ts_offset + int(t_rel), t_rel))
        idx += 1
    cap.release()
    return frames, width, height, ts_offset + int(idx / src_fps * 1000.0) + 1000


def best_window(frames: list[dict], window_ms: float = WINDOW_MS) -> list[dict]:
    """Keep the window_ms span with the most hand detections; re-base time to 0."""
    if not frames or frames[-1]["t"] <= window_ms:
        return frames
    best_start, best_count = frames[0]["t"], -1
    for f in frames:
        start = f["t"]
        if start + window_ms > frames[-1]["t"] + 1:
            break
        count = sum(1 for g in frames if start <= g["t"] <= start + window_ms and (g["lh"] or g["rh"]))
        if count > best_count:
            best_start, best_count = start, count
    out = [dict(g, t=round(g["t"] - best_start, 1)) for g in frames if best_start <= g["t"] <= best_start + window_ms]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, required=True, help="folder of video files (searched recursively)")
    ap.add_argument("--out", type=Path, default=ROOT / "ai" / "dataset" / "raw")
    ap.add_argument("--label", default=None, help="fixed label for every clip")
    ap.add_argument("--label-from", choices=["parent", "stem"], default="parent",
                    help="derive the label from the parent folder or file name (upper-cased)")
    ap.add_argument("--participant", required=True, help="pseudonymous participant/signer id for these clips")
    ap.add_argument("--consent-note", default="", help="basis for using the data, e.g. 'INCLUDE, CC BY 4.0'")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--no-pose", action="store_true")
    a = ap.parse_args()

    paths = sorted(p for p in a.videos.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if not paths:
        raise SystemExit(f"no videos found under {a.videos}")
    a.out.mkdir(parents=True, exist_ok=True)
    ex = Extractor(use_pose=not a.no_pose)
    ts = 0
    written = 0
    try:
        for p in paths:
            label = a.label or (p.parent.name if a.label_from == "parent" else p.stem).upper().replace(" ", "-")
            try:
                frames, w, h, ts = extract_clip(p, ex, a.fps, ts)
            except ValueError as exc:
                print(f"skip {p.name}: {exc}")
                continue
            frames = best_window(frames)
            if len(frames) < 5:
                print(f"skip {p.name}: too short")
                continue
            ratio = sum(1 for f in frames if f["lh"] or f["rh"]) / len(frames)
            sample = {
                "schema": "signbridge-sample/1", "id": str(uuid.uuid4()), "label": label,
                "participant_id": a.participant, "consent": True,
                "consent_at": datetime.now(timezone.utc).isoformat(), "recorded_by": None,
                "created_at": datetime.now(timezone.utc).isoformat(), "feature_spec": FEATURE_SPEC_VERSION,
                "metadata": {"width": w, "height": h, "duration_ms": min(WINDOW_MS, frames[-1]["t"]) or WINDOW_MS,
                             "fps": a.fps, "source": "video", "source_file": p.name, "consent_note": a.consent_note},
                "annotation": {"quality": "unreviewed", "notes": f"hands in {ratio:.0%} of frames"},
                "frames": frames,
            }
            (a.out / f"{sample['id']}.json").write_text(json.dumps(sample, separators=(",", ":")), encoding="utf-8")
            written += 1
            print(f"{p.name}: {label} -> {len(frames)} frames, hands {ratio:.0%}")
    finally:
        ex.close()
    print(f"wrote {written} sample(s) to {a.out}")


if __name__ == "__main__":
    main()
