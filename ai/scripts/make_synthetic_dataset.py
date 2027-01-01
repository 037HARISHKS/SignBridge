"""Generate a SYNTHETIC landmark dataset for automated pipeline tests.

!!! This is NOT Indian Sign Language data. !!!
Labels are named SYN_00, SYN_01, ... and every sample has
``metadata.synthetic = true``. The data exists only to verify that recording
format -> features -> training -> ONNX export -> browser inference all work. A
model trained on it is meaningless on real webcam input and is marked
"synthetic" everywhere in the UI.

Each synthetic class is a procedurally generated hand trajectory + hand shape;
each synthetic "participant" has a different body position, size, speed and
noise level, so participant-independent splitting can be exercised.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import uuid
from pathlib import Path

POSE_REST = [(0.5, 0.25), (0.62, 0.45), (0.38, 0.45), (0.66, 0.62), (0.34, 0.62), (0.6, 0.75), (0.4, 0.75)]
FINGER_BASES = [(-0.35, -0.25), (-0.2, -0.95), (0.0, -1.0), (0.2, -0.92), (0.38, -0.8)]  # thumb..pinky


def make_hand(wrist: tuple[float, float], size: float, curls: list[float], rotation: float,
              rng: random.Random, noise: float) -> list[list[float]]:
    """21 landmarks from a toy kinematic hand (MediaPipe ordering)."""
    pts = [(0.0, 0.0, 0.0)]
    cos_r, sin_r = math.cos(rotation), math.sin(rotation)
    for f, (bx, by) in enumerate(FINGER_BASES):
        curl = curls[f]
        x, y = bx, by
        direction = math.atan2(by, bx)
        seg = 0.45 if f else 0.4
        for _j in range(4):
            if _j > 0:
                direction += curl * 0.9
                x += math.cos(direction) * seg
                y += math.sin(direction) * seg
            pts.append((x, y, -0.05 * _j * (1 + curl)))
    out = []
    for x, y, z in pts:
        xr, yr = x * cos_r - y * sin_r, x * sin_r + y * cos_r
        out.append([round(wrist[0] + xr * size + rng.gauss(0, noise), 5),
                    round(wrist[1] + yr * size * 1.33 + rng.gauss(0, noise), 5),
                    round(z * size, 5)])
    return out


def class_params(k: int) -> dict:
    r = random.Random(1000 + k)
    return {
        "fx": r.choice([0.5, 1.0, 1.5, 2.0]), "fy": r.choice([0.5, 1.0, 1.5]),
        "phase": r.uniform(0, 2 * math.pi), "ax": r.uniform(0.04, 0.12), "ay": r.uniform(0.03, 0.1),
        "cx": r.uniform(-0.12, 0.12), "cy": r.uniform(-0.05, 0.25),
        "curls": [r.choice([-0.1, 0.2, 0.6, 1.1]) for _ in range(5)],
        "rotation": r.uniform(-0.6, 0.6), "two_handed": r.random() < 0.4,
    }


def make_sample(k: int, participant: str, prof: dict, rng: random.Random, duration: float = 2000.0) -> dict:
    cp = class_params(k)
    fps = rng.uniform(11, 18)
    t, frames = 0.0, []
    start, end = rng.uniform(150, 400), rng.uniform(1600, 1850)
    while t <= duration:
        pose = [[round(x * prof["scale"] + prof["dx"], 5), round(y * prof["scale"] + prof["dy"], 5), 0.0, 0.99]
                for x, y in POSE_REST]
        cx = (pose[1][0] + pose[2][0]) / 2
        cy = (pose[1][1] + pose[2][1]) / 2
        sw = abs(pose[1][0] - pose[2][0])
        frame = {"t": round(t, 1), "lh": None, "rh": None, "pose": pose}
        if start <= t <= end:
            u = (t - start) / 1000.0 * prof["speed"]
            wx = cx + (cp["cx"] + cp["ax"] * math.sin(2 * math.pi * cp["fx"] * u + cp["phase"])) * sw * 3
            wy = cy + (cp["cy"] + cp["ay"] * math.cos(2 * math.pi * cp["fy"] * u)) * sw * 3
            curls = [c + rng.gauss(0, 0.05) for c in cp["curls"]]
            # subject's right hand appears on the image's left side (unmirrored camera)
            frame["rh"] = make_hand((wx, wy), 0.07 * prof["scale"], curls, cp["rotation"], rng, prof["noise"])
            if cp["two_handed"]:
                frame["lh"] = make_hand((2 * cx - wx, wy), 0.07 * prof["scale"], curls, -cp["rotation"], rng,
                                        prof["noise"])
            if rng.random() < 0.03:
                frame["rh"] = None
        frames.append(frame)
        t += 1000.0 / fps * rng.uniform(0.8, 1.2)
    return {
        "schema": "signbridge-sample/1", "id": str(uuid.UUID(int=rng.getrandbits(128))), "label": f"SYN_{k:02d}",
        "participant_id": participant, "consent": True, "consent_at": "synthetic", "recorded_by": None,
        "created_at": "synthetic", "feature_spec": "fs-1",
        "metadata": {"width": 640, "height": 480, "fps": round(fps, 2), "duration_ms": duration, "synthetic": True,
                     "source": "ai/scripts/make_synthetic_dataset.py"},
        "annotation": {"quality": "ok", "notes": "synthetic"},
        "frames": frames,
    }


def generate(out_dir: Path, classes: int = 6, participants: int = 4, reps: int = 6, seed: int = 7) -> int:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in range(participants):
        prof = {"scale": rng.uniform(0.85, 1.15), "dx": rng.uniform(-0.06, 0.06), "dy": rng.uniform(-0.04, 0.04),
                "speed": rng.uniform(0.85, 1.15), "noise": rng.uniform(0.001, 0.004)}
        for k in range(classes):
            for _ in range(reps):
                s = make_sample(k, f"SYN-P{p + 1:02d}", prof, rng)
                (out_dir / f"{s['id']}.json").write_text(json.dumps(s, separators=(",", ":")), encoding="utf-8")
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("ai/dataset/synthetic"))
    ap.add_argument("--classes", type=int, default=6)
    ap.add_argument("--participants", type=int, default=4)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    n = generate(a.out, a.classes, a.participants, a.reps, a.seed)
    print(f"wrote {n} SYNTHETIC samples to {a.out} (not ISL data)")


if __name__ == "__main__":
    main()
