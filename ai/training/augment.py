"""Training-time augmentation applied to RAW frames (before feature extraction).

Augmentations simulate what changes between real sessions: camera distance and
position, small rotations, landmark jitter, lower / uneven frame rates (the
browser samples adaptively at 4-12 FPS) and slightly different sign timing.
They are applied only to training samples, never to validation or test data.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Any

Frame = dict[str, Any]


def _transform_points(points: list[list[float]] | None, fn) -> list[list[float]] | None:
    if points is None:
        return None
    return [fn(p) for p in points]


def spatial(frames: list[Frame], rng: random.Random, aspect: float,
            max_rot_deg: float = 8.0, scale_range: tuple[float, float] = (0.88, 1.12),
            max_shift: float = 0.06, jitter: float = 0.002) -> list[Frame]:
    """Rotate / scale / shift the whole scene around the image centre, add jitter."""
    angle = math.radians(rng.uniform(-max_rot_deg, max_rot_deg))
    s = rng.uniform(*scale_range)
    dx, dy = rng.uniform(-max_shift, max_shift), rng.uniform(-max_shift, max_shift)
    cos_a, sin_a = math.cos(angle), math.sin(angle)

    def tf(p: list[float]) -> list[float]:
        # work in aspect-corrected space so rotation is not skewed
        x = (p[0] - 0.5) * aspect
        y = p[1] - 0.5
        xr = (x * cos_a - y * sin_a) * s
        yr = (x * sin_a + y * cos_a) * s
        out = [xr / aspect + 0.5 + dx + rng.gauss(0, jitter), yr + 0.5 + dy + rng.gauss(0, jitter)]
        out.append(p[2] * s if len(p) > 2 else 0.0)
        out.extend(p[3:])
        return out

    result = []
    for f in frames:
        g = dict(f)
        g["lh"] = _transform_points(f.get("lh"), tf)
        g["rh"] = _transform_points(f.get("rh"), tf)
        g["pose"] = _transform_points(f.get("pose"), tf)
        result.append(g)
    return result


def mirror(frames: list[Frame]) -> list[Frame]:
    """Horizontal flip + swap hands (simulates a left-dominant signer).

    Off by default: some ISL signs are not mirror-symmetric in meaning, and the
    dataset should decide whether mirroring is acceptable.
    """
    def fx(p: list[float]) -> list[float]:
        return [1.0 - p[0], p[1], -p[2] if len(p) > 2 else 0.0, *p[3:]]

    swap_pose = [0, 2, 1, 4, 3, 6, 5]  # nose, shoulders, elbows, wrists swapped L/R
    out = []
    for f in frames:
        pose = f.get("pose")
        new_pose = None
        if pose is not None:
            flipped = [fx(p) for p in pose]
            new_pose = [flipped[i] for i in swap_pose]
        out.append({**f, "lh": _transform_points(f.get("rh"), fx), "rh": _transform_points(f.get("lh"), fx),
                    "pose": new_pose})
    return out


def temporal(frames: list[Frame], rng: random.Random, duration_ms: float,
             keep_range: tuple[float, float] = (0.45, 1.0), max_shift_ms: float = 150.0,
             speed_range: tuple[float, float] = (0.9, 1.1)) -> list[Frame]:
    """Drop frames (lower FPS), shift the sign in time and change its speed."""
    if len(frames) < 6:
        return copy.deepcopy(frames)
    keep = rng.uniform(*keep_range)
    kept = [f for f in frames if rng.random() < keep]
    if len(kept) < 5:
        kept = frames[:: max(1, len(frames) // 5)]
    shift = rng.uniform(-max_shift_ms, max_shift_ms)
    speed = rng.uniform(*speed_range)
    mid = duration_ms / 2.0
    out = []
    for f in kept:
        t = (f["t"] - mid) * speed + mid + shift
        if 0.0 <= t <= duration_ms:
            out.append({**f, "t": t})
    return out if len(out) >= 5 else copy.deepcopy(frames)


def hand_dropout(frames: list[Frame], rng: random.Random, p: float = 0.05) -> list[Frame]:
    """Randomly lose a hand detection in a few frames (MediaPipe misses happen)."""
    out = []
    for f in frames:
        g = dict(f)
        if g.get("lh") is not None and rng.random() < p:
            g["lh"] = None
        if g.get("rh") is not None and rng.random() < p:
            g["rh"] = None
        out.append(g)
    return out


def augment_sample(sample: dict[str, Any], rng: random.Random, use_mirror: bool = False) -> dict[str, Any]:
    meta = sample.get("metadata", {})
    aspect = float(meta.get("width", 640)) / float(meta.get("height", 480))
    duration = float(meta.get("duration_ms") or sample["frames"][-1]["t"])
    frames = sample["frames"]
    frames = temporal(frames, rng, duration)
    frames = spatial(frames, rng, aspect)
    frames = hand_dropout(frames, rng)
    if use_mirror and rng.random() < 0.5:
        frames = mirror(frames)
    return {**sample, "frames": frames}
