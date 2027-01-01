"""Dataset loading, validation and participant-independent splitting."""

from __future__ import annotations

import gzip
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .features import FEATURE_SPEC_VERSION, N_HAND, N_POSE

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = ROOT / "ai" / "dataset" / "raw"
DEFAULT_EXTERNAL_DIR = ROOT / "ai" / "dataset" / "external"  # public datasets converted to landmarks (in git)
DEFAULT_VOCAB = ROOT / "ai" / "dataset" / "annotations" / "vocabulary.json"
DEFAULT_SPLITS = ROOT / "ai" / "dataset" / "processed" / "splits.json"
SAMPLE_SCHEMA = "signbridge-sample/1"
BACKGROUND_LABEL = "_background"


@dataclass
class ValidationReport:
    total_files: int = 0
    valid: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    excluded_bad_quality: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def load_vocabulary(path: Path = DEFAULT_VOCAB) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def vocabulary_labels(vocab: dict[str, Any], include_special: bool = True) -> list[str]:
    labels = [s["gloss"] for s in vocab["signs"]]
    if include_special:
        labels += [s["gloss"] for s in vocab.get("special_labels", [])]
    return labels


def iter_sample_files(raw_dir: Path = DEFAULT_RAW_DIR) -> Iterator[Path]:
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return
    for p in sorted(raw_dir.rglob("*")):
        if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".json.gz")):
            yield p


def read_sample(path: Path) -> dict[str, Any]:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def _check_points(points: Any, n: int, dims: int) -> bool:
    if points is None:
        return True
    if not isinstance(points, list) or len(points) != n:
        return False
    for p in points:
        if not isinstance(p, list) or len(p) < dims:
            return False
        if not all(isinstance(v, (int, float)) for v in p):
            return False
    return True


def validate_sample(sample: dict[str, Any], allowed_labels: set[str] | None = None) -> list[str]:
    """Return a list of problems (empty if the sample is usable)."""
    problems: list[str] = []
    if sample.get("schema") != SAMPLE_SCHEMA:
        problems.append(f"schema is {sample.get('schema')!r}, expected {SAMPLE_SCHEMA!r}")
    for key in ("id", "label", "participant_id", "frames"):
        if key not in sample:
            problems.append(f"missing '{key}'")
    if problems:
        return problems
    if sample.get("consent") is not True:
        problems.append("participant consent not recorded")
    if allowed_labels is not None and sample["label"] not in allowed_labels:
        problems.append(f"label {sample['label']!r} not in vocabulary")
    if sample.get("feature_spec") not in (None, FEATURE_SPEC_VERSION):
        problems.append(f"recorded for feature spec {sample.get('feature_spec')}, current is {FEATURE_SPEC_VERSION}")
    frames = sample["frames"]
    if not isinstance(frames, list) or len(frames) < 5:
        problems.append("fewer than 5 frames")
        return problems
    last_t = -1.0
    for i, f in enumerate(frames):
        t = f.get("t")
        if not isinstance(t, (int, float)) or t < last_t:
            problems.append(f"frame {i}: timestamps must be non-decreasing numbers")
            break
        last_t = t
        if not _check_points(f.get("lh"), N_HAND, 3) or not _check_points(f.get("rh"), N_HAND, 3):
            problems.append(f"frame {i}: hand landmarks must be 21 x [x, y, z]")
            break
        if not _check_points(f.get("pose"), N_POSE, 3):
            problems.append(f"frame {i}: pose must be {N_POSE} x [x, y, z, visibility]")
            break
    meta = sample.get("metadata", {})
    if not meta.get("width") or not meta.get("height"):
        problems.append("metadata.width/height missing (needed for aspect correction)")
    return problems


def load_dataset(raw_dir: Path | list[Path] = DEFAULT_RAW_DIR, vocab_path: Path | None = DEFAULT_VOCAB,
                 include_bad: bool = False, min_hand_ratio: float = 0.3) -> ValidationReport:
    """Load and validate every sample under ``raw_dir`` (one folder or several)."""
    allowed = set(vocabulary_labels(load_vocabulary(vocab_path))) if vocab_path else None
    report = ValidationReport()
    seen_ids: set[str] = set()
    dirs = raw_dir if isinstance(raw_dir, (list, tuple)) else [raw_dir]
    for path in (p for d in dirs for p in iter_sample_files(d)):
        report.total_files += 1
        try:
            sample = read_sample(path)
        except (OSError, json.JSONDecodeError) as exc:
            report.errors.append(f"{path.name}: unreadable ({exc})")
            continue
        problems = validate_sample(sample, allowed)
        if problems:
            report.errors.append(f"{path.name}: " + "; ".join(problems))
            continue
        if sample["id"] in seen_ids:
            report.errors.append(f"{path.name}: duplicate sample id {sample['id']}")
            continue
        seen_ids.add(sample["id"])
        if sample.get("annotation", {}).get("quality") == "bad" and not include_bad:
            report.excluded_bad_quality += 1
            continue
        frames = sample["frames"]
        ratio = sum(1 for f in frames if f.get("lh") or f.get("rh")) / len(frames)
        if ratio < min_hand_ratio and sample["label"] != BACKGROUND_LABEL:
            report.warnings.append(f"{path.name}: hands visible in only {ratio:.0%} of frames")
        report.valid.append(sample)
    return report


def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
    by_label = Counter(s["label"] for s in samples)
    by_participant = Counter(s["participant_id"] for s in samples)
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for s in samples:
        matrix[s["label"]][s["participant_id"]] += 1
    return {
        "num_samples": len(samples),
        "num_labels": len(by_label),
        "num_participants": len(by_participant),
        "per_label": dict(sorted(by_label.items())),
        "per_participant": dict(sorted(by_participant.items())),
        "label_participant_matrix": {k: dict(v) for k, v in sorted(matrix.items())},
    }


@dataclass
class Split:
    train: list[str]
    val: list[str]
    test: list[str]
    strategy: str
    participants: dict[str, list[str]]
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "participants": self.participants, "warnings": self.warnings,
                "train": self.train, "val": self.val, "test": self.test}


def make_split(samples: list[dict[str, Any]], seed: int = 42, test_participants: list[str] | None = None,
               val_participants: list[str] | None = None) -> Split:
    """Participant-independent split: no participant appears in more than one split.

    * >= 3 participants: whole participants go to test / val / train.
    * 2 participants: one participant is the test set; validation is a random
      20% of the other participant's samples (validation is then NOT
      participant-independent -- reported as a warning).
    * 1 participant: participant-independent evaluation is impossible; samples
      are split per label (60/20/20) and a loud warning is attached.
    """
    rng = random.Random(seed)
    parts = sorted({s["participant_id"] for s in samples})
    by_part: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        by_part[s["participant_id"]].append(s)
    warnings: list[str] = []

    if len(parts) >= 3:
        shuffled = parts[:]
        rng.shuffle(shuffled)
        n_test = max(1, round(len(parts) * 0.2))
        n_val = max(1, round(len(parts) * 0.2))
        labels_of = {p: {s["label"] for s in by_part[p]} for p in parts}

        def hold_out(pool: list[str], n: int, keep: list[str]) -> list[str]:
            """Pick up to n participants whose every sign is also performed by someone left in training,
            so no sign disappears from training (e.g. one person's own recordings mixed with a public dataset)."""
            chosen: list[str] = []
            for p in pool:
                if len(chosen) == n:
                    break
                rest = [q for q in keep if q != p and q not in chosen]
                covered = set().union(*(labels_of[q] for q in rest)) if rest else set()
                if labels_of[p] <= covered:
                    chosen.append(p)
            return chosen

        test_p = test_participants or hold_out(shuffled, n_test, shuffled)
        remaining = [p for p in shuffled if p not in test_p]
        val_p = val_participants or hold_out(remaining, n_val, remaining)
        train_p = [p for p in remaining if p not in val_p]
        if not test_p or not val_p:
            warnings.append("Some signs are performed by only one participant, so no signer could be held out "
                            "for " + ("test" if not test_p else "validation") + " without losing a sign.")
        only_train = sorted(set().union(*(labels_of[p] for p in train_p))
                            - set().union(set(), *(labels_of[p] for p in test_p)))
        if only_train and test_p:
            warnings.append(f"No held-out signer for {only_train}: these signs have no test score.")
        if not train_p:
            raise ValueError("participant split left no training participants")
        ids = lambda ps: [s["id"] for p in ps for s in by_part[p]]  # noqa: E731
        split = Split(ids(train_p), ids(val_p), ids(test_p), "participant-independent",
                      {"train": sorted(train_p), "val": sorted(val_p), "test": sorted(test_p)})
    elif len(parts) == 2:
        test_p = test_participants or [parts[rng.randrange(2)]]
        train_p = [p for p in parts if p not in test_p]
        pool = by_part[train_p[0]][:]
        rng.shuffle(pool)
        n_val = max(1, int(len(pool) * 0.2))
        warnings.append("Only 2 participants: validation samples come from the training participant, "
                        "so validation scores are optimistic. Test scores are participant-independent.")
        split = Split([s["id"] for s in pool[n_val:]], [s["id"] for s in pool[:n_val]],
                      [s["id"] for s in by_part[test_p[0]]], "participant-independent-test",
                      {"train": train_p, "val": train_p, "test": test_p})
    elif len(parts) == 1:
        warnings.append("Only 1 participant: evaluation is participant-DEPENDENT and will overestimate "
                        "real-world accuracy. Collect data from more signers before reporting results.")
        by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in samples:
            by_label[s["label"]].append(s)
        train, val, test = [], [], []
        for label in sorted(by_label):
            group = by_label[label][:]
            rng.shuffle(group)
            n = len(group)
            n_test = max(1, round(n * 0.2)) if n >= 3 else 0
            n_val = max(1, round(n * 0.2)) if n >= 3 else 0
            test += [s["id"] for s in group[:n_test]]
            val += [s["id"] for s in group[n_test:n_test + n_val]]
            train += [s["id"] for s in group[n_test + n_val:]]
        split = Split(train, val, test, "participant-dependent", {"train": parts, "val": parts, "test": parts})
    else:
        raise ValueError("dataset is empty")

    split.warnings.extend(warnings)
    train_labels = {s["label"] for s in samples if s["id"] in set(split.train)}
    for name, ids_ in (("val", split.val), ("test", split.test)):
        missing = {s["label"] for s in samples if s["id"] in set(ids_)} - train_labels
        if missing:
            split.warnings.append(f"{name} contains labels never seen in training: {sorted(missing)}")
    return split


def save_split(split: Split, path: Path = DEFAULT_SPLITS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.to_json(), indent=2), encoding="utf-8")


def load_split(path: Path = DEFAULT_SPLITS) -> Split:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return Split(d["train"], d["val"], d["test"], d["strategy"], d["participants"], d.get("warnings", []))
