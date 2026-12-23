"""Create a participant-independent train/val/test split and save it.

    .venv/bin/python -m ai.scripts.split_dataset [--test P03] [--val P02]

The split is stored in ai/dataset/processed/splits.json for reproducibility.
(Training creates its own split with the same algorithm and seed and saves it
next to the model.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai.training.dataset import DEFAULT_RAW_DIR, DEFAULT_SPLITS, DEFAULT_VOCAB, load_dataset, make_split, save_split


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    ap.add_argument("--out", type=Path, default=DEFAULT_SPLITS)
    ap.add_argument("--test", default=None, help="comma-separated participant ids for the test split")
    ap.add_argument("--val", default=None, help="comma-separated participant ids for the validation split")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    report = load_dataset(a.raw_dir, a.vocab)
    if not report.valid:
        raise SystemExit("no valid samples")
    split = make_split(report.valid, seed=a.seed,
                       test_participants=a.test.split(",") if a.test else None,
                       val_participants=a.val.split(",") if a.val else None)
    save_split(split, a.out)
    print(json.dumps({"strategy": split.strategy, "participants": split.participants,
                      "sizes": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
                      "warnings": split.warnings}, indent=2))


if __name__ == "__main__":
    main()
