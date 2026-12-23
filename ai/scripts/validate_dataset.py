"""Validate the recorded dataset and print a coverage report.

    .venv/bin/python -m ai.scripts.validate_dataset [--raw-dir DIR] [--csv out.csv]

Checks schema, consent, labels against the vocabulary, landmark shapes,
timestamps, duplicate ids and hand visibility, then shows how many samples
each sign has per participant against the collection target.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ai.training.dataset import (DEFAULT_RAW_DIR, DEFAULT_VOCAB, load_dataset, load_vocabulary, summarize,
                                 vocabulary_labels)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    ap.add_argument("--no-vocab", action="store_true")
    ap.add_argument("--target-reps", type=int, default=5, help="target repetitions per participant and sign")
    ap.add_argument("--csv", type=Path, default=Path("ai/dataset/processed/dataset_report.csv"))
    a = ap.parse_args()

    report = load_dataset(a.raw_dir, None if a.no_vocab else a.vocab)
    print(f"files: {report.total_files}  valid: {len(report.valid)}  errors: {len(report.errors)}  "
          f"excluded (quality=bad): {report.excluded_bad_quality}  warnings: {len(report.warnings)}")
    for e in report.errors:
        print("ERROR  ", e)
    for w in report.warnings:
        print("WARN   ", w)
    if not report.valid:
        print("\nNo valid samples yet. Record signs in the Recognition Studio (Collect tab).")
        return

    s = summarize(report.valid)
    labels = sorted(s["per_label"]) if a.no_vocab else vocabulary_labels(load_vocabulary(a.vocab))
    parts = sorted(s["per_participant"])
    df = pd.DataFrame(0, index=labels, columns=parts, dtype=int)
    for label, row in s["label_participant_matrix"].items():
        for p, n in row.items():
            df.loc[label, p] = n
    df["total"] = df.sum(axis=1)
    df["meets_target"] = (df[parts] >= a.target_reps).all(axis=1)
    pd.set_option("display.width", 200)
    print(f"\nSamples per sign and participant (target: {a.target_reps} reps each):\n")
    print(df.to_string())
    ready = int(df.loc[[lbl for lbl in labels if not lbl.startswith("_")], "meets_target"].sum())
    print(f"\nsigns meeting target for every participant: {ready} / {len([lbl for lbl in labels if not lbl.startswith('_')])}"
          f"   participants: {len(parts)}")
    if len(parts) < 3:
        print("NOTE: fewer than 3 participants -> a fully participant-independent train/val/test split is not possible.")
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.csv)
    print(f"report written to {a.csv}")


if __name__ == "__main__":
    main()
