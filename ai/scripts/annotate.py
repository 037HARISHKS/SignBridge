"""Command-line annotation of recorded samples.

    .venv/bin/python -m ai.scripts.annotate list [--label HELLO] [--participant P01]
    .venv/bin/python -m ai.scripts.annotate mark <sample-id> --quality bad --notes "hand out of frame"
    .venv/bin/python -m ai.scripts.annotate relabel <sample-id> --label THANK-YOU

The same operations are available in the web app (Recognition Studio -> Dataset).
Samples marked quality=bad are excluded from training but kept on disk.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from ai.training.dataset import DEFAULT_RAW_DIR, DEFAULT_VOCAB, iter_sample_files, load_vocabulary, read_sample, \
    vocabulary_labels


def find(raw_dir: Path, sample_id: str) -> Path:
    for p in iter_sample_files(raw_dir):
        if p.name.startswith(sample_id):
            return p
    raise SystemExit(f"sample {sample_id} not found under {raw_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--label")
    ls.add_argument("--participant")
    mk = sub.add_parser("mark")
    mk.add_argument("sample_id")
    mk.add_argument("--quality", choices=["ok", "bad", "unreviewed"], required=True)
    mk.add_argument("--notes", default=None)
    rl = sub.add_parser("relabel")
    rl.add_argument("sample_id")
    rl.add_argument("--label", required=True)
    a = ap.parse_args()

    if a.cmd == "list":
        for p in iter_sample_files(a.raw_dir):
            s = read_sample(p)
            if (a.label and s["label"] != a.label) or (a.participant and s["participant_id"] != a.participant):
                continue
            ann = s.get("annotation", {})
            print(f"{s['id']}  {s['label']:<12} {s['participant_id']:<8} frames={len(s['frames']):<3} "
                  f"quality={ann.get('quality', 'unreviewed'):<10} {ann.get('notes') or ''}")
        return

    path = find(a.raw_dir, a.sample_id)
    sample = read_sample(path)
    if a.cmd == "relabel":
        allowed = vocabulary_labels(load_vocabulary(DEFAULT_VOCAB))
        if a.label not in allowed:
            raise SystemExit(f"{a.label} is not in the vocabulary")
        sample["label"] = a.label
    else:
        sample.setdefault("annotation", {})["quality"] = a.quality
        if a.notes is not None:
            sample["annotation"]["notes"] = a.notes
    sample.setdefault("annotation", {})["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(sample, separators=(",", ":")), encoding="utf-8")
    print(f"updated {path.name}")


if __name__ == "__main__":
    main()
