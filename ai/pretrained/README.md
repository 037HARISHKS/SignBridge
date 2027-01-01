# Built-in starter models

Models in this folder ship with the repository, so a fresh install recognises
some signs before anyone has recorded data. They are trained **only** on public
datasets converted to landmarks in `ai/dataset/external/` (see each dataset's
`SOURCE.md` for the licence and attribution).

- The server uses the newest model here **only while no model has been trained
  on this machine** (`ai/models/`). Training your own model replaces it at once;
  deleting your models falls back to it.
- Rebuild it after importing a dataset:
  `python -m ai.training.train --pretrained` (writes `ai/pretrained/isl-starter-<date>/`).
- Your own training (`scripts/train.sh`, `scripts\train.cmd`) also uses the
  public datasets by default, so your model keeps these signs and adds yours.
  Pass `--no-external` to train on your own recordings only.
