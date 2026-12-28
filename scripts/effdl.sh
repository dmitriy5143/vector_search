#!/bin/sh
# From the repository root with requirements-research.txt installed.
# Reuses the released core rankings. No Qwen server or BGE inference is needed.
set -eu
for path in results/retrieval_top10.npz results/local_cascade.npz data/questions64.jsonl; do
    if [ ! -s "$path" ]; then
        echo "Missing $path. Restore the released inputs or run scripts/reproduce.sh for rankings." >&2
        exit 1
    fi
done

# Rebuild only the training pool used to mine hard negatives on a clean checkout.
if [ ! -s .cache/train.npz ]; then
    python - <<'PY'
from src.experiment.data import download
from src.experiment.encoder import Encoder
from src.experiment.retrieval import prepare

download()
prepare("train", Encoder())
PY
fi

python -m src.effdl.features --short
python -m src.effdl.train
python -m src.effdl.evaluate
python -m src.effdl.matched
python -m src.effdl.coverage
python -m src.effdl.documents
python -m src.effdl.profile
python -m src.effdl.synthetic
python -m src.effdl.verify --with-masks
