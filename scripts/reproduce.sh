#!/bin/sh
# Execute from the repository root in an isolated Python 3.11 environment.
set -eu
python -m src.experiment.retrieval
python -m src.reranker.linear_train
python -m src.experiment.legacy
python -m src.experiment.evaluate audit retrieval
python -m src.experiment.benchmark --linear --cascade
python -m src.experiment.compare
python -m src.experiment.expand
python -m src.experiment.local_cascade
python -m src.experiment.ods
python scripts/export_trec.py
python -m src.experiment.verify --retrieval-only
if [ "${RUN_QA:-0}" = "1" ]; then
    export QWEN_MODEL="${QWEN_MODEL:-qwen3.8-27b}"
    # Hold the decision fixed unless the user has separately re-evaluated all readers.
    python -c 'from src.experiment.choice import check_selected; from src.experiment.reader import QwenReader; check_selected(QwenReader().model)'
    python -m src.experiment.qa_cache legacy stem linear
    python -m src.experiment.evaluate qa
    python -m src.experiment.rus_qa
    python -m src.experiment.local_cascade --qa
    python -m src.experiment.probe
    python -m src.experiment.verify --with-text --current-only
fi
