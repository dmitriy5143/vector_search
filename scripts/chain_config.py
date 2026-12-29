"""Shared model order and fixed selection budgets for the chain experiments."""

from pathlib import Path

MODELS = (
    "mlp",
    "attention",
    "gdn",
    "gdn2",
    "contrast",
    "graph",
    "graph_contrast",
    "score_only",
    "graph_mlp",
    "graph_attention",
)
STEPS = {"multiq": 5, "musique": 5, "external": 10, "proof": 8}
CONTROLS = ("zero", "last", "plain_gates")
OUT = Path("results/chains")
