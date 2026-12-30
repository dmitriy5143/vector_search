"""Audit the submitted experiment archive without downloading any models by default."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote

from scripts.final_colab import extract

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "report/SHA256SUMS"
# Each command accepts the frozen results. None of these trains models or calls a server.
OFFLINE = {
    "SberQuAD": (
        "src.experiment.verify",
        "src.experiment.comparison --verify",
        "src.experiment.representation_controls --check",
    ),
    "rus-XQuAD": tuple(
        "src.experiment.xquad" + suffix + " --verify"
        for suffix in (
            "",
            "_controls",
            "_budget",
            "_challenge",
            "_efficiency",
            "_length",
            "_repeat",
        )
    ),
    "EffDL": (
        "scripts.effdl_evidence --check",
        "src.effdl.verify",
        "src.effdl.coverage --verify",
        "src.effdl.transfer --verify",
        "src.effdl.native_bench --verify",
        "src.effdl.xquad_route --verify",
        "src.effdl.route_controls --verify",
    ),
    "Reranking": (
        "src.effdl.gdn_eval --verify",
        "src.effdl.gdn_reading --verify",
        "src.effdl.gdn_risk --verify",
        "scripts.leader_infer --verify",
        "src.effdl.leader_eval --verify",
        "src.effdl.leader_eval --extra --verify",
        "src.effdl.rescue_eval 93 --verify",
        "src.effdl.rescue_eval 166 --verify",
        "src.effdl.rescue_eval sber --verify",
        "scripts.pipeline_audit --verify",
        "scripts.quota_control --verify",
    ),
    "Evidence selection": tuple(
        "scripts." + name + " --verify"
        for name in (
            "memory_ceiling",
            "memory_probe",
            "pool_rank",
            "bridge_pilot",
            "multiq_pairs",
            "multiq_rank",
            "second_pass",
            "assoc_alternatives",
            "assoc_followup",
            "assoc_scores",
            "chain_scores",
            "chain_holdout",
            "chain_prefix",
            "chain_panel",
        )
    ),
    "Colab": tuple(
        f"scripts.colab_verify results/{folder}/gdn_{name}_raw.json"
        for folder in ("colab", "final_gpu")
        for name in ("colab", "qa", "scan")
    )
    + (
        "scripts.final_graph_verify results/final_gpu/final_graph.json",
        "scripts.gpu_joint_verify results/final_gpu/gpu_joint.json",
        "scripts.gpu_joint_verify results/final_gpu/gpu_joint_128.json",
    ),
    "Local RAG": (
        "scripts.final_pipeline_audit --verify",
        "scripts.final_pipeline_control --verify",
    ),
}
# The second tier uses source text, feature caches, E5 and official reference data.
WITH_DATA = {
    "Source checks": (
        "src.experiment.verify --with-text",
        "src.experiment.comparison --verify --with-text",
        "src.effdl.transfer --verify --with-text",
        "src.experiment.xquad --verify --with-text",
        "src.experiment.ods --check",
        "scripts.xquad_blind --verify",
        "scripts.xquad_trec --verify --trec-eval",
        "scripts.audit_xquad --verify --directory .cache/rus-xquad",
        "src.experiment.xquad_diagnostics --verify",
        "src.experiment.xquad_repeat --official --verify",
        "scripts.review_gdn --verify --weights --overlap",
        "scripts.pool_bge --verify",
        "scripts.assoc_multiq --verify",
        "scripts.assoc_musique --verify",
        "scripts.assoc_semantic --verify",
        "scripts.assoc_scores --verify --with-cache",
        "scripts.final_graph_verify results/final_gpu/final_graph.json --check-inputs",
        "scripts.gpu_joint_verify results/final_gpu/gpu_joint.json --with-text",
        "scripts.gpu_joint_verify results/final_gpu/gpu_joint_128.json --with-text",
        "scripts.final_pipeline_audit --verify --with-text",
    )
}


def tracked_checksums(root):
    """Emit the list for review without overwriting the checked-in manifest."""
    listing = (
        subprocess.run(
            [
                "git",
                "ls-files",
                "-z",
                "--",
                "results",
                "output",
                "data",
                "report/build.py",
                "report/detailed.py",
            ],
            cwd=root,
            check=True,
            stdout=subprocess.PIPE,
        )
        .stdout.decode()
        .split("\0")
    )
    for name in sorted(filter(None, listing)):
        with (root / name).open("rb") as f:
            yield f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {name}"


def verify_files(root):
    paths = set()
    for line in (root / MANIFEST).read_text().splitlines():
        digest, name = line.split("  ", 1)
        file = root / name
        if not file.resolve().is_relative_to(root) or name in paths or not file.is_file():
            raise ValueError(f"Missing, invalid or repeated file: {name}")
        with file.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")
        paths.add(name)
    if not paths:
        raise ValueError("Empty manifest")
    return paths


def verify_links(root):
    for doc in (root / "README.md", *(root / "docs").glob("*.md"), root / "data/README.md"):
        for relative in re.findall(r"\]\(([^ )]+)", doc.read_text()):
            if "://" in relative or relative.startswith(("#", "mailto:")):
                continue
            target = (doc.parent / unquote(relative.split("#")[0])).resolve()
            if not target.is_relative_to(root) or not target.exists():
                raise ValueError(f"Broken local link in {doc.name}: {relative}")


def verify_notebook(root):
    notebook = json.loads((root / "output/ODS_RAG_GPU.ipynb").read_text())
    folder = root / "results/final_gpu"
    with tempfile.TemporaryDirectory() as tmp:
        names = extract(notebook, Path(tmp))
        if len(names) != 6 or names != {p.name for p in folder.glob("*.json")}:
            raise ValueError("Incomplete set of Colab results")
        for name in names:
            if (Path(tmp) / name).read_bytes() != (folder / name).read_bytes():
                raise ValueError(f"Colab output disagrees with {name}")


def verify_scores(root):
    def read(name):
        return json.loads((root / "results" / (name + ".json")).read_text())

    audit = read("xquad_audit")
    primary = read("xquad_challenge")["methods"]
    repeat = read("xquad_repeat")
    leader = read("effdl/rescue_93")["fresh"]["methods"]
    if repeat["primary"]["changed_top10"] or len(audit["runs"]) != 35:
        raise ValueError("Incomplete audit or different top-10 in blind replay")
    comparisons = [(k, primary[k]) for k in ("wide", "primary", "adaptive", "forward", "mini100")]
    comparisons.extend((k, repeat[k]) for k in ("primary", "forward"))
    comparisons.extend((f"rescue93_{k}", leader[k]) for k in ("gdn", "mha"))
    comparisons.append(("all93_pool2", leader["control"]))
    quota = read("effdl/quota_control")["methods"]
    for tag, name in (
        ("gdn_full", "gdn_full"),
        ("gdn_compact", "gdn_compact"),
        ("forward_full", "all_full"),
    ):
        comparisons.append((tag, quota[name]))
    for tag, record in comparisons:
        row = audit["runs"][tag]
        if round(row["recall1"] * audit["queries"]) != record["correct"] or not math.isclose(
            row["ndcg10"], record.get("metrics", record)["ndcg10"], rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError(f"TREC and experiment metrics disagree: {tag}")
    proof = read("chains/proof_test")
    win = proof["strict_comparisons"]["zero"]
    scores = proof["scores"]
    gain = scores["graph_contrast"]["tight_all"] - scores["zero"]["tight_all"]
    if gain != win["wins"] - win["losses"] or not math.isclose(gain / proof["n"], win["delta"]):
        raise ValueError("ProofWriter strict comparison disagrees with per-method totals")
    return primary["primary"]["ndcg10"], gain


def run(groups):
    failures = []
    count = 0
    for label, commands in groups.items():
        print(f"{label} ({len(commands)})", flush=True)
        for command in commands:
            count += 1
            args = [sys.executable, "-m", *command.split()]
            result = subprocess.run(
                args,
                check=False,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if result.returncode:
                failures.append(command)
                print(f"FAILED python -m {command}\n{result.stdout[-1800:]}", file=sys.stderr)
    if failures:
        raise SystemExit(f"{len(failures)} of {count} checks failed")
    print(f"{count} experiment checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Recompute archived results offline")
    parser.add_argument(
        "--with-data",
        action="store_true",
        help="Also use original datasets and local features. Requires pytrec_eval and may fetch pinned public data.",
    )
    parser.add_argument("--list", action="store_true", help="List commands without executing them")
    parser.add_argument(
        "--print-checksums",
        action="store_true",
        help="Print a fresh inventory of tracked deliverables from a Git working tree for manual review",
    )
    args = parser.parse_args()
    if args.print_checksums:
        print("\n".join(tracked_checksums(ROOT)))
        return
    groups = OFFLINE | WITH_DATA if args.with_data else OFFLINE
    if args.list:
        for commands in groups.values():
            for cmd in commands:
                print("python -m", cmd)
        return
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("The experiment checks require assertions enabled")
    count = len(verify_files(ROOT))
    verify_links(ROOT)
    verify_notebook(ROOT)
    score, gain = verify_scores(ROOT)
    print(
        f"{count} files verified. Primary nDCG@10 {score:.6f}, ProofWriter vs zero {gain:+d} questions."
    )
    if args.full or args.with_data:
        run(groups)


if __name__ == "__main__":
    main()
