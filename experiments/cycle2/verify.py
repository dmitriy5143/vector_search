"""Offline checks for the follow-up experiments. No external models or corpora."""

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SUMS = HERE / "SHA256SUMS"
COMMANDS = (
    "transfer.evaluate",
    "transfer.diagnostics",
    "multihop.score",
    "multihop.state_score",
    "multihop.proof_score",
    "longmem.benchmark",
    "longmem.oof",
    "longmem.diagnostics",
    "longmem.full",
    "longmem.adapt",
    "scaling.portable",
    "scaling.portable --device cuda",
    "scaling.diagnostics --verify",
    "scaling.temperature --verify",
    "banks.run",
    "banks.routing",
    "banks.temperature",
    "banks.compact",
    "scan.notebook",
    "scaling.dashboard --verify",
)


def inventory():
    files = sorted(
        p
        for p in HERE.rglob("*")
        if p.is_file()
        and p != SUMS
        and not any(
            name.startswith(".") or name == "__pycache__" for name in p.relative_to(HERE).parts
        )
    )
    for p in files:
        with p.open("rb") as f:
            yield (
                hashlib.file_digest(f, "sha256").hexdigest() + "  " + p.relative_to(HERE).as_posix()
            )


def check():
    count = 0
    for line in SUMS.read_text().splitlines():
        digest, name = line.split("  ", 1)
        p = (HERE / name).resolve()
        if not p.is_relative_to(HERE) or not p.is_file():
            raise ValueError(f"Missing file {name}")
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed file {name}")
        count += 1
        if p.suffix == ".md":
            for ref in re.findall(r"\]\(([^ )]+)", p.read_text()):
                if ref.startswith(("#", "https://", "http://")):
                    continue
                target = (p.parent / unquote(ref.split("#")[0])).resolve()
                if not target.is_relative_to(PROJECT) or not target.exists():
                    raise ValueError(f"Broken link {ref} in {name}")
    if not count:
        raise ValueError("Empty inventory")
    print(f"Checked {count} files and local links", flush=True)


def run(commands):
    env = os.environ.copy()
    env.update(
        HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2"
    )
    for step in commands:
        cmd = [sys.executable, "-m", "experiments.cycle2." + step.split()[0], *step.split()[1:]]
        result = subprocess.run(
            cmd,
            check=False,
            cwd=PROJECT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode:
            print(result.stdout)
            raise RuntimeError(f"Check failed for {step}")
        for line in result.stdout.splitlines():
            if "near ties" in line or "archived accuracy" in line or "local accuracy" in line:
                print(line)
        print("OK", step, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument(
        "--full", action="store_true", help="Recompute metrics using the supplied predictions"
    )
    action.add_argument("--print-checksums", action="store_true")
    args = p.parse_args()
    if args.print_checksums:
        print(*inventory(), sep="\n")
    else:
        check()
        if args.full:
            run(COMMANDS)
