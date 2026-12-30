"""Release checks and cross-checks of the submitted ODS manuscript."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import verify_release as release


def test_manifest_rejects_missing_stale_or_repeated_outputs(tmp_path):
    file = tmp_path / "raw"
    file.write_bytes(b"saved")
    manifest = tmp_path / release.MANIFEST
    manifest.parent.mkdir()
    line = hashlib.sha256(file.read_bytes()).hexdigest() + "  raw\n"
    manifest.write_text(line)
    assert release.verify_files(tmp_path) == {"raw"}
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        release.verify_files(tmp_path)
    file.write_bytes(b"saved")
    manifest.write_text(line * 2)
    with pytest.raises(ValueError, match="repeated"):
        release.verify_files(tmp_path)
    file.unlink()
    with pytest.raises(ValueError, match="Missing"):
        release.verify_files(tmp_path)


def test_release_metrics_and_local_links():
    release.verify_links(release.ROOT)
    ndcg, recovered = release.verify_scores(release.ROOT)
    assert ndcg == pytest.approx(0.9931215272617938)
    assert recovered == 20


def test_command_catalog_is_runnable_and_disjoint():
    seen = set()
    for commands in (release.OFFLINE | release.WITH_DATA).values():
        for cmd in commands:
            module, *args = cmd.split()
            assert (release.ROOT / Path(*module.split("."))).with_suffix(".py").is_file()
            assert not {"--write", "--train", "--live"}.intersection(args)
            assert cmd not in seen
            seen.add(cmd)


@pytest.fixture(scope="module")
def manuscript(tmp_path_factory):
    from report.detailed import fonts

    try:
        fonts()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    tmp_path = tmp_path_factory.mktemp("ods")
    prose = tmp_path / "draft.txt"
    pdf = tmp_path / "report.pdf"
    run = subprocess.run(
        [sys.executable, "report/build.py", "--output", pdf, "--prose", prose],
        cwd=release.ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert pdf.read_bytes().startswith(b"%PDF-")
    return run.stdout, prose.read_text(), prose.with_suffix(".refs").read_text()


def test_report_build_matches_reviewed_text_and_references(manuscript):
    log, body, references = manuscript
    pages = re.findall(r"^(\d+) bottom ", log, flags=re.MULTILINE)
    assert list(map(int, pages)) == list(range(1, 14))
    review = (release.ROOT / "docs/writing_review.md").read_text()
    assert hashlib.sha256(body.encode()).hexdigest() in review
    ids = list(map(int, re.findall(r"\[(\d+)\]", references)))
    assert len(ids) >= 25
    assert ids == list(range(1, len(ids) + 1))
    cited = set()
    for first, last in re.findall(r"\[(\d+)(?:[–-](\d+))?\]", body):
        lo, hi = int(first), int(last or first)
        assert 1 <= lo <= hi <= len(ids)
        cited.update(range(lo, hi + 1))
    assert cited == set(ids)
    urls = re.findall(r"https://\S+", references)
    assert len(urls) == len(set(urls)) == len(ids)


@pytest.fixture(scope="module")
def table_rows(manuscript):
    # Keep cells on the same row. A value from another experiment must not satisfy a check.
    _, body, _ = manuscript
    return [
        tuple("".join(cell.split()).replace(",", ".") for cell in line.split(" | ")[1:])
        for line in body.splitlines()
        if " | " in line
    ]


def _result(name):
    return json.loads((release.ROOT / "results" / f"{name}.json").read_text())


def test_report_separates_primary_and_exploratory_xquad_runs(table_rows):
    audit = _result("xquad_audit")
    for tag, calls in (
        ("primary", _result("xquad_repeat")["calls"]),
        ("rescue93_gdn", _result("effdl/rescue_93")["fresh"]["calls"]),
    ):
        scores = audit["runs"][tag]
        hits = round(scores["recall1"] * audit["queries"])
        expected = (str(calls), str(hits), f"{scores['ndcg10']:.6f}")
        assert expected in table_rows, (tag, expected)


def test_report_compares_strict_proofwriter_scores_at_the_same_cutoff(table_rows):
    chains = _result("chains/scores")
    test = _result("chains/proof_test")["scores"]
    for method in ("graph_contrast", "graph_attention"):
        counts = [
            chains[task]["scores"][method]["all"]
            for task in ("multiq", "musique", "external", "proof")
        ]
        counts.append(test[method]["tight_all"])
        assert tuple(map(str, counts)) in table_rows, (method, counts)


def test_report_separates_search_and_end_to_end_time(table_rows):
    variants = _result("final_pipeline/summary")["variants"]
    for stage in ("search", "wall"):
        a, b = (variants[key]["time_s"][stage] for key in ("standard", "compressed"))
        expected = (f"{a:.3f}", f"{b:.3f}", f"{a / b:.3f}×")
        assert expected in table_rows, (stage, expected)
