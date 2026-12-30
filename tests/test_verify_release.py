"""Small negative controls for the release checks."""

import hashlib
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


def test_report_build_matches_reviewed_text_and_references(tmp_path):
    import re
    import subprocess
    import sys

    from report.detailed import fonts

    try:
        fonts()
    except FileNotFoundError as e:
        pytest.skip(str(e))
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
    assert re.findall(r"^(\d+) bottom ", run.stdout, flags=re.MULTILINE) == list("123456789")
    body = prose.read_text()
    references = prose.with_suffix(".refs").read_text()
    review = (release.ROOT / "docs/writing_review.md").read_text()
    assert hashlib.sha256(body.encode()).hexdigest() in review
    assert {int(x) for x in re.findall(r"\[(\d+)\]", body)} == set(range(1, 26))
    assert re.findall(r"\[(\d+)\]", references) == [str(i) for i in range(1, 26)]
    assert len(set(re.findall(r"https://\S+", references))) == 25
