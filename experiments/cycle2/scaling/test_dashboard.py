"""Regression checks for the self-contained HTML and the series it distinguishes."""

import json
from hashlib import sha256
from pathlib import Path

from experiments.cycle2.scaling import dashboard


def test_dashboard_matches_logs_and_has_no_external_resources():
    page = (dashboard.HERE / "dashboard.html").read_text()
    assert page == dashboard.render()
    assert "default-src 'none'" in page
    assert "http://" not in page and "https://" not in page
    raw = page.split('<script type="application/json" id="payload">')[1].split("</script>")[0]
    data = json.loads(raw)
    assert len(data["sources"]) == 9
    for name, digest in data["sources"].items():
        assert sha256((dashboard.HERE.parent / name).read_bytes()).hexdigest() == digest


def test_dashboard_separates_streams_and_hardware():
    data = dashboard.load_data()
    root = Path(__file__).parent
    i = data["lengths"].index(64)
    level = data["accuracy"]["unique"][i]["gdn2"]["accuracy"]
    calibration = data["temperature"]["unique"][i]["gdn2"]["accuracy"]
    bank = data["banks"]["unique_exact"]["accuracy"]["gdn2_16"]
    assert len({level, calibration, bank}) == 3
    for device in ("cuda", "cpu"):
        summary = json.loads((root / f"{device}_summary.json").read_text())
        for row in summary:
            j = data["lengths"].index(row["length"])
            timing = data["bench"][device][row["mode"]][j][row["method"]]
            assert round(timing["write"], 6) == round(row["write_ms"], 6)
            assert round(timing["read"], 6) == round(row["read_us"], 6)
            assert timing["state"] * 1024 == row["state_bytes"]
    assert data["compact"]["unique"]["state_bytes"] == 17 * 1024


def test_scan_panel_checks_each_pair_and_uses_its_own_scope():
    root = Path(__file__).parent.parent / "scan"
    raw = json.loads((root / "cuda.json").read_text())
    overview = dashboard.load_data()["scan"]
    assert len(overview["lengths"]) == 4 and overview["batches"] == (1, 16)
    for row in raw["rows"]:
        mode, batch, length = row["mode"], str(row["batch"]), row["length"]
        result = overview["rows"][mode][batch][overview["lengths"].index(length)]
        assert result["check"]["queries"] == row["batch"] * 16
        assert result["median_us"]["attention"] == sorted(row["us"]["attention"])[7]
        for stage in ("total", "scan"):
            pairs = zip(row["us"]["torch_" + stage], row["us"]["triton_" + stage], strict=True)
            assert result[stage + "_speedup"] == sorted(a / b for a, b in pairs)[7]
