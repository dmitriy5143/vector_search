"""Rebuild the standalone HTML and validate the numeric MultiQ drilldown."""

import csv
import json
from html.parser import HTMLParser

import pytest

from scripts import assoc_dashboard as page


class Inspect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.remote = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            self.ids.append(values["id"])
        for attr in ("src", "href", "action", "poster", "srcset"):
            if attr in values:
                self.remote.append((tag, attr, values[attr]))


def test_output_rebuilds_without_external_requests():
    html = page.OUTPUT.read_text()
    assert html == page.render()
    assert "__ASSOC_DATA__" not in html and "default-src 'none'" in html
    assert "fetch(" not in html and "https://" not in html and "http://" not in html
    inspect = Inspect()
    inspect.feed(html)
    assert not inspect.remote
    assert len(inspect.ids) == len(set(inspect.ids))
    assert {"dataset", "series", "model", "filter", "ledger", "number", "auditCount"} <= set(
        inspect.ids
    )
    embedded = json.loads(html.split("const data=", 1)[1].split(";\n", 1)[0])
    assert embedded == page.payload()


def test_numeric_audit_covers_identical_251_rows_and_all_conditions():
    data = page.payload()
    assert set(data) == {"primary", "online", "semantic", "no_links"}
    ids = {x["row_0"] for x in data["primary"]["multiq"]["audit"]}
    assert len(ids) == 251
    for series, datasets in data.items():
        assert ("musique" in datasets) == (series != "semantic")
        for task, report in datasets.items():
            ref = report["scores"]["initial"]["all5"]
            assert ref == (714 if task == "multiq" else 833)
            for model in page.MODELS:
                entry = report["scores"][model]
                assert len(entry["individual"]) == 3
                assert entry["all5"] == ref + entry["recovered"] - entry["lost"]
            assert report["outside"] == (91 if task == "multiq" else 0)
        rows = datasets["multiq"]["audit"]
        assert {row["row_0"] for row in rows} == ids
        for row in rows:
            for field in row.values():
                if isinstance(field, list):
                    assert all(isinstance(v, int) for v in field)
                else:
                    assert isinstance(field, int)


def test_reject_inconsistent_csv(tmp_path):
    with (page.ROOT / "multiq_audit.csv").open(newline="") as stream:
        table = csv.DictReader(stream)
        row = next(r for r in table if r["initial_status"] == "fixable")
    row["gdn2"] = str(1 - int(row["gdn2"]))
    file = tmp_path / "altered.csv"
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match="hit flag"):
        page._audit(file, {})
