"""Generate the offline Russian experiment explorer from checked numeric summaries."""

import argparse
import json
from pathlib import Path

from scripts.chain_config import OUT

PAGE = Path("output/chain_memory.html")


def render():
    def read(name):
        return json.loads((OUT / (name + ".json")).read_text())

    reports = read("scores")
    reports["proof_test"] = read("proof_test")
    content = json.dumps(
        {"reports": reports, "prefix": read("prefix")}, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text().replace("/*DATA*/", content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    html = render()
    if args.verify:
        if PAGE.read_text() != html:
            raise ValueError("Rebuild experiment panel")
    else:
        PAGE.write_text(html)
