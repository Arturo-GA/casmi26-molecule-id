"""Combine checksummed experimental tree extracts while forbidding repeated inputs."""

import argparse
import json
from pathlib import Path
import shutil

from trees import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    sources = {}
    extracts = {}
    for path in args.inputs:
        report = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        assert report["trees_sha256"] == digest(path)
        assert not set(sources).intersection(report["inputs"])
        sources.update(report["inputs"])
        extracts[path.name] = report["trees_sha256"]
    pending = args.output.with_suffix(".tmp")
    with pending.open("wb") as output:
        for path in args.inputs:
            with path.open("rb") as src:
                shutil.copyfileobj(src, output)
    pending.replace(args.output)
    report = dict(inputs=sources, extracts=extracts, trees_sha256=digest(args.output), path=args.output.name)
    args.output.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
