"""Freeze a train-only inventory and compare it with the original Exp03 retriever."""

import argparse
from collections import defaultdict
from pathlib import Path
import json
import re
import subprocess
import sys
import time

import numpy as np
from rdkit import RDLogger, rdBase

from inventory import freeze, load_metric, make_block, original_inventory
from chemistry import WATER
from retrieve import ARMS, GATES, read_mask, save_run, sha256
from spectra import read_queries, read_train


HERE = Path(__file__).resolve().parent


def permute_blocks(blocks, refs, metric):
    """Permute distinct official identities within families and polarities."""
    result = {}
    for family in sorted({block.family for block in blocks}):
        for polarity in ("+", "-"):
            identity_blocks = defaultdict(list)
            for block in blocks:
                if block.family == family and refs.get((block.key, polarity)):
                    identity = metric(block.smiles)
                    if identity:
                        identity_blocks[identity].append(block)
            # Store one experimental reference identity per official group as a donor.
            pairs = [(key, min(group, key=lambda b: (-len(refs[b.key, polarity]),
                                                      b.name.endswith("-control"), b.key)))
                     for key, group in identity_blocks.items()]
            pairs.sort(key=lambda pair: (pair[1].mass, pair[0]))
            while len(pairs) > 1:
                n = 3 if len(pairs) == 3 else 2
                group, pairs = pairs[:n], pairs[n:]
                for (origin, _), (target, donor) in zip(group, group[1:] + group[:1]):
                    assert origin != target
                    for block in identity_blocks[origin]:
                        assert block.key != donor.key
                        result[block.key, polarity, family] = donor
    return result


def read_panel_args(specifications):
    panels = {}
    for specification in specifications:
        name, separator, location = specification.partition("=")
        if not separator or not re.fullmatch(r"[\w.-]+", name) or name in (".", "..") or name in panels:
            raise ValueError(f"Expected unique name=parquet: {specification!r}")
        panels[name] = Path(location)
    return panels


def read_inventory(path, train_hash, metric_tools):
    data = json.loads(path.read_text(encoding="utf-8"))
    dependencies = {
        "train_sha256": train_hash,
        "protocol_sha256": sha256(HERE / "PROTOCOL.md"),
        "inventory_code_sha256": sha256(HERE / "inventory.py"),
        "metric_code_sha256": sha256(metric_tools / "metric_key.py"),
    }
    if data.get("version") != 1 or any(data.get(k) != v for k, v in dependencies.items()):
        raise ValueError(f"Frozen inventory provenance mismatch: {path}")
    additions = [make_block(r["family"], r["name"], r["smiles"])
                 for r in data["records"] if r["status"] == "included"]
    if len(additions) != data["added"]:
        raise ValueError("Frozen inventory count mismatch")
    return original_inventory() + additions


def summarize_paired(out, panel):
    arms_by_method = {}
    for method in ("original", "extended"):
        folder = out / method / panel
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        records = {}
        with (folder / "predictions.jsonl").open(encoding="utf-8") as detail:
            for line in detail:
                row = json.loads(line)
                records[row["molecule_id"]] = row["arms"]
        arms_by_method[method] = summary, records
    original, original_records = arms_by_method["original"]
    extended, extended_records = arms_by_method["extended"]
    if original["panel_sha256"] != extended["panel_sha256"] or original_records.keys() != extended_records.keys():
        raise ValueError("Cannot compare different panels")
    comp = {"panel": panel, "queries": extended["queries"], "panel_sha256": extended["panel_sha256"]}
    for arm in ARMS:
        result = {}
        comp[arm] = result
        for gate in GATES:
            count = defaultdict(int)
            for name, original_arms in original_records.items():
                values = original_arms[arm]["gates"][gate], extended_records[name][arm]["gates"][gate]
                count[(values[0] > 0, values[1] > 0)] += 1
            result[gate] = {k: count[p] for k, p in (("neither", (False, False)), ("original_only", (True, False)),
                                                    ("extended_only", (False, True)), ("both", (True, True)))}
    (out / f"{panel}_comparison.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")


def score(args, tools):
    started = time.perf_counter()
    spec = read_panel_args(args.queries)
    train_hash = sha256(args.train)
    all_blocks = read_inventory(args.inventory, train_hash, tools)
    active = [block for block in all_blocks if not block.name.endswith("-control")]
    metric = load_metric(tools)
    panels = {name: (path, read_queries(path)) for name, path in spec.items()}
    targets = np.unique([view.mass - block.mass + WATER
                         for _, queries in panels.values() for views in queries.values()
                         for view in views if view.mass > 0 for block in active])
    masked = read_mask(args.mask_keys)
    if len(targets):
        index, refs = read_train(args.train, targets, {b.key for b in all_blocks}, masked)
    else:
        index, refs = {}, {}
    shifted = permute_blocks(all_blocks, refs, metric)
    summary = {
        "version": "extended-v1",
        "train_path": str(args.train.resolve()),
        "train_size": args.train.stat().st_size,
        "train_sha256": train_hash,
        "mask_sha256": {str(path): sha256(path) for path in args.mask_keys},
        "masked_connectivities": len(masked),
        "inventory_sha256": sha256(args.inventory),
        "script_sha256": {p.name: sha256(p) for p in (
            HERE / "run.py", HERE / "inventory.py", HERE.parent / "retrieve.py",
            HERE.parent / "spectra.py", HERE.parent / "chemistry.py")},
        "rdkit": rdBase.rdkitVersion,
        "reference_spectra_indexed": {mode: len(entries) for mode, (_, entries) in index.items()},
        "blocks": [{"name": b.name, "family": b.family, "key": b.key, "smiles": b.smiles,
                    "official_key": metric(b.smiles),
                    "train_refs": {p: len(refs.get((b.key, p), ())) for p in ("+", "-")},
                    "permuted_refs": {p: {"name": selected.name, "key": selected.key,
                                          "official_key": metric(selected.smiles)}
                                      for p in ("+", "-")
                                      if (selected := shifted.get((b.key, p, b.family))) is not None}}
                   for b in all_blocks],
    }
    for name, (path, queries) in panels.items():
        save_run(name, path, queries, active, index, refs, shifted, args.out_dir / "extended" / name, summary)
    print(f"Extended panels completed in {time.perf_counter() - started:.1f}s", flush=True)
    if args.compare_original:
        original = [sys.executable, "-X", "utf8", str(HERE.parent / "retrieve.py"),
                    "--train", str(args.train), "--out-dir", str(args.out_dir / "original")]
        for name, path in spec.items():
            original.extend(["--queries", f"{name}={path}"])
        for path in args.mask_keys:
            original.extend(["--mask-keys", str(path)])
        subprocess.run(original, check=True)
        for panel in panels:
            summarize_paired(args.out_dir, panel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--metric-tools", type=Path)
    parser.add_argument("--inventory", type=Path, default=HERE / "inventory.json")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("freeze")
    run = subparsers.add_parser("run")
    run.add_argument("--queries", action="append", required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--mask-keys", type=Path, action="append", default=[])
    run.add_argument("--compare-original", action="store_true")
    args = parser.parse_args()
    tools = args.metric_tools or (args.train.parent.parent / "tools")
    RDLogger.DisableLog("rdApp.warning")
    if args.command == "freeze":
        report = freeze(args.train, tools, args.inventory)
        print(f"Frozen: {report['added']} additions to {args.inventory}")
    else:
        score(args, tools)


if __name__ == "__main__":
    main()
