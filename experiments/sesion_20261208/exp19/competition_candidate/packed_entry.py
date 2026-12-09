"""Use frozen parent spectra for the Exp19 runtime, including all selected windows."""
import json

import pandas as pd

from packed_overlay import apply_packed, load_bank


def run_packed(args, rt, require_complete=True):
    if rt["rdBase"].rdkitVersion != "2026.03.3" or not args.tail:
        raise ValueError("Unexpected RDKit version or policy")
    scans = pd.read_parquet(args.query, columns=rt["QUERY_FIELDS"])
    base = pd.read_csv(args.base, dtype=str, keep_default_na=False)
    if (list(base) != ["molecule_id", "smiles"] or not base.molecule_id.is_unique
            or not scans.spectrum_id.is_unique or set(scans.molecule_id) != set(base.molecule_id)
            or not base.smiles.str.split(";").str.len().between(1,25).all()):
        raise ValueError("Unexpected query or ranking schema")
    parent = rt["metadata"](args.ice_structure_data)
    manifest = args.ice_package/"bank.json"
    cert = json.loads(manifest.read_bytes())
    if any(rt["digest"](args.ice_structure_data/n) != v for n,v in cert["source_catalogue"].items()):
        raise ValueError("The simulated bank and the parent catalogue disagree")
    bank, valid, attempted = load_bank(args.ice_package, parent, rt, require_complete)
    queries = rt["prepared_queries"](scans, args.repo)
    isdb, choices, status, ranks = rt["choose"](queries, base, parent, args.lotus, True)
    result, stats = apply_packed(base, queries, bank, valid, attempted, rt, isdb, choices, status, ranks)
    assert result.molecule_id.equals(base.molecule_id)
    different = result.smiles.ne(base.smiles)
    changes = dict(zip(result.loc[different, "molecule_id"], result.loc[different, "smiles"], strict=True))
    assert len(changes) == stats["changed"]
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output/"submission.csv"
    output.write_bytes(result.to_csv(index=False,lineterminator="\n").encode() if changes else args.base.read_bytes())
    changes_file = args.output/"promotions.json"
    rt["write_json"](changes_file,changes)
    receipt = dict(**stats, query_sha256=rt["digest"](args.query), base_sha256=rt["digest"](args.base),
                   output_sha256=rt["digest"](output), promotions_sha256=rt["digest"](changes_file),
                   bank_sha256=rt["digest"](manifest), complete_original_catalogue=cert["complete_original_catalogue"])
    rt["write_json"](args.output/"receipt.json",receipt)
    print("Exp19 compact", json.dumps(receipt), flush=True)
