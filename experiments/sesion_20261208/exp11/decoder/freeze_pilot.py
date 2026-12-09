"""Freeze both blind FRIGID arms and verify their matched conditions."""

import argparse
import json

from common import HERE, digest
from decode import THRESHOLD, load_input


def verify_inputs(pilot):
    manifest = pilot / "freeze.json"
    source = json.loads(manifest.read_bytes())
    datasets = {}
    for arm in ("real", "control"):
        path = pilot / f"{arm}.npz"
        assert digest(path) == source["arm_hashes"][arm]
        datasets[arm] = load_input(path)
    ids, formulas, real = datasets["real"]
    control_ids, control_formulas, control = datasets["control"]
    expected = [(row["mid"], row["formula"]) for row in source["query_list"]]
    assert list(zip(ids, formulas, strict=True)) == expected
    assert list(zip(control_ids, control_formulas, strict=True)) == expected
    assert len(expected) == 36
    assert (((real >= THRESHOLD) != (control >= THRESHOLD)).any(axis=1)).all()
    return digest(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=("msg-aug",), required=True)
    parser.add_argument("--input-only", action="store_true")
    args = parser.parse_args()
    pilot = HERE.parent / "pilot" / args.checkpoint
    folder = HERE / args.checkpoint
    source_hash = verify_inputs(pilot)
    if args.input_only:
        print(f"Verified 36 matched and distinguishable query pairs: {source_hash}", flush=True)
        return
    results = {}
    conditions = []
    for name in ("real", "control"):
        out = folder / f"pilot_{name}_predictions.jsonl"
        path = pilot / f"{name}.npz"
        receipt = json.loads(out.with_name(out.name + ".receipt.json").read_bytes())
        assert receipt["input_sha256"] == digest(path) and receipt["output_sha256"] == digest(out)
        assert receipt["samples_per_query"] == 128 and receipt["batch_size"] == 16
        ids, formulas, _ = load_input(path)
        decoded = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        expected = list(zip(map(str, ids), map(str, formulas), strict=True))
        assert [(x["molecule_id"], x["formula"]) for x in decoded] == expected
        condition = [receipt[field] for field in ("seed", "weights_sha256", "prior_sha256", "fp_threshold")]
        lengths = [(x["molecule_id"], x.get("target_lengths")) for x in decoded]
        conditions.append((condition, expected, lengths))
        results[name] = dict(input_sha256=receipt["input_sha256"], predictions_sha256=receipt["output_sha256"],
                             queries=len(decoded), attempted=sum(x["attempted"] for x in decoded),
                             valid_decodes=sum(x.get("decoded", 0) for x in decoded),
                             exact_formula_draws=sum(x.get("exact_formula_samples", 0) for x in decoded),
                             unique_candidates_sum=sum(len(x["candidates"]) for x in decoded),
                             with_candidates=sum(bool(x["candidates"]) for x in decoded))
    assert conditions[0] == conditions[1], "Pilot arms diverged in formula, length schedule or seed"
    output = folder / "pilot_freeze.json"
    if output.exists():
        raise ValueError("Pilot receipt already frozen")
    output.write_text(json.dumps(dict(arms=results, shared_condition=conditions[0][0],
                                     pilot_input_freeze_sha256=source_hash, encoder=args.checkpoint,
                                     synthetic_augmentation_overlap="unknown"),
                                 indent=2) + "\n", encoding="utf-8")
    print(results, flush=True)


if __name__ == "__main__":
    main()
