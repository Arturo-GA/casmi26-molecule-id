"""Run the embedded submission cell against synthetic Parquet and policy fixtures."""

from collections import defaultdict
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, Descriptors

from build import HERE, UPSTREAM

sys.path.insert(0, str(HERE.parent))
from chemistry import PROTON, WATER, blocks, component_fragments, products
from evaluate_rescues import evaluate, key
from retrieve import free_masses, ion_masses
from spectra import close_indices
from apply_conjugates import read_csv, update_submission


def expected_bytes(rows):
    # Fixtures contain no field requiring quoting.
    return ("molecule_id,smiles\n" + "".join(f"{mid},{smiles}\n" for mid, smiles in rows)).encode()


def verify_policy(folder):
    full = ["C" * length for length in range(1, 26)]
    stereo = ("C[C@@H](O)CCl", "C[C@H](O)CCl")
    tests = [
        ("full", full, [(1, "CC"), (1, "CN"), (1, "CO"), (2, "CS")],
         sorted(("CN", "CO"), key=key) + ["CS"]),
        ("short", ["CC"], [(1, stereo[1]), (1, stereo[0]), (2, "CC")], [min(stereo)]),
        ("first_tie_fails", ["CC"], [(1, "CO"), (1, "CS"), (1, "CN"), (1, "CF"), (2, "CCl")], []),
        ("later_tie_fails", full, [(1, "CCl"), (2, "CO"), (2, "CS"), (2, "CN")], ["CCl"]),
        ("tautomer", ["Oc1ccccn1"], [(1, "O=c1cccc[nH]1")], []),
        ("abstains", ["C"], [], []),
    ]
    base_rows, wanted, labels, candidates = [], [], [], []
    proposals = defaultdict(list)
    for mid, base, offered, accepted in tests:
        base_rows.append((mid, ";".join(base)))
        wanted.append((mid, ";".join(base[:25-len(accepted)] + accepted)))
        labels.append(dict(molecule_id=mid, truth_metric_key=key("O" + "C" * (len(labels) + 40))))
        for rank, smiles in offered:
            proposals[mid].append(dict(rank=rank, smiles=smiles))
            candidates.append(dict(molecule_id=mid, arm="dual", rank=rank, smiles=smiles))
    baseline = pd.DataFrame(base_rows, columns=["molecule_id", "smiles"])
    reference = evaluate(pd.DataFrame(labels), baseline, pd.DataFrame(candidates), ["dual"])
    reference = reference[reference.rule.eq("tail")].set_index("molecule_id").final_keys
    for mid, smiles in wanted:
        assert reference[mid] == ";".join(key(s) for s in smiles.split(";")), mid
    path = folder / "policy.csv"
    path.write_bytes(expected_bytes(base_rows))
    changed = update_submission(path, read_csv(path), proposals)
    assert changed == 3 and path.read_bytes() == expected_bytes(wanted)
    before = path.read_bytes()
    assert update_submission(path, read_csv(path), {}) == 0 and path.read_bytes() == before
    return changed


def fixture(folder):
    parent = Chem.MolFromSmiles("O=C(O)/C=C/c1ccc(O)c(O)c1")
    block = next(b for b in blocks() if b.name == "tyrosine")
    a_smiles = Chem.MolToSmiles(parent)
    a_mass = Descriptors.ExactMolWt(parent)
    exact = a_mass + block.mass - WATER
    [(expected, molecule, endpoints)] = list(products(parent, block))

    a_peaks = set(np.round(free_masses(a_smiles) + PROTON, 6))
    b_peaks = set(np.round(free_masses(block.smiles) + PROTON, 6))
    a_only = sorted(p for p in a_peaks - b_peaks if 55 <= p < a_mass + PROTON - 0.05)[:2]
    b_only = sorted(p for p in b_peaks - a_peaks if 55 <= p < block.mass + PROTON - 0.05)[:2]
    assert len(a_only) == len(b_only) == 2
    free = ion_masses(np.concatenate((free_masses(a_smiles), free_masses(block.smiles))), (PROTON,))
    linked = component_fragments(molecule, endpoints) + PROTON
    residual = [float(peak) for i, peak in enumerate(linked)
                if i not in close_indices(linked, free) and 55 <= peak < exact + PROTON - 50]
    assert residual

    def spectrum(precursor, mz):
        return dict(precursor_mz=precursor, adduct="[M+H]+",
                    ms2_mzs=mz, ms2_normalized_intensities=[1.0] * len(mz))

    train = []
    for structure, mass, peaks in ((parent, a_mass, a_only), (block.mol, block.mass, b_only)):
        train.append(dict(spectrum(mass + PROTON, peaks), inchikey14=Chem.MolToInchiKey(structure)[:14],
                          normalized_smiles=Chem.MolToSmiles(structure),
                          molecular_formula=rdMolDescriptors.CalcMolFormula(structure)))
    test = [dict(spectrum(exact + PROTON, a_only + b_only + residual), molecule_id="positive", spectrum_id="s1"),
            dict(spectrum(exact + PROTON, a_only + residual), molecule_id="no_b", spectrum_id="s2")]
    pq.write_table(pa.Table.from_pylist(train), folder / "train.parquet")
    pq.write_table(pa.Table.from_pylist(test), folder / "test.parquet")
    baseline = ";".join("C" * n for n in range(1, 26))
    (folder / "sample_submission.csv").write_bytes(expected_bytes([("positive", ""), ("no_b", "")]))
    (folder / "submission.csv").write_bytes(expected_bytes([("positive", baseline), ("no_b", baseline)]))
    wanted = [("positive", ";".join(baseline.split(";")[:24] + [expected])), ("no_b", baseline)]
    return expected_bytes(wanted)


def main():
    original = json.loads(next(UPSTREAM.glob("*.ipynb")).read_bytes())
    candidate = HERE / "kernel" / "casmi26-conjugate-tail.ipynb"
    notebook = json.loads(candidate.read_bytes())
    assert notebook["cells"][:-1] == original["cells"]
    for i, cell in enumerate(notebook["cells"], 1):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{candidate.name} cell {i}", "exec")
    metadata = json.loads(candidate.with_name("kernel-metadata.json").read_bytes())
    source_metadata = json.loads((UPSTREAM / "kernel-metadata.json").read_bytes())
    for field in ["kernel_sources", "competition_sources", "dataset_sources", "model_sources"]:
        assert metadata[field] == source_metadata[field]
    source = notebook["cells"][-1]["source"]
    with TemporaryDirectory(prefix="verify-", dir=HERE) as directory:
        folder = Path(directory)
        policy_changes = verify_policy(folder)
        wanted = fixture(folder)
        cell = compile(source, "embedded-conjugate-tail", "exec")
        states = dict(COMP=folder, ROOT=folder, RUN_PIPELINE=True, PIPELINE_DONE=True)
        existing = (folder / "submission.csv").read_bytes()
        exec(cell, dict(states, IS_RERUN=False))
        assert (folder / "submission.csv").read_bytes() == existing
        exec(cell, dict(states, IS_RERUN=True))
        final = (folder / "submission.csv").read_bytes()
        assert final == wanted
        assert sorted(path.name for path in folder.iterdir()) == [
            "policy.csv", "sample_submission.csv", "submission.csv", "test.parquet", "train.parquet"]
    report = dict(policy_fixture_rows=6, policy_rows_changed=policy_changes, parquet_fixture_rows=2,
                  notebook_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                  notebook_fixture_sha256=hashlib.sha256(final).hexdigest(),
                  upstream_cells_unchanged=True, unchanged_abstention=True, visible_cell_noop=True)
    (HERE / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
