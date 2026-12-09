"""Select the added conjugation blocks from the official CASMI train."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chemistry import Block, HEMIACETAL, blocks, formula_mass
from retrieve import sha256
from spectra import OFFSETS


SUGARS = {
    "xylopyranose": "O[C@H]1OC[C@@H](O)[C@H](O)[C@H]1O",
    "xylofuranose": "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H]1O",
    "ribopyranose": "O[C@H]1OC[C@@H](O)[C@@H](O)[C@H]1O",
    "ribofuranose": "OC[C@H]1O[C@@H](O)[C@H](O)[C@H]1O",
    "arabinopyranose": "O[C@H]1OC[C@H](O)[C@@H](O)[C@H]1O",
    "arabinofuranose": "OC[C@H]1O[C@@H](O)[C@@H](O)[C@H]1O",
    "fucopyranose": "C[C@@H]1O[C@H](O)[C@@H](O)[C@H](O)[C@H]1O",
    "rhamnopyranose": "C[C@@H]1O[C@H](O)[C@H](O)[C@H](O)[C@H]1O",
    "6-deoxyhexofuranose": "C[C@H](O)[C@H]1O[C@@H](O)[C@H](O)[C@@H]1O",
    "2-deoxyribofuranose": "OC[C@H]1O[C@@H](O)C[C@H]1O",
    "2-deoxyhexopyranose": "OC[C@H]1O[C@@H](O)C[C@@H](O)[C@@H]1O",
    "hexuronopyranose": "O=C(O)[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
    "hexuronofuranose": "O=C(O)[C@H](O)[C@H]1O[C@@H](O)[C@H](O)[C@@H]1O",
}
PHENOLS = {
    "4-hydroxybenzoic-acid": "O=C(O)c1ccc(O)cc1",
    "salicylic-acid": "O=C(O)c1ccccc1O",
    "protocatechuic-acid": "O=C(O)c1ccc(O)c(O)c1",
    "gentisic-acid": "O=C(O)c1cc(O)ccc1O",
    "gallic-acid": "O=C(O)c1cc(O)c(O)c(O)c1",
    "vanillic-acid": "COc1cc(C(=O)O)ccc1O",
    "syringic-acid": "COc1cc(C(=O)O)cc(OC)c1O",
    "orsellinic-acid": "Cc1cc(O)cc(O)c1C(=O)O",
    "everninic-acid": "Cc1cc(OC)cc(O)c1C(=O)O",
    "beta-orsellinic-acid": "Cc1c(O)c(C)cc(O)c1C(=O)O",
    "p-coumaric-acid": "O=C(O)/C=C/c1ccc(O)cc1",
    "caffeic-acid": "O=C(O)/C=C/c1ccc(O)c(O)c1",
    "ferulic-acid": "COc1cc(/C=C/C(=O)O)ccc1O",
    "sinapic-acid": "COc1cc(/C=C/C(=O)O)cc(OC)c1O",
    "dihydrocaffeic-acid": "O=C(O)CCc1ccc(O)c(O)c1",
    "phloroglucinol": "Oc1cc(O)cc(O)c1",
    "orcinol": "Cc1cc(O)cc(O)c1",
    "catechol": "Oc1ccccc1O",
    "resorcinol": "Oc1cccc(O)c1",
    "hydroquinone": "Oc1ccc(O)cc1",
    "methyl-orcellinate": "COC(=O)c1c(C)cc(O)cc1O",
    "ethyl-orcellinate": "CCOC(=O)c1c(C)cc(O)cc1O",
}
PHENOL = Chem.MolFromSmarts("[c]-[OX2H1]")
BENZOATE = Chem.MolFromSmarts("[c]-[CX3](=[OX1])-[OX2H1]")
PHENYLPROPANOATE = Chem.MolFromSmarts("[c]-[CX3,CX4]~[CX3,CX4]-[CX3](=[OX1])-[OX2H1]")
VALID_FORMULA = re.compile(r"C\d*H\d*O\d*")
QUOTA = {"hydroxybenzoate": 8, "phenylpropanoate": 8, "other_phenol": 8}


def load_metric(tools):
    sys.path.insert(0, str(tools.resolve()))
    from metric_key import metric_key
    return lru_cache(maxsize=100_000)(metric_key)


def make_block(family, name, smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid inventory seed: {name}")
    if family == "glycoside" and not mol.HasSubstructMatch(HEMIACETAL):
        raise ValueError(f"Sugar seed lacks a cyclic hemiacetal: {name}")
    return Block(family, name, mol, Chem.MolToInchiKey(mol)[:14],
                 Chem.MolToSmiles(mol), Descriptors.ExactMolWt(mol))


def original_inventory():
    return blocks()


def read_counts(train, seed_keys):
    counts = defaultdict(Counter)
    sources = defaultdict(set)
    adducts = defaultdict(Counter)
    columns = ["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib",
               "adduct", "precursor_mz", "num_peaks"]
    for batch in pq.ParquetFile(train).iter_batches(columns=columns, batch_size=80_000):
        for row in batch.to_pylist():
            key, smiles = row["inchikey14"], row["normalized_smiles"]
            offset = OFFSETS.get(row["adduct"])
            if not key or not smiles or offset is None or (row["num_peaks"] or 0) < 3:
                continue
            formula = row["molecular_formula"] or ""
            if key not in seed_keys and not VALID_FORMULA.fullmatch(formula):
                continue
            mass = formula_mass(formula)
            measured = row["precursor_mz"]
            if mass is None or measured is None or abs(measured - offset - mass) > max(0.035, mass * 75e-6):
                continue
            if key not in seed_keys and not 90 <= mass <= 240:
                continue
            counts[key][smiles] += 1
            sources[key].add(row["ingest_lib"])
            adducts[key][row["adduct"][-1]] += 1
    return counts, sources, adducts


def phenolic_class(mol):
    if (mol is None or len(Chem.GetMolFrags(mol)) != 1
            or Chem.GetFormalCharge(mol) or not mol.HasSubstructMatch(PHENOL)):
        return None
    rings = mol.GetRingInfo().AtomRings()
    if (len(rings) != 1 or len(rings[0]) != 6
            or any(not mol.GetAtomWithIdx(i).GetIsAromatic()
                   or mol.GetAtomWithIdx(i).GetAtomicNum() != 6 for i in rings[0])):
        return None
    if mol.HasSubstructMatch(BENZOATE):
        return "hydroxybenzoate"
    if mol.HasSubstructMatch(PHENYLPROPANOATE):
        return "phenylpropanoate"
    return "other_phenol"


def select(train, metric):
    original = original_inventory()
    seeded = [make_block(family, name, smiles)
              for family, rows in (("glycoside", SUGARS), ("ester", PHENOLS))
              for name, smiles in rows.items()]
    counts, sources, adducts = read_counts(train, {b.key for b in seeded + original})
    seen = {(b.family, metric(b.smiles)) for b in original if not b.name.endswith("-control")}
    records = []
    chosen = []

    def push(block, provenance):
        metric_key = metric(block.smiles)
        identity = (block.family, metric_key)
        if not metric_key:
            reason = "invalid_metric_key"
        elif identity in seen:
            reason = "represented_official_connectivity"
        elif not counts.get(block.key):
            reason = "no_supported_train_spectrum"
        else:
            reason = "included"
            seen.add(identity)
            chosen.append(block)
        records.append(dict(family=block.family, name=block.name, smiles=block.smiles, key=block.key,
                            metric_key=metric_key, status=reason, provenance=provenance,
                            train_spectra=sum(counts.get(block.key, {}).values()),
                            train_libraries=len(sources.get(block.key, ())),
                            train_polarities=dict(adducts.get(block.key, {}))))
        return reason == "included"

    for block in seeded:
        push(block, "chemistry_seed")
    automatic = Counter()
    keys = sorted(counts, key=lambda k: (-sum(counts[k].values()), -len(sources[k]), k))
    for key in keys:
        if automatic == QUOTA:
            break
        normalized = min(counts[key], key=lambda s: (-counts[key][s], s))
        mol = Chem.MolFromSmiles(normalized)
        span = phenolic_class(mol)
        if not span or automatic[span] >= QUOTA[span]:
            continue
        if ("ester", metric(normalized)) in seen or Chem.MolToInchiKey(mol)[:14] != key:
            continue
        block = make_block("ester", f"train-{span}-{key}", normalized)
        if push(block, span):
            automatic[span] += 1
    return chosen, records


def freeze(train, metric_tools, out):
    metric = load_metric(metric_tools)
    chosen, records = select(train, metric)
    artifact = {
        "version": 1,
        "train_sha256": sha256(train),
        "protocol_sha256": sha256(Path(__file__).with_name("PROTOCOL.md")),
        "inventory_code_sha256": sha256(Path(__file__)),
        "metric_code_sha256": sha256(metric_tools / "metric_key.py"),
        "added": len(chosen),
        "records": records,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
        f.write("\n")
    return artifact
