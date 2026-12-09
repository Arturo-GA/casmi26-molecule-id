"""Build a fixed structure catalogue from non-NP rows of public Enveda train."""
import argparse
import csv
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")

    table = pq.read_table(args.train, columns=["normalized_smiles", "ingest_lib"])
    eligible = table.filter(pc.not_equal(table["ingest_lib"], "enveda-np-examples"))
    smiles = sorted(s for s in pc.unique(eligible["normalized_smiles"]).to_pylist() if s)
    print(f"{len(smiles)} input SMILES", flush=True)
    structures = {}
    for value in smiles:
        if "." in value:
            continue
        molecule = Chem.MolFromSmiles(value)
        if molecule is None or Chem.GetFormalCharge(molecule):
            continue
        Chem.RemoveStereochemistry(molecule)
        key = Chem.MolToSmiles(molecule)
        structures[key] = rdMolDescriptors.CalcExactMolWt(molecule)
    destination = args.output.with_suffix(".tmp")
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["smiles", "exact_mass"])
        writer.writerows(sorted(structures.items(), key=lambda pair: (pair[1], pair[0])))
    destination.replace(args.output)
    print(f"{len(structures)} unique neutral structures written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
