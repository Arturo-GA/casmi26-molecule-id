"""Estimate the coverage of test-independent formula caches under a common cost proxy."""

from collections import Counter
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem

from fetch import ROOT, HERE

FORMULA = re.compile(r"(?:[A-Z][a-z]?\d*)+")
ATOM = re.compile(r"([A-Z][a-z]?)(\d*)")
TABLE = Chem.GetPeriodicTable()


def mono_mass(formula):
    return sum(TABLE.GetMostCommonIsotopeMass(element) * int(count or 1) for element, count in ATOM.findall(formula))


def build():
    source = ROOT / "research_wide/catalogue_inputs"
    public = pd.read_parquet(source / "natural_products.parquet", columns=["formula", "ik14"])[["formula", "ik14"]]
    chunks = [public.dropna()]
    with ZipFile(source / "coconut_csv_lite-12-2026.zip") as z, z.open("coconut_csv_lite-12-2026.csv") as f:
        for group in pd.read_csv(f, chunksize=80000, usecols=["molecular_formula", "standard_inchi_key", "formal_charge", "canonical_smiles"]):
            group = group[group.formal_charge.eq(0) & ~group.canonical_smiles.str.contains(r"\.", na=True)].dropna()
            chunks.append(pd.DataFrame(dict(formula=group.molecular_formula, ik14=group.standard_inchi_key.str[:14])))
    joined = pd.concat(chunks, ignore_index=True).drop_duplicates()
    joined = joined[joined.formula.str.fullmatch(FORMULA) & joined.ik14.str.fullmatch(r"[A-Z]{14}")]
    counts = Counter(joined.formula)
    costs = np.load(source / "casmi26-pubchem-tier/pc_mass.npy", mmap_mode="r")
    rows = []
    for formula, count in sorted(counts.items()):
        mass = mono_mass(formula)
        if not 157 <= mass <= 1159:
            continue
        tol = mass * 1e-5
        raw_rows = int(costs.searchsorted(mass + tol, side="right") - costs.searchsorted(mass - tol))
        if raw_rows:
            rows.append(dict(formula=formula, np_identities=count, mass=mass, cost=raw_rows, density=count/raw_rows))
    frame = pd.DataFrame(rows)
    frame.to_parquet(HERE / "cache_universe.parquet", index=False)
    print(len(frame), frame.np_identities.sum(), flush=True)


def select(frame, policy, budget):
    sort = ["density", "np_identities", "formula"] if policy == "density" else ["np_identities", "formula"]
    order = frame.sort_values(sort, ascending=[False] * (len(sort) - 1) + [True])
    use = set()
    left = budget
    for f, cost in order[["formula", "cost"]].itertuples(index=False, name=None):
        if cost <= left:
            use.add(f)
            left -= cost
    return use, budget - left


if __name__ == "__main__":
    build()
