from collections import defaultdict
from functools import lru_cache

from common import HERE, ROOT, OUT, FAMILIES, digest, put, read
import pyarrow as pa
import pyarrow.parquet as pq
from chem import Chem, bare, clean, desc, methyl_cores, oxide_cores, cephem_cores, variants
from metric_key import metric_key

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
official = lru_cache(None)(metric_key)
p = ROOT / "experiments"
rows = pq.read_table(p / "r27_fragment_presence_student/sources/structures.parquet",
                     columns=["smiles", "scorer_key", "inchikey14", "formula", "mono_mass", "n_heavy", "n_pos", "libs", "identity_group"],
                     use_threads=False).to_pylist()
lookup = pq.read_table(p / "r70_parent_feasibility_census/upload/reference_identity_lookup.parquet",
                       columns=["normalized_smiles", "metric_key"], use_threads=False)
keys = dict(zip(lookup[0].to_pylist(), lookup[1].to_pylist()))
excluded = {r["true_metric_key"] for r in read(p / "r71_chemical_case_review/evaluation_v1/case_results.json")["records"]}
for r in read(p / "r71_chemical_case_review/evaluation_v1/case_results.json")["records"]:
    excluded.update(c["official_key"] for c in r["choices"])
for panel in read(p / "r20_individual_blind200/public_rows_post_unblind.json").values():
    excluded.update(official(r["values"]["normalized_smiles"]) for r in panel)
for r in rows:
    r["key"] = keys[r["smiles"]]
    if "np-examples" in r["libs"]:
        excluded.add(r["key"])
groups = {r["identity_group"] for r in rows if r["key"] in excluded}
excluded.update(r["key"] for r in rows if r["identity_group"] in groups)

by_key = defaultdict(list)
by_formula = defaultdict(set)
cores = {f: set() for f in FAMILIES}
for r in rows:
    s, key = r["smiles"], r["key"]
    if not key or not 100 <= r["mono_mass"] <= 750 or r["n_heavy"] > 55 or "." in s:
        continue
    by_key[key].append(r)
    by_formula[r["formula"]].add(key)
    flags = [("coumarin", methyl_cores, "o" in s and "c" in s and "O" in s),
             ("amine", oxide_cores, "[O-]" in s and "N" in s),
             ("cephem", cephem_cores, "S" in s and "N" in s and "O" in s and "1" in s and "2" in s)]
    active = [(fam, fun) for fam, fun, yes in flags if yes]
    if active:
        m = bare(s)
        if m:
            for fam, fun in active:
                cores[fam].update(fun(m))
print("Cores", {f: len(v) for f,v in cores.items()}, flush=True)


@lru_cache(None)
def padding(formula):
    out = {}
    for key in sorted(by_formula[formula], key=lambda k: digest("R72-padding"+k)):
        for r in by_key[key]:
            m = bare(r["smiles"])
            if m is not None and desc.CalcMolFormula(m) == formula:
                out[key] = clean(m)
                break
        if len(out) == 8:
            break
    return out


blocks = {}
roster = []
for family in FAMILIES:
    for core in sorted(cores[family], key=lambda k: digest("R72-core"+k)):
        vs = variants(family, core)
        if len(vs) < 2 or (family != "cephem" and len(set(vs.values())) < 2):
            continue
        variants_by_key, sides = {}, defaultdict(set)
        for smi, side in sorted(vs.items()):
            key = official(smi)
            if key:
                variants_by_key.setdefault(key, smi)
                sides[key].add(side)
        # Tautomer-equivalent edits are not distinct hypotheses under the official metric.
        eligible = [k for k in variants_by_key if k not in excluded and any(r["n_pos"] for r in by_key.get(k, []))]
        if not eligible:
            continue
        formulae = {desc.CalcMolFormula(Chem.MolFromSmiles(s)) for s in variants_by_key.values()}
        if len(formulae) != 1:
            raise ValueError(("inconsistent formula", family, core, formulae))
        formula = formulae.pop()
        candidates = dict(padding(formula))
        candidates.update(variants_by_key)
        block = digest("R72-block"+family+core)[:16]
        has_queries = False
        for key in eligible:
            opponents = sorted(k for k in variants_by_key if k != key and
                               (family == "cephem" or sides[key].isdisjoint(sides[k])))
            if not opponents:
                continue
            observed = sorted(k for k in opponents if by_key.get(k))
            roster.append(dict(key=key, family=family, block=block, opponents=opponents,
                               observed_opponents=observed, side=sorted(sides[key])))
            has_queries = True
        if has_queries:
            mass = desc.CalcExactMolWt(Chem.MolFromSmiles(next(iter(variants_by_key.values()))))
            blocks[block] = dict(formula=formula, mass=mass, candidates=dict(sorted(candidates.items())))
    print("eligibility", family, sum(r["family"]==family for r in roster), flush=True)
# Store all prospective pools before reading a single product ion.
needed = {k for b in blocks.values() for k in b["candidates"]}
aliases = {r["smiles"]: k for k in needed for r in by_key.get(k, [])}
put(OUT/"catalog.json", blocks)
put(OUT/"eligibility.json", dict(roster=roster, aliases=aliases, excluded_keys=len(excluded)))
