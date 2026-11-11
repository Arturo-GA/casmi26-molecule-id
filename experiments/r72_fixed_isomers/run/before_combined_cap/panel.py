from collections import Counter, defaultdict
import math
from common import FAMILIES, HERE, OUT, PROTON, PV, ROOT, TRAIN, digest, put, read, sha, utc
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
catalog = read(OUT/"catalog.json")
eligibility = read(OUT/"eligibility.json")
roster, aliases = eligibility["roster"], eligibility["aliases"]
masses = {k: block["mass"] for block in catalog.values() for k in block["candidates"]}
wanted = pa.array(list(aliases))
data = pq.ParquetFile(TRAIN)
spectra = defaultdict(dict)
metadata = ["normalized_smiles","adduct","ingest_lib","precursor_mz","ionization_mode","instrument_type","collision_energy_ev"]


def clean_peaks(mz, intensity, precursor):
    valid = [(float(m),float(y)) for m,y in zip(mz,intensity)
             if math.isfinite(m) and math.isfinite(y) and m>0 and y>0]
    if not valid:
        return [], ""
    base = max(v for _,v in valid)
    peaks = [(m,y/base) for m,y in valid if y >= .01*base and 20 <= m <= precursor-2]
    peaks = sorted(sorted(peaks, key=lambda t: (-t[1],t[0]))[:40])
    fingerprint = digest(repr(sorted((round(m,3),round(y/base,3)) for m,y in valid)))
    return peaks, fingerprint


for g in range(data.num_row_groups):
    tab = data.read_row_group(g, columns=metadata, use_threads=False)
    mask = pc.and_(pc.is_in(tab["normalized_smiles"], value_set=wanted), pc.equal(tab["adduct"], "[M+H]+"))
    idx = pc.indices_nonzero(mask)
    if not len(idx):
        continue
    selected = tab.take(idx).to_pylist()
    raw = data.read_row_group(g, columns=["ms2_mzs","ms2_normalized_intensities"], use_threads=False).take(idx).to_pylist()
    for row, ions in zip(selected,raw):
        lib = row["ingest_lib"]
        if not lib or "nist" in lib.lower() or "np-examples" in lib.lower() or row["ionization_mode"]!="positive":
            continue
        k = aliases[row["normalized_smiles"]]
        precursor = row["precursor_mz"]
        expected = masses[k]+PROTON
        if not precursor or not math.isfinite(precursor) or abs(precursor/expected-1)>1e-5:
            continue
        peaks, fp = clean_peaks(ions["ms2_mzs"],ions["ms2_normalized_intensities"],precursor)
        if not peaks:
            continue
        ce = tuple(row["collision_energy_ev"] or [])
        instrument = row["instrument_type"] or "unknown"
        condition = (lib, instrument, ce)
        item = dict(source=lib, instrument=instrument, ce=ce, precursor=precursor, peaks=peaks, fp=fp)
        if condition not in spectra[k] or fp < spectra[k][condition]["fp"]:
            spectra[k][condition] = item
    del tab, raw, selected

priority = ["enveda-180","riken","massbank","gnps"]


def source_key(name):
    return (priority.index(name) if name in priority else len(priority), name)


def query_spectra(k):
    rows = list(spectra[k].values())
    lib = min((r["source"] for r in rows), key=source_key)
    rr = sorted((r for r in rows if r["source"]==lib), key=lambda r: digest("R72-condition"+r["fp"]))
    seen, selected = set(), []
    for r in rr:
        if r["fp"] not in seen:
            selected.append(r)
            seen.add(r["fp"])
    return selected[:4]


used = set()
counts = Counter()
block_counts = Counter()
queries, answers = {}, {}
for family in FAMILIES:
    rr = [r for r in roster if r["family"]==family and spectra.get(r["key"])]
    def priority_row(r):
        b = catalog[r["block"]]
        return (len(b["candidates"])<4, not bool(r["observed_opponents"]),
                digest("R72-pick"+r["block"]), digest("R72-pick"+r["key"]))
    for r in sorted(rr,key=priority_row):
        key, block = r["key"], r["block"]
        trivial = len(catalog[block]["candidates"])<4
        if key in used or block_counts[block]>=2 or counts[family,trivial]>=32 or (trivial and counts[family,False]>=32):
            continue
        used.add(key)
        counts[family,trivial]+=1
        block_counts[block]+=1
        qid = digest("R72-anonymous"+block+key)[:18]
        queries[qid] = dict(block=block, spectra=query_spectra(key))
        answers[qid] = r

used_blocks = {q["block"] for q in queries.values()}
fixed_catalog = {b:catalog[b] for b in sorted(used_blocks)}
used_candidates = {k for b in fixed_catalog.values() for k in b["candidates"]}
for b in fixed_catalog.values():
    from chem import Chem, desc
    assert all(desc.CalcMolFormula(Chem.MolFromSmiles(s))==b["formula"] and
               abs(desc.CalcExactMolWt(Chem.MolFromSmiles(s))-b["mass"])<1e-6 for s in b["candidates"].values())
ctrl = {k:sorted(spectra[k].values(), key=lambda r: (r["source"],r["fp"])) for k in sorted(used_candidates) if spectra.get(k)}
put(OUT/"fixed_catalog.json", fixed_catalog)
put(OUT/"queries.json", dict(sorted(queries.items())))
put(OUT/"references.json", ctrl)
put(OUT/"answers.json", answers)
files = [HERE/x for x in ("PROTOCOL.txt","chem.py","catalog.py","panel.py","rank.py","common.py","evaluate.py")]
files += [PV, ROOT/"tools/metric_key.py"] + [OUT/x for x in ("catalog.json","eligibility.json","fixed_catalog.json","queries.json","references.json","answers.json")]
put(OUT/"freeze.json", {"utc":utc(), "sha256":{str(f.relative_to(ROOT)):sha(f) for f in files}})
print("Panel frozen", counts, "blocks", len(fixed_catalog), "refs", len(ctrl), flush=True)
