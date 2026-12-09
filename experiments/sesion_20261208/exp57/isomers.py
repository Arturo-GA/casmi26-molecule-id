"""Measure conditional same-formula identification on held-out Enveda natural products."""
from collections import Counter
from functools import lru_cache
from hashlib import blake2b
import json
import sys

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from threadpoolctl import threadpool_limits

from learn import HERE, ROOT, digest, family, features, normalized, merge_profiles
from prepare import metadata_catalogue
from sim_core import compare_rows, prepare_scan, PROTON
from score_blind import canonical


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")


def prepare():
    cat = metadata_catalogue()
    held = pd.read_parquet(HERE/"training_spectra.parquet").query("ingest_lib == 'enveda-np-examples'")
    train = set(json.loads((HERE/"train_keys.json").read_bytes()))
    assert not train.intersection(held.inchikey14)
    structures = held.drop_duplicates("inchikey14")

    @lru_cache(None)
    def formula(s):
        mol = Chem.MolFromSmiles(s)
        return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None

    clean = {}
    for r in structures.itertuples():
        s = r.normalized_smiles
        truth = canonical(s)
        mol = Chem.MolFromSmiles(s)
        mass = Descriptors.ExactMolWt(mol)
        indices = cat.window(mass)
        keys = {}
        for row in indices:
            cand = cat.smiles[row]
            if cat.offset[row+1] == cat.offset[row] or formula(cand) != formula(s):
                continue
            k = canonical(cand)
            if k is not None and k not in keys:
                keys[k] = int(row)
        present = truth in keys
        keys.pop(truth, None)
        ordered = sorted(keys, key=lambda k: blake2b((r.inchikey14+k).encode(), digest_size=12).digest())
        chosen = ordered[:64]
        clean[r.inchikey14] = dict(truth=truth, truth_smiles=s, mass=mass, formula=formula(s),
                                    scaffold=family(s), present=present, total_rivals=len(ordered),
                                    candidates={k:keys[k] for k in chosen})
    out = HERE/"isomer_candidates.json"
    write(out, clean)
    write(HERE/"isomer_freeze.json", dict(selection=digest(out), model=digest(HERE/"intensity.joblib"),
                                          protocol=digest(HERE/"ISOMEROS.md"), code=digest(__file_path())))
    print("selected", len(clean), "with rivals", sum(bool(v["candidates"]) for v in clean.values()),
          "unique candidate rows", len({i for v in clean.values() for i in v["candidates"].values()}), flush=True)


def __file_path():
    from pathlib import Path
    return Path(__file__)


def exposure():
    mgf = ROOT/"exp50/specbridge/weights/SpecBridge_MassSpecGym_dataset.mgf"
    # Read the deposited split fields, without loading spectra into memory.
    folds = {}
    with mgf.open(encoding="utf8") as handle:
        for line in handle:
            if line.startswith("BEGIN IONS"):
                k, fold = "", ""
            elif line.startswith("INCHIKEY="):
                k = line.strip().split("=", 1)[1].split("-")[0]
            elif line.startswith("FOLD="):
                fold = line.strip().split("=", 1)[1].lower()
            elif line.startswith("END IONS") and k and fold:
                folds.setdefault(k, set()).add(fold)
    return folds


def report(g):
    rows = {}
    for arm in ("native", "adapted", "null"):
        ranks = g[arm].to_numpy()
        before = g.native.to_numpy()
        rr = np.where(ranks <= 25, 1.0/ranks, 0.)
        diff = rr - np.where(before <= 25, 1.0/before, 0.)
        grouped = pd.DataFrame({"delta":diff, "scaffold":g.scaffold.to_numpy()}).groupby("scaffold").delta
        sums, counts = grouped.sum().to_numpy(), grouped.size().to_numpy()
        ix = np.random.default_rng(57084).integers(len(sums), size=(3000,len(sums)))
        ci = np.quantile(sums[ix].sum(1)/counts[ix].sum(1), [.025,.975]).tolist()
        rows[arm] = dict(top1=int((ranks==1).sum()), top25=int((ranks<=25).sum()),
                         heads_gained=int(((before!=1)&(ranks==1)).sum()), heads_lost=int(((before==1)&(ranks!=1)).sum()),
                         mrr25=float(rr.mean()), delta=float(diff.mean()), scaffold_ci95=ci)
    return dict(identities=len(g), scaffolds=g.scaffold.nunique(), arms=rows)


def run():
    seal = json.loads((HERE/"isomer_freeze.json").read_bytes())
    selected = HERE/"isomer_candidates.json"
    assert digest(selected)==seal["selection"] and digest(HERE/"ISOMEROS.md")==seal["protocol"]
    assert digest(HERE/"intensity.joblib")==seal["model"]==json.loads((HERE/"learning.json").read_bytes())["training_model_sha256"]
    groups = json.loads(selected.read_bytes())
    bank = ROOT/"exp19/catalogue_cache/bank_full"
    cert = json.loads((bank/"bank.json").read_bytes())
    assert cert["complete_original_catalogue"] and all(digest(bank/k)==v for k,v in cert["sha256"].items())
    def arr(name):
        return np.load(bank/(name+".npy"), mmap_mode="r")
    off, mz, w = arr("offset"), arr("mz_centi"), arr("weights")
    cat = metadata_catalogue()
    sims = {}
    for name, receipt in json.loads((HERE/"simulations.json").read_bytes())["files"].items():
        path = HERE/"profiles"/name
        assert digest(path)==receipt["output"]
        sims.update(json.loads(path.read_bytes()))
    held = pd.read_parquet(HERE/"training_spectra.parquet").query("ingest_lib == 'enveda-np-examples'")
    models = joblib.load(HERE/"intensity.joblib")
    pubfolds = exposure()
    rows, omitted = [], Counter()
    for identity, g in held.groupby("inchikey14"):
        rec = groups[identity]
        s, mass = rec["truth_smiles"], rec["mass"]
        coords, weights = merge_profiles(sims[s], mass)
        items = [(coords, weights, mass)]
        for r in rec["candidates"].values():
            a, b = off[r:r+2]
            if b>a:
                items.append((np.asarray(mz[a:b], dtype=float)/100, np.asarray(w[a:b]), float(cat.mass[r])))
        if len(items)<2:
            omitted["no_valid_rivals"] += 1
            continue
        offsets = np.cumsum([0]+[len(t[0]) for t in items])
        xm, native = (np.concatenate([t[j] for t in items]) for j in (0,1))
        x = np.vstack([features(*t,np.nan) for t in items])
        scores = np.zeros((3,len(items)))
        ids = np.arange(len(items))
        count = 0
        for scan in g.itertuples():
            if abs(scan.precursor_mz-mass-PROTON) > max(.02,mass*25e-6):
                continue
            obs, y = prepare_scan(scan.precursor_mz,scan.ms2_mzs,scan.ms2_normalized_intensities)
            if not len(obs):
                continue
            x[:,5] = scan.energy
            cutoff = scan.precursor_mz-1.5
            scores[0] += compare_rows(ids, offsets, xm, native, obs, y, cutoff)
            for j, model in enumerate(models, 1):
                pred = np.maximum(0.,model.predict(x))
                norms = np.sqrt(np.add.reduceat(pred**2,offsets[:-1])).clip(min=1e-12)
                adjusted = native + pred / np.repeat(norms,np.diff(offsets))
                scores[j] += compare_rows(ids, offsets, xm, adjusted, obs, y, cutoff)
            count += 1
        if not count:
            omitted["no_valid_spectra"] += 1
            continue
        rank = (scores>=scores[:,[0]]).sum(1)
        rows.append(dict(identity=identity, scaffold=rec["scaffold"], scans=count, candidates=len(items),
                         catalogue_truth=rec["present"], deposited_folds="|".join(sorted(pubfolds.get(identity,()))),
                         native=int(rank[0]), adapted=int(rank[1]), null=int(rank[2])))
    df = pd.DataFrame(rows)
    df.to_csv(HERE/"isomer_pairs.csv",index=False)
    groups_out = {"all":report(df)}
    unexposed = df[~df.deposited_folds.str.contains("train")]
    if len(unexposed):
        groups_out["absent_from_deposited_training"] = report(unexposed)
    output = dict(groups=groups_out, omitted=dict(omitted), catalogue_truth_all=sum(g["present"] for g in groups.values()),
                  groups_frozen=len(groups), bank=digest(bank/"bank.json"), candidate_counts=df.candidates.describe().to_dict(),
                  model=seal["model"], protocol=seal["protocol"], code=digest(__file_path()))
    write(HERE/"isomer_results.json",output)
    print(output,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        (prepare if sys.argv[1]=="prepare" else run)()
