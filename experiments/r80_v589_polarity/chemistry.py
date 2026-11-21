"""Empirical fragment/substructure associations replicated across disjoint scaffolds."""
import hashlib
import json
import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse import csr_matrix
from sklearn.preprocessing import MultiLabelBinarizer

from prepare import CACHE, EXP, IDENTITIES, ROOT, STRUCTURES, closure, sha

sys.path.insert(0, str(ROOT/"tools"))
from metric_key import metric_smiles

ADDUCT = {1:"[M+H]+", -1:"[M-H]-"}
INDEX = EXP/"claude_ciego_clase3_20261106/tools/analog_index"
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, includeChirality=False)


def hash_order(tag, value):
    return hashlib.sha256(f"R80|{tag}|{value}".encode()).digest()


@lru_cache(maxsize=80000)
def motifs(smiles):
    canonical = metric_smiles(smiles)
    if not canonical:
        return frozenset()
    mol = Chem.MolFromSmiles(canonical)
    return frozenset(FP.GetSparseCountFingerprint(mol).GetNonzeroElements())


def energy(ce, units):
    vals = np.array([]) if ce is None else np.asarray(ce, dtype=float)
    if units != "eV" or not len(vals) or not np.isfinite(vals).all():
        return 2, None
    return (0 if len(vals) == 1 else 1), float(np.mean(vals))


def priority(ce, units, n_peaks, row):
    kind, ev = energy(ce, units)
    return (kind, abs(ev-40.) if ev is not None else float("inf"), -min(n_peaks,16), row)


def peaks(prec, mz, intensity):
    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)
    sel = np.flatnonzero((mz>0) & (mz<prec-.5) & (intensity>=.01) & np.isfinite(intensity))
    sel = sel[np.argsort(-intensity[sel], kind="stable")[:16]]
    # Nonnegative integers for products, negative integers for precursor losses.
    product = np.floor(mz[sel]/.02+.5).astype(int)
    loss = -1-np.floor((prec-mz[sel])/.02+.5).astype(int)
    weight = np.sqrt(intensity[sel])
    if len(weight):
        weight /= weight.sum()
    return list(zip(product, loss, weight))


def source_rows(eval_roster):
    manifest = json.loads((INDEX/"manifest.json").read_bytes())
    needed = ["adduct","ident","lib","mode","mz"]
    for name in [n+".npy" for n in needed]+["identities.parquet"]:
        assert sha(INDEX/name) == manifest["files"][name]
    arrays = {n: np.load(INDEX/(n+".npy"), mmap_mode="r") for n in needed}
    lookup = pd.read_parquet(IDENTITIES)
    sc = pd.read_parquet(STRUCTURES, columns=["smiles","scaffold_group","inchikey14"])
    refs = lookup.merge(sc, left_on="normalized_smiles", right_on="smiles", validate="one_to_one")
    by_smiles = refs.set_index("normalized_smiles")
    molecules = pd.read_parquet(INDEX/"identities.parquet").join(
        by_smiles[["metric_key","scaffold_group","group_token"]], on="smiles")
    mask = json.loads((CACHE/"mask.json").read_bytes())["spectra"]
    # Exclude every alias of a structure with any representation on a protected scaffold.
    initial = refs.scaffold_group.isin(eval_roster.scaffold) | refs.group_token.isin(mask["groups"])
    excluded = closure(refs, set(refs.loc[initial,"metric_key"].dropna()) | set(mask["keys"]))
    groups = set(excluded.group_token.dropna()) | set(mask["groups"])
    excluded_raw = set(excluded.inchikey14.dropna()) | set(mask["raw"])
    valid = (~molecules.group_token.isin(groups) & ~molecules.inchikey14.isin(excluded_raw) & molecules.metric_key.notna()
             & molecules.group_token.notna() & molecules.scaffold_group.notna() & molecules.scaffold_group.ge(0))
    valid &= ~molecules.metric_key.isin(excluded.metric_key.dropna())
    eval_scaffolds = set(eval_roster.scaffold)
    lib = arrays["lib"]
    chosen = {}
    for polarity, adduct in ADDUCT.items():
        base = ((arrays["adduct"]==manifest["adducts"][adduct]) & (arrays["mode"]==polarity)
                & valid.to_numpy()[arrays["ident"]] & (arrays["mz"][:,4]>0))
        seen = set()
        for name, sources in [("enveda",["enveda-180"]), ("others",["riken","massbank","gnps"])]:
            rows = np.flatnonzero(base & np.isin(lib, [manifest["libs"][s] for s in sources]))
            ids = np.unique(arrays["ident"][rows])
            keys = set(molecules.loc[ids,"metric_key"]) - seen
            keys = sorted(keys,key=lambda k:hash_order(f"sample{polarity}|{name}", k))[:15000]
            seen.update(keys)
            id_ok = molecules.metric_key.isin(keys).to_numpy()
            selected = rows[id_ok[arrays["ident"][rows]]]
            for row in selected:
                chosen[int(row)] = polarity
    rows = np.array(sorted(chosen), dtype=np.int64)
    query = pq.ParquetFile(ROOT/"data/train.parquet")
    assert len(arrays["ident"]) == query.metadata.num_rows
    best = {}
    offset = 0
    for i in range(query.num_row_groups):
        n = query.metadata.row_group(i).num_rows
        start,end = rows.searchsorted([offset,offset+n])
        selected = rows[start:end]
        if len(selected):
            cols = ["normalized_smiles","inchikey14","collision_energy_ev","collision_energy_orig_units"]
            frame = query.read_row_group(i, columns=cols, use_threads=False).take(pa.array(selected-offset)).to_pylist()
            m = molecules.iloc[arrays["ident"][selected]]
            counts = (arrays["mz"][selected]>0).sum(axis=1)
            for row, obs, item, count in zip(selected,frame,m.itertuples(),counts):
                # This index stores one representative per raw InChIKey14.
                # Resolve the precise row's tautomer and scaffold independently.
                assert obs["inchikey14"] == item.inchikey14
                smi, scaffold = obs["normalized_smiles"], item.scaffold_group
                if smi != item.smiles:
                    actual = by_smiles.loc[smi]
                    if (pd.isna(actual.metric_key) or actual.metric_key != item.metric_key or actual.group_token in groups
                            or pd.isna(actual.scaffold_group) or actual.scaffold_group < 0 or actual.scaffold_group in eval_scaffolds):
                        continue
                    scaffold = actual.scaffold_group
                k = (chosen[int(row)],item.metric_key)
                p = priority(obs["collision_energy_ev"],obs["collision_energy_orig_units"],int(count),int(row))
                if k not in best or p < best[k][0]:
                    best[k] = (p, int(row), smi, int(scaffold))
        offset += n
    return best


def observations(best):
    by_row = {v[1]:(key,v[2],v[3]) for key,v in best.items()}
    assert len(by_row) == len(best)
    rows = np.array(sorted(by_row), dtype=np.int64)
    query = pq.ParquetFile(ROOT/"data/train.parquet")
    offset, result = 0, defaultdict(list)
    for i in range(query.num_row_groups):
        n = query.metadata.row_group(i).num_rows
        start,end = rows.searchsorted([offset,offset+n])
        selected = rows[start:end]
        if len(selected):
            cols = ["precursor_mz","ms2_mzs","ms2_normalized_intensities"]
            part = query.read_row_group(i, columns=cols, use_threads=False).take(pa.array(selected-offset))
            for row, obs in zip(selected,part.to_pylist()):
                (sign,key), smi, scaffold = by_row[row]
                spectrum = peaks(obs["precursor_mz"],obs["ms2_mzs"],obs["ms2_normalized_intensities"])
                features = {b for m,l,_ in spectrum for b in (m,l)}
                envs = motifs(smi)
                if len(spectrum)>=5 and envs:
                    result[sign].append((features,envs,scaffold,key))
        offset += n
    return result


def associations(records):
    spec = MultiLabelBinarizer(sparse_output=True)
    chem = MultiLabelBinarizer(sparse_output=True)
    x = spec.fit_transform(r[0] for r in records).astype(np.float32)
    y = chem.fit_transform(r[1] for r in records).astype(np.float32)
    take_x = np.asarray(x.sum(axis=0)).ravel()>=12
    take_y = np.asarray(y.sum(axis=0)).ravel()>=12
    x,y = x[:,take_x],y[:,take_y]
    xn,yn = spec.classes_[take_x],chem.classes_[take_y]
    split = np.array([hash_order("fit",r[2])[0]<128 for r in records])
    halves = []
    for inds in (split,~split):
        a,b = x[inds],y[inds]
        cross = (a.T@b).tocoo()
        fx = np.asarray(a.sum(axis=0)).ravel()
        fy = np.asarray(b.sum(axis=0)).ravel()
        ratio = (cross.data+1.)*int(inds.sum())
        ratio /= (fx[cross.row]+1.)*(fy[cross.col]+1.)
        accepted = (cross.data>=6) & (ratio>=2.)
        halves.append(csr_matrix((np.log2(ratio[accepted]),(cross.row[accepted],cross.col[accepted])),
                                 shape=(len(xn),len(yn))))
    shared = halves[0].minimum(halves[1]).tocsr()
    shared.eliminate_zeros()
    rules = {}
    for idx,feat in enumerate(xn):
        a,b = shared.indptr[idx:idx+2]
        choices = sorted(((float(v),int(yn[c])) for c,v in zip(shared.indices[a:b],shared.data[a:b])),
                         key=lambda entry:(-entry[0],entry[1]))[:8]
        if choices:
            rules[int(feat)] = {c:min(4.,v) for v,c in choices}
    stats = dict(references=len(records), scaffolds=len({r[2] for r in records}),
                 first_half=int(split.sum()), second_half=int((~split).sum()),
                 spectral_bins=len(rules), associations=sum(map(len,rules.values())))
    return rules, stats
