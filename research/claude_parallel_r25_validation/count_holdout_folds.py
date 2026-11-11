"""Dimensiona los conjuntos doblemente retenidos: validacion de Sanpier x folds publicos por identidad
(dmitriigluzdov/casmi26-identity-disjoint-validation-folds) y exclusion del FPNet fold-safe
(dmitriigluzdov/casmi26-fold-safe-fpnet/split.parquet). Un hilo, solo metadatos. Escribe counts_holdout_folds.json.

Entradas descargadas (publicas, pequenas) en DOCS; si faltan, el script lo dice y termina.
Uso: .venv\\Scripts\\python.exe -I research\\claude_parallel_r25_validation\\count_holdout_folds.py [DOCS]
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")
pa.set_cpu_count(1)
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DOCS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("CASMI_PUBLIC_DOCS", r"C:\Users\Arturo\AppData\Local\Temp\claude\C--Kaggle-CASMI-2026\bb6026ce-3bad-4533-b013-dad300af9a83\scratchpad\kaggle_docs"))
T0 = time.monotonic()
def log(*a): print(f"[{time.monotonic()-T0:6.1f}s]", *a, flush=True)

def find(name):
    hits = list(DOCS.rglob(name))
    return hits[0] if hits else None

folds_path = find("structures.parquet"); split_path = find("split.parquet")
if folds_path is None or split_path is None:
    print("FALTA", dict(structures=folds_path, split=split_path)); sys.exit(2)

mk = pd.read_parquet(ROOT / "experiments/b0_e00_metric_key/results/metric_keys.parquet")
smi2key = dict(zip(mk.normalized_smiles, mk.metric_key))
cols = ["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "ionization_mode", "instrument_type",
        "adduct", "precursor_mz", "num_peaks", "collision_energy_ev"]
t = pq.read_table(ROOT / "data/train.parquet", columns=cols, use_threads=False)
ce_n = pc.list_value_length(t.column("collision_energy_ev")).to_numpy(zero_copy_only=False)
# energia media por espectro (sin cargar listas en pandas)
flat = pc.list_flatten(t.column("collision_energy_ev")).to_numpy(zero_copy_only=False)
offs = np.concatenate([[0], np.cumsum(np.nan_to_num(ce_n.astype(float), nan=0).astype(np.int64))])
sums = np.add.reduceat(np.concatenate([flat, [0.0]]), offs[:-1]) if len(flat) else np.zeros(len(offs) - 1)
tr = t.drop(["collision_energy_ev"]).to_pandas(use_threads=False); del t
tr["ce_n"] = np.nan_to_num(ce_n.astype(float), nan=0).astype(int)
tr["ce_mean"] = np.where(tr.ce_n > 0, sums[:len(tr)] / np.maximum(tr.ce_n, 1), np.nan)
tr["key"] = tr.normalized_smiles.map(smi2key)
tr["is_tims"] = tr.instrument_type.fillna("").str.contains("tims", case=False)
log("train", len(tr))

folds = pd.read_parquet(folds_path)
log("folds columnas", list(folds.columns), len(folds))
# clave del scorer en la tabla de folds, si existe; si no, mapear por normalized_smiles / inchikey14
keycol = next((c for c in folds.columns if c in ("scorer_key", "metric_key", "key")), None)
if keycol is None:
    if "normalized_smiles" in folds.columns:
        folds["_key"] = folds.normalized_smiles.map(smi2key)
    else:
        ik2key = dict(zip(mk.inchikey14, mk.metric_key)); folds["_key"] = folds.inchikey14.map(ik2key)
    keycol = "_key"
fold_id_col = next((c for c in folds.columns if c == "fold_identity"), None)
fold_sc_col = next((c for c in folds.columns if c == "fold_scaffold"), None)
assert fold_id_col, list(folds.columns)
fold_of = folds.dropna(subset=[keycol]).drop_duplicates(keycol).set_index(keycol)
log("folds por clave", len(fold_of), "sin clave", int(folds[keycol].isna().sum()))

split = pd.read_parquet(split_path)
log("split fold-safe columnas", list(split.columns), len(split))
skey = next((c for c in split.columns if c in ("scorer_key", "metric_key", "key")), None)
if skey is None and "normalized_smiles" in split.columns:
    split["_key"] = split.normalized_smiles.map(smi2key); skey = "_key"
elif skey is None and "inchikey14" in split.columns:
    ik2key = dict(zip(mk.inchikey14, mk.metric_key)); split["_key"] = split.inchikey14.map(ik2key); skey = "_key"
excluded_fold0 = set(split[skey].dropna())
reason_col = next((c for c in split.columns if "reason" in c.lower()), None)

mol = pd.read_parquet(ROOT / "experiments/r10_r8_confirmation_0479_gpu/cache/public_neural/molecules.parquet")
val = set(mol.key[mol.split == "validation"])
msg = set(json.load(open(ROOT / "experiments/r10_r8_confirmation_0479_gpu/cache/msg_excluded_keys.json", encoding="utf-8"))["keys"])
e180 = set(tr.key[tr.ingest_lib == "enveda-180"].dropna())
np_ids = set(tr.key[tr.ingest_lib == "enveda-np-examples"].dropna())
key_formula = tr.groupby("key").molecular_formula.first()
key_libs = tr.groupby("key").ingest_lib.agg(lambda s: frozenset(s))
train_formula_counts = key_formula.groupby(key_formula).size()
co = pq.read_table(ROOT / "data/external/coconut/coconut_structures.parquet", columns=["inchikey", "formula"], use_threads=False).to_pandas()
co["k14"] = co.inchikey.astype(str).str[:14]
coconut_formula_counts = co.drop_duplicates("k14").groupby("formula").size()

def spectra_stats(keys):
    g = tr[tr.key.isin(keys) & (tr.ingest_lib == "enveda-180")]
    per = g.groupby("key")
    n_spec = per.size(); n_add = per.adduct.nunique(); n_pol = per.ionization_mode.nunique()
    n_ce = per.ce_mean.nunique(dropna=True)
    return dict(spectra=int(len(g)), spectra_per_identity_median=float(n_spec.median()),
                identities_with_2plus_adducts=int((n_add >= 2).sum()), identities_with_both_polarities=int((n_pol >= 2).sum()),
                identities_with_3plus_energies=int((n_ce >= 3).sum()), identities_with_2plus_energies=int((n_ce >= 2).sum()),
                adducts=g.adduct.value_counts().head(6).to_dict(), ce_values_top=g.ce_mean.round(0).value_counts().head(8).to_dict())

def describe(name, keys, note=""):
    keys = set(keys)
    f = key_formula.reindex(list(keys)); fc = f.groupby(f).size()
    trc = pd.Series({k: int(train_formula_counts.get(key_formula[k], 0)) - 1 for k in keys})
    coc = pd.Series({k: int(coconut_formula_counts.get(key_formula[k], 0)) for k in keys})
    out = dict(name=name, note=note, identities=len(keys), formulas=int(f.nunique()),
               formulas_with_2plus_in_set=int((fc >= 2).sum()), identities_in_shared_formulas=int(fc[fc >= 2].sum()),
               same_formula_pairs_in_set=int((fc * (fc - 1) // 2).sum()),
               in_massspecgym=int(len(keys & msg)), only_in_enveda180=int(sum(1 for k in keys if key_libs.get(k) == frozenset({"enveda-180"}))),
               train_same_formula_competitors=dict(median=float(trc.median()), zero=int((trc == 0).sum()), ge5=int((trc >= 5).sum()), ge20=int((trc >= 20).sum())),
               coconut_same_formula=dict(median=float(coc.median()), zero=int((coc == 0).sum()), ge5=int((coc >= 5).sum()), ge20=int((coc >= 20).sum())))
    if fold_sc_col:
        sc = fold_of[fold_sc_col].reindex(list(keys))
        out["scaffold_fold_distribution"] = sc.value_counts(dropna=False).sort_index().to_dict()
    out["spectra"] = spectra_stats(keys)
    return out

base = e180 & val
sets = {}
sets["enveda180_x_sanpier_val"] = describe("enveda-180 ∩ validacion Sanpier", base)
fold_vals = fold_of[fold_id_col].reindex(list(base))
log("cobertura de folds en el conjunto base:", fold_vals.value_counts(dropna=False).to_dict())
for k in sorted(fold_vals.dropna().unique()):
    keys_k = set(fold_vals.index[fold_vals == k])
    sets[f"enveda180_x_sanpier_val_x_idfold{int(k)}"] = describe(f"enveda-180 ∩ validacion Sanpier ∩ fold identidad {int(k)}", keys_k,
        "no visto por best_validation_model de Sanpier ni por el FPNet fold-safe k; si visto por FPNet A/B/full1 y la biblioteca")
sets["enveda180_x_sanpier_val_x_foldsafe0_excluded"] = describe("enveda-180 ∩ validacion Sanpier ∩ exclusion real del fpnet_fold0", base & excluded_fold0,
    "exclusion publicada split.parquet del checkpoint fpnet_fold0.pt")
sets["enveda180_x_sanpier_val_x_foldsafe0_excluded_notMSG"] = describe("... y fuera de MassSpecGym", (base & excluded_fold0) - msg)
sets["np_examples_x_foldsafe0_excluded"] = describe("np-examples ∩ exclusion fpnet_fold0", np_ids & excluded_fold0)
sets["np_examples_x_sanpier_val_x_foldsafe0_excluded"] = describe("np-examples ∩ validacion Sanpier ∩ exclusion fpnet_fold0", np_ids & val & excluded_fold0)
if fold_sc_col:
    scf = fold_of[fold_sc_col].reindex(list(base))
    for k in sorted(scf.dropna().unique()):
        keys_k = set(scf.index[scf == k])
        sets[f"enveda180_x_sanpier_val_x_scaffoldfold{int(k)}"] = describe(f"enveda-180 ∩ validacion Sanpier ∩ fold esqueleto {int(k)}", keys_k)

reasons = split[reason_col].value_counts().to_dict() if reason_col else None
result = dict(generated_utc=pd.Timestamp.now("UTC").isoformat(), seconds=round(time.monotonic() - T0, 1),
              inputs=dict(structures_parquet=str(folds_path), split_parquet=str(split_path), folds_columns=list(folds.columns), split_columns=list(split.columns), split_reasons=reasons,
                          excluded_fold0_keys=len(excluded_fold0), base_fold_coverage=fold_vals.value_counts(dropna=False).to_dict()),
              sets=sets)
(OUT / "counts_holdout_folds.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: {kk: v[kk] for kk in ("identities", "formulas", "formulas_with_2plus_in_set", "same_formula_pairs_in_set", "in_massspecgym", "only_in_enveda180")} for k, v in sets.items()}, indent=1, ensure_ascii=False))
print(json.dumps(sets["enveda180_x_sanpier_val"]["spectra"], indent=1, ensure_ascii=False))
log("listo")
