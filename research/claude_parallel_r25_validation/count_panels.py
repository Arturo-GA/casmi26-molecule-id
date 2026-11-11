"""Recuentos de solo lectura para la validacion de isomeros cercanos sobre la base 0.479.

Un hilo. No abre reservas selladas ni etiquetas de R21/R22/R25. Lee:
  data/train.parquet (sin arrays de picos; solo metadatos y longitud de la lista de energias)
  experiments/b0_e00_metric_key/results/metric_keys.parquet (clave metrica por SMILES)
  experiments/r10_r8_confirmation_0479_gpu/cache/public_neural/molecules.parquet (split de Sanpier)
  experiments/r10_r8_confirmation_0479_gpu/cache/msg_excluded_keys.json (identidades MassSpecGym)
  data/external/coconut/coconut_structures.parquet (competidores de igual formula)
Escribe counts_panels.json en esta carpeta.
Uso: .venv\Scripts\python.exe -I research\claude_parallel_r25_validation\count_panels.py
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
T0 = time.monotonic()
def log(*a): print(f"[{time.monotonic()-T0:6.1f}s]", *a, flush=True)

# ---------- claves metricas ----------
mk = pd.read_parquet(ROOT / "experiments/b0_e00_metric_key/results/metric_keys.parquet")
smi2key = dict(zip(mk.normalized_smiles, mk.metric_key))
log("metric keys", len(mk), "unicas", mk.metric_key.nunique())

# ---------- train.parquet sin picos ----------
cols = ["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "ionization_mode", "instrument_type",
        "adduct", "precursor_mz", "num_peaks", "collision_energy_orig_units", "collision_energy_ev"]
t = pq.read_table(ROOT / "data/train.parquet", columns=cols, use_threads=False)
ce_n = pc.list_value_length(t.column("collision_energy_ev")).to_numpy(zero_copy_only=False)
tr = t.drop(["collision_energy_ev"]).to_pandas(use_threads=False)
tr["ce_n"] = np.nan_to_num(ce_n.astype(float), nan=0).astype(int)
del t
tr["key"] = tr.normalized_smiles.map(smi2key)
log("train filas", len(tr), "sin clave", int(tr.key.isna().sum()))
tr["is_tims"] = tr.instrument_type.fillna("").str.contains("tims", case=False)
tr["has_ce"] = tr.ce_n > 0
tr["frag_count"] = tr.normalized_smiles.str.count(r"\.") + 1
tr["charged"] = tr.normalized_smiles.str.contains(r"\[[^\]]*[+-]\d*\]", regex=True)

libs = {}
for lib, g in tr.groupby("ingest_lib", sort=True):
    libs[lib] = dict(spectra=int(len(g)), identities=int(g.key.nunique()), inchikey14=int(g.inchikey14.nunique()),
                     instrument_types=g.instrument_type.fillna("NaN").value_counts().head(6).to_dict(),
                     tims_fraction=float(g.is_tims.mean()), ce_fraction=float(g.has_ce.mean()),
                     adducts=g.adduct.value_counts().head(8).to_dict(),
                     negative_fraction=float((g.ionization_mode == "negative").mean()),
                     multi_fragment_smiles_fraction=float((g.frag_count > 1).mean()),
                     charged_smiles_fraction=float(g.charged.mean()))
log("bibliotecas", list(libs))

# identidad -> bibliotecas en las que aparece
lib_of = tr.groupby("key").ingest_lib.agg(lambda s: tuple(sorted(set(s))))
n_libs = lib_of.map(len)
key_formula = tr.groupby("key").molecular_formula.first()
key_smiles = tr.groupby("key").normalized_smiles.first()
key_tims_any = tr.groupby("key").is_tims.any()
key_ce_any = tr.groupby("key").has_ce.any()
key_neg_any = tr.groupby("key").ionization_mode.agg(lambda s: bool((s == "negative").any()))
key_libset = {k: set(v) for k, v in lib_of.items()}
ids_by_lib = {lib: set(tr.key[tr.ingest_lib == lib].dropna()) for lib in libs}

# ---------- split de Sanpier ----------
mol = pd.read_parquet(ROOT / "experiments/r10_r8_confirmation_0479_gpu/cache/public_neural/molecules.parquet")
val = set(mol.key[mol.split == "validation"]); trn = set(mol.key[mol.split == "train"])
universe = set(mk.metric_key)
sanpier = dict(molecules=int(len(mol)), validation=len(val), train=len(trn),
               keys_in_metric_universe=int(sum(k in universe for k in mol.key)),
               keys_not_in_metric_universe=int(sum(k not in universe for k in mol.key)),
               train_keys_missing_from_sanpier=int(len(universe - set(mol.key))),
               validation_in_train_split=int(len(val & trn)))
log("sanpier", sanpier)

# ---------- MassSpecGym ----------
msg_raw = json.load(open(ROOT / "experiments/r10_r8_confirmation_0479_gpu/cache/msg_excluded_keys.json", encoding="utf-8"))
if isinstance(msg_raw, dict):
    msg = set()
    for v in msg_raw.values():
        if isinstance(v, list): msg |= set(map(str, v))
        elif isinstance(v, str): msg.add(v)
    if not msg: msg = set(map(str, msg_raw.keys()))
else:
    msg = set(map(str, msg_raw))
msg14 = {k[:14] for k in msg}
log("MassSpecGym claves", len(msg), "a 14", len(msg14))

# ---------- COCONUT ----------
co = pq.ParquetFile(ROOT / "data/external/coconut/coconut_structures.parquet")
co_cols = [f.name for f in co.schema_arrow]
log("coconut columnas", co_cols)
fcol = next((c for c in co_cols if "formula" in c.lower()), None)
kcol = next((c for c in co_cols if "inchikey" in c.lower() or c.lower().endswith("key")), None)
coconut_formula_counts = {}
coconut_keys = set()
if fcol:
    cf = co.read(columns=[c for c in (fcol, kcol) if c], use_threads=False).to_pandas()
    if kcol:
        cf["k14"] = cf[kcol].astype(str).str[:14]
        coconut_keys = set(cf.k14)
        coconut_formula_counts = cf.drop_duplicates("k14").groupby(fcol).size().to_dict()
    else:
        coconut_formula_counts = cf.groupby(fcol).size().to_dict()
log("coconut formulas", len(coconut_formula_counts), "claves", len(coconut_keys))
train_formula_counts = key_formula.groupby(key_formula).size().to_dict()

# ---------- esqueletos (RDKit, solo para conjuntos candidatos) ----------
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")
_scaf = {}
def scaffold(smi):
    if smi in _scaf: return _scaf[smi]
    m = Chem.MolFromSmiles(smi)
    s = None
    if m is not None:
        try: s = MurckoScaffold.MurckoScaffoldSmiles(mol=m) or "ACYCLIC"
        except Exception: s = None
    _scaf[smi] = s
    return s

def describe(name, keys, note=""):
    keys = set(k for k in keys if isinstance(k, str))
    if not keys:
        return dict(name=name, identities=0, note=note)
    f = key_formula.reindex(list(keys))
    fc = f.groupby(f).size()
    sc = pd.Series({k: scaffold(key_smiles[k]) for k in keys})
    libcount = pd.Series({k: len(key_libset.get(k, ())) for k in keys})
    only_enveda = sum(1 for k in keys if key_libset.get(k) == {"enveda-180"})
    only_np = sum(1 for k in keys if key_libset.get(k) == {"enveda-np-examples"})
    tr_comp = pd.Series({k: train_formula_counts.get(key_formula[k], 0) - 1 for k in keys})
    co_comp = pd.Series({k: coconut_formula_counts.get(key_formula[k], 0) for k in keys}) if coconut_formula_counts else None
    out = dict(name=name, note=note, identities=len(keys), formulas=int(f.nunique()),
               formulas_with_2plus_in_set=int((fc >= 2).sum()), identities_in_shared_formulas=int(fc[fc >= 2].sum()),
               same_formula_pairs_in_set=int((fc * (fc - 1) // 2).sum()),
               scaffolds=int(sc.dropna().nunique()), scaffold_failures=int(sc.isna().sum()),
               acyclic=int((sc == "ACYCLIC").sum()),
               in_sanpier_validation=int(len(keys & val)), in_sanpier_train=int(len(keys & trn)),
               in_massspecgym=int(len({k for k in keys} & msg14)),
               in_coconut=int(len(keys & coconut_keys)) if coconut_keys else None,
               tims_any=int(key_tims_any.reindex(list(keys)).fillna(False).sum()),
               ce_any=int(key_ce_any.reindex(list(keys)).fillna(False).sum()),
               negative_any=int(key_neg_any.reindex(list(keys)).fillna(False).sum()),
               only_in_enveda180=int(only_enveda), only_in_np_examples=int(only_np),
               libraries_per_identity=libcount.value_counts().sort_index().to_dict(),
               train_same_formula_competitors=dict(median=float(tr_comp.median()), p25=float(tr_comp.quantile(.25)), p75=float(tr_comp.quantile(.75)), zero=int((tr_comp == 0).sum()), ge5=int((tr_comp >= 5).sum())),
               coconut_same_formula=dict(median=float(co_comp.median()), p25=float(co_comp.quantile(.25)), p75=float(co_comp.quantile(.75)), zero=int((co_comp == 0).sum()), ge5=int((co_comp >= 5).sum())) if co_comp is not None else None)
    return out

np_ids = ids_by_lib.get("enveda-np-examples", set())
e180 = ids_by_lib.get("enveda-180", set())
tims_ids = set(key_tims_any.index[key_tims_any])
sets = {}
sets["np_examples"] = describe("enveda-np-examples (250 NP timsTOF)", np_ids)
sets["np_examples_x_sanpier_val"] = describe("np-examples ∩ validacion Sanpier", np_ids & val, "candidato a panel NP no visto por Sanpier")
sets["np_examples_x_sanpier_val_x_notMSG"] = describe("np-examples ∩ validacion Sanpier, fuera de MassSpecGym", (np_ids & val) - msg14)
sets["enveda180_x_sanpier_val"] = describe("enveda-180 ∩ validacion Sanpier", e180 & val, "drug-like timsTOF held-out de Sanpier; expuesto a biblioteca y a FPNet/LightGBM")
sets["enveda180_only_x_sanpier_val"] = describe("solo enveda-180 ∩ validacion Sanpier", {k for k in e180 & val if key_libset.get(k) == {"enveda-180"}}, "no aparece en ninguna otra biblioteca de train")
sets["enveda180_x_sanpier_val_x_notMSG"] = describe("enveda-180 ∩ validacion Sanpier, fuera de MassSpecGym", (e180 & val) - msg14)
sets["tims_any_x_sanpier_val"] = describe("cualquier timsTOF ∩ validacion Sanpier", tims_ids & val)
sets["tims_any_x_sanpier_val_x_notMSG_notE180"] = describe("timsTOF no Enveda-180, validacion Sanpier, fuera de MSG", (tims_ids & val) - msg14 - e180)
sets["sanpier_val_all"] = describe("validacion Sanpier completa", val)
sets["sanpier_val_notMSG"] = describe("validacion Sanpier fuera de MassSpecGym", val - msg14)
for lib in libs:
    sets[f"lib_{lib}_x_sanpier_val"] = describe(f"{lib} ∩ validacion Sanpier", ids_by_lib[lib] & val)

# ---------- fugas de identidad ----------
collapse = mk.groupby("metric_key").inchikey14.nunique()
alias = dict(train_inchikey14=int(mk.inchikey14.nunique()), metric_keys=int(mk.metric_key.nunique()),
             metric_keys_merging_2plus_inchikey14=int((collapse >= 2).sum()),
             smiles_multi_fragment=int((mk.normalized_smiles.str.count(r"\.") > 0).sum()),
             smiles_charged=int(mk.normalized_smiles.str.contains(r"\[[^\]]*[+-]\d*\]", regex=True).sum()),
             np_examples_identities_also_in_other_libs=int(sum(1 for k in np_ids if len(key_libset.get(k, ())) > 1)),
             np_examples_in_massspecgym=int(len(np_ids & msg14)),
             enveda180_in_massspecgym=int(len(e180 & msg14)),
             enveda180_identities_also_in_other_libs=int(sum(1 for k in e180 if len(key_libset.get(k, ())) > 1)))
log("alias", alias)

result = dict(generated_utc=pd.Timestamp.utcnow().isoformat(), seconds=round(time.monotonic() - T0, 1),
              train=dict(spectra=int(len(tr)), identities=int(tr.key.nunique()), libraries=libs),
              sanpier=sanpier, massspecgym=dict(keys=len(msg), keys14=len(msg14)),
              coconut=dict(columns=co_cols, formula_column=fcol, key_column=kcol, formulas=len(coconut_formula_counts), keys=len(coconut_keys)),
              alias=alias, sets=sets)
(OUT / "counts_panels.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("identities", "formulas", "formulas_with_2plus_in_set", "same_formula_pairs_in_set", "scaffolds", "in_massspecgym", "tims_any", "ce_any", "only_in_enveda180")} for k, v in sets.items()}, indent=1, ensure_ascii=False))
log("listo")
