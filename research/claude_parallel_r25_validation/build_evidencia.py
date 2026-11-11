"""Ensambla EVIDENCIA.json a partir de los recuentos (counts_*.json), la matriz por motor y las
afirmaciones verificadas/pendientes. Solo lectura; no imprime respuestas reservadas.
Uso: .venv\\Scripts\\python.exe -I research\\claude_parallel_r25_validation\\build_evidencia.py [DOCS]
"""
import hashlib, json, os, sys, time
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
DOCS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("CASMI_PUBLIC_DOCS", r"C:\Users\Arturo\AppData\Local\Temp\claude\C--Kaggle-CASMI-2026\bb6026ce-3bad-4533-b013-dad300af9a83\scratchpad\kaggle_docs"))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def load(name):
    p = HERE / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

panels = load("counts_panels.json"); folds = load("counts_holdout_folds.json"); ext = load("counts_external_instruments.json"); scaf = load("counts_scaffolds.json")
ext_raw = load("counts_external_instruments_unexposed_raw.json")
if ext is not None: ext["unexposed_identities_by_raw_instrument"] = ext_raw

local_sources = {
    "data/train.parquet": "espectros y metadatos de entrenamiento (solo metadatos leidos)",
    "experiments/b0_e00_metric_key/results/metric_keys.parquet": "clave metrica por SMILES (E00)",
    "experiments/r10_r8_confirmation_0479_gpu/cache/public_neural/molecules.parquet": "roster y split de Sanpier",
    "experiments/r10_r8_confirmation_0479_gpu/cache/msg_excluded_keys.json": "identidades MassSpecGym (exclusion)",
    "experiments/r10_r8_confirmation_0479_gpu/upload/queries.parquet": "panel externo R10 (instrumentos)",
    "experiments/r23_teacher_student_enveda/public_training_audit/data_audit.json": "auditoria de datos del bundle Sanpier (copia)",
    "experiments/r23_teacher_student_enveda/public_training_audit/train.py": "entrenamiento Sanpier (copia)",
    "experiments/r23_teacher_student_enveda/public_training_audit/config.json": "config Sanpier (copia)",
    "experiments/r21_signal_confirmation_gpu_v2/diagnosis/public_modules/consensus.py": "consenso leader-safe (modulo publico)",
    "experiments/r21_signal_confirmation_gpu_v2/diagnosis/public_modules/ranking.py": "rrf_order (modulo publico)",
    "data/external/coconut/coconut_structures.parquet": "COCONUT local",
}
sources_local = {}
for rel, role in local_sources.items():
    p = ROOT / rel
    sources_local[rel] = dict(role=role, sha256=sha(p) if p.exists() else None, bytes=p.stat().st_size if p.exists() else None)

public_docs = []
if DOCS.exists():
    for p in sorted(DOCS.rglob("*")):
        if p.is_file():
            ds = p.parent.name.split("__")[0] + "/" + p.parent.name.split("__")[1]
            public_docs.append(dict(dataset=ds, file=p.name, url="https://www.kaggle.com/datasets/" + ds, accessed_utc="2026-11-02", bytes=p.stat().st_size, sha256=sha(p)))

matrix = [
    dict(component="Engine 1 FPNet A+B (casmi26-v3-models fpnet_0/1.pt)", training_data=("train.parquet con holdouts nombrados ('np','nplib','syn','plusk','twin')", "documentado: nombres; desconocido: composicion"),
         weight_selection=("panel np-examples y leaderboard", "documentado"), reference_library=("todo train.parquet + 751 espectros externos (v15)", "documentado"),
         identity=("inchikey14 crudo en pool; clave tautomero-canonica en lista final", "documentado"), alias=("4467 alias, 1541 claves que agrupan >=2 inchikey14; sin desalado/neutralizacion", "verificado"),
         remedy="ninguno publico"),
    dict(component="Engine 1 FPNet full1 (casmi26-fpnet-full1)", training_data=("todos los folds de train", "documentado (texto del congelado); roster desconocido"), weight_selection=("panel np-examples y LB", "documentado"),
         reference_library=("idem", "documentado"), identity=("idem", "documentado"), alias=("idem", "verificado"), remedy="ninguno"),
    dict(component="Engine 1 LightGBM x4 (casmi26-v4b-models)", training_data=("simulacion sim1x del motor v1", "documentado el nombre; filas e identidades desconocidas"), weight_selection=("desconocido", "desconocido"),
         reference_library=("idem", "documentado"), identity=("idem", "documentado"), alias=("idem", "verificado"), remedy="ninguno"),
    dict(component="Engine 1 FPNet fold-safe fold0 (canal PubChem, z_AB + 0.5 z_fold0)", training_data=("train sin fold identidad 0 (55102 filas) ni 250 np-examples (265 filas); 219155 identidades", "documentado SPLIT_AUDIT.json"),
         weight_selection=("fraccion 1/3 fijada en panel NP replay", "documentado"), reference_library=("PubChem 105875489 filas, ±10 ppm, excluye pool", "documentado"), identity=("clave tautomero-canonica", "documentado"),
         alias=("exclusion por clave y por inchikey14 (split.parquet trae ambas)", "verificado"), remedy="folds 1-4 disponibles"),
    dict(component="Engine 2 rankers HistGB (rank_train.npz prvsiyan; sim_rank_rows_nofp.npz megayak)", training_data=("prvsiyan: desconocido; megayak: 2250 moleculas de 7 bibliotecas incl. 250 np-examples, clase 1 y 2 simuladas, pool COCONUT+train", "megayak documentado; prvsiyan desconocido"),
         weight_selection=("priors 0.30/0.60, semillas 0-3, w_pv 0.88 fijos en codigo", "documentado; origen desconocido"), reference_library=("train + COCONUT + ChEBI/LMSD + PubChemLite", "documentado"),
         identity=("inchikey14 crudo en meta; clave canonica en lista", "documentado"), alias=("idem", "verificado"), remedy="ninguno (versiones leak-free de megayak no usadas por el congelado)"),
    dict(component="ICEBERG 2.1 (casmi26-iceberg)", training_data=("MassSpecGym msg_all checkpoint", "documentado MANIFEST/README"), weight_selection=("lam 0.5, top_n 60, cubos 5 eV en paneles syn/np del autor", "documentado; paneles desconocidos"),
         reference_library=("n/a (modelo directo)", "documentado"), identity=("SMILES->InChI round trip propio; RDKit 2025.03.6", "documentado"), alias=("rechaza elementos raros; 13 SMILES rechazados en R10", "verificado"), remedy="exposicion = 28897 claves MSG"),
    dict(component="GLACIER (casmi26-glacier)", training_data=("MassSpecGym checkpoint", "documentado"), weight_selection=("idem ICEBERG", "documentado"), reference_library=("n/a", "documentado"), identity=("idem", "documentado"), alias=("idem", "verificado"), remedy="exposicion = MSG"),
    dict(component="Scorer neural Sanpier (final_model.pt sha 44436b2d)", training_data=("train.parquet; 2430327 espectros; 273833 moleculas; refit final con TODO", "documentado data_audit/training_result"),
         weight_selection=("epoca por MRR diagnostico en validacion aleatoria 10% (27383); pesos de fusion en LB", "documentado"), reference_library=("n/a", "documentado"),
         identity=("stereo-stripped tautomer-canonical InChIKey14; no salt stripping or uncharging", "documentado"), alias=("273833/273833 claves en el universo metrico", "verificado"), remedy="best_validation_model.pt (sha 969d1344)"),
    dict(component="Consenso / fragment check / prior documental / outsiders", training_data=("sin entrenamiento (frag_rescore sin entrenar; prior = conteos PubChem/LOTUS)", "documentado"),
         weight_selection=("leaderboard publico (~125 moleculas); umbrales de promocion PubChem en np-examples", "documentado"), reference_library=("pool_popularity.csv", "documentado"), identity=("clave canonica", "documentado"),
         alias=("n/a", "n/a"), remedy="efecto medido 2-nov: -0.011 MRR en R10"),
    dict(component="DreaMS (hengck23)", training_data=("codificador preentrenado en GeMS; embeddings Enveda-180 y MSG", "documentado listado"), weight_selection=("n/a", "n/a"), reference_library=("candidatos para rangos vacios por masa", "documentado ROLE"),
         identity=("n/a", "n/a"), alias=("n/a", "n/a"), remedy="no puntua"),
]

claims = [
    dict(claim="np-examples ∩ validacion Sanpier = 18 identidades; 17 en MassSpecGym; 0 pares de igual formula", status="verificado", evidence="counts_panels.json sets.np_examples_x_sanpier_val"),
    dict(claim="Las 250 np-examples fueron panel de desarrollo del congelado y consultas del ranker megayak", status="verificado", evidence="congelado seccion 3 ('thresholds ... chosen on these molecules'); README megayak"),
    dict(claim="enveda-180 ∩ validacion Sanpier = 18287 identidades, 53873 pares de igual formula, 2 en MSG", status="verificado", evidence="counts_panels.json / counts_holdout_folds.json"),
    dict(claim="fold identidad 0 de Gluzdov ∩ ese conjunto = 3644 = exclusion exacta de fpnet_fold0 (split.parquet)", status="verificado", evidence="counts_holdout_folds.json; sha de split.parquet = SPLIT_AUDIT"),
    dict(claim="El 0.479 usa final_model.pt de Sanpier (refit con validacion incluida)", status="verificado", evidence="notebook 0.479 lineas 392, 507, 531; training_result.json"),
    dict(claim="ICEBERG/GLACIER son checkpoints MassSpecGym", status="verificado", evidence="MANIFEST.json de ambos paquetes"),
    dict(claim="Copias locales del bundle Sanpier en R23 = bundle publico", status="verificado", evidence="sha256.json del bundle vs sha256sum local"),
    dict(claim="Solo 1 identidad timsTOF en validacion de Sanpier fuera de enveda-180 y de MSG", status="verificado", evidence="counts_panels.json sets.tims_any_x_sanpier_val_x_notMSG_notE180"),
    dict(claim="Panel externo R10: 871/875 espectros Orbitrap", status="verificado", evidence="upload/queries.parquet instrument_type"),
    dict(claim="FPNet A+B vieron casi todo train", status="inferido", evidence="traindata.py holdout_folds nombrados; README fold-safe: 'public FPNet trained on all of them'"),
    dict(claim="Variante larga de Sanpier comparte holdout", status="inferido", evidence="mismo prepare.py y seed 20261023"),
    dict(claim="Rosters de full1, LightGBM, rank_train.npz, fp_single/merged", status="desconocido", evidence="no publicados"),
    dict(claim="Listas de exclusion de fpnet_fold1..4", status="pendiente", evidence="no descargadas; README dice que existen"),
    dict(claim="Ninguna de las 3644 esta entre las 469 estructuras de los 751 espectros externos", status="pendiente", evidence="archivo en casmi26-natural-product-knowledge-table, no local"),
]

stop_rules = [
    "Antes de GPU: A < 300 identidades con isomero en el fold tras exclusiones -> parar.",
    "Antes de GPU: alguna consulta enmascarada con library_max >= 0.87 en smoke de 12 -> parar y auditar alias.",
    "Antes de GPU: fpnet_fold1.pt o su lista de exclusion no verificable -> usar solo fold 0 como calibracion y pedir decision.",
    "Despues de GPU: B0 >= 0.95 MRR@25 en calibracion -> panel saturado; reportar B0x-B0 y cerrar E180-H para P2.",
    "Despues de GPU: recall@25 de B0 < 0.6 -> revisar emulacion de clase 2 antes de seguir.",
    "Despues de GPU: C1 (barajado) >= B1 -> mecanismo refutado; no adoptar.",
    "Despues de GPU: IC95 de B1-B0 incluye 0 en confirmacion -> sin mejora demostrada; no re-ajustar.",
]

out = dict(generated_utc=pd.Timestamp.now("UTC").isoformat(), author="Claude (revision paralela R25)", scope="solo lectura; sin GPU/notebooks/submissions; R24/R25/R26 y reservas selladas no leidos",
           sources_local=sources_local, sources_public=public_docs, matrix=matrix, claims=claims, stop_rules=stop_rules,
           counts=dict(panels=panels, holdout_folds=folds, external_instruments=ext, scaffolds=scaf),
           reproduction=["count_panels.py", "count_holdout_folds.py <dir con structures.parquet y split.parquet>", "count_external_instruments.py", "count_scaffolds.py", "build_evidencia.py"])
(HERE / "EVIDENCIA.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print("EVIDENCIA.json", (HERE / "EVIDENCIA.json").stat().st_size, "bytes; claims", len(claims), "; fuentes publicas", len(public_docs))
