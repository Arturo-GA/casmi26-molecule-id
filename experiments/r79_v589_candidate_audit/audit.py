"""Read saved CASMI runs and public catalogues. Never runs a prediction notebook."""
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
R78 = EXP / "r78_v589_fresh_confirmation"
CACHE = ROOT / ".cache/r79_v589_core_v1"
sys.path.insert(0, str(ROOT / "tools"))
from metric_key import metric_key


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(obj):
    serialized = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def qid(key):
    return "R78Q_" + hashlib.sha256(("R78|anonymous|" + key).encode()).hexdigest()[:18]


def position(smiles, truth, key):
    return next((i for i, s in enumerate(smiles, 1) if key(s) == truth), 0)


def identities():
    lookup = pd.read_parquet(EXP / "r70_parent_feasibility_census/upload/reference_identity_lookup.parquet")
    structures = pd.read_parquet(EXP / "r27_fragment_presence_student/sources/structures.parquet",
                                 columns=["smiles", "scaffold_group"])
    refs = lookup.merge(structures, left_on="normalized_smiles", right_on="smiles", validate="one_to_one")
    canon = pd.read_parquet(EXP / "r35_open_retrieval/catalogue/representations.parquet", columns=["smiles", "key"])
    known = dict(zip(canon.smiles, canon.key))
    known.update(refs.dropna(subset=["metric_key"]).set_index("smiles").metric_key.to_dict())

    @lru_cache(None)
    def key(smiles):
        return known.get(smiles) or metric_key(smiles)

    return refs, key


def load_pool():
    inventory = read(CACHE / "v43_mounted_input_hashes.json")
    receipt = read(CACHE / "v43_execution_receipt.json")
    assert sha(CACHE / "v43_mounted_input_hashes.json") == receipt["mounted_input_inventory"]["sha256"]
    for name in ["pool_meta.parquet", "pool_popularity.csv"]:
        mounted, = [r for r in inventory if r["path"].endswith("/" + name)]
        path = CACHE / name
        assert path.stat().st_size == mounted["bytes"]
        with path.open("rb") as stream:
            head = stream.read(4 * 1024**2)
            stream.seek(-4 * 1024**2, 2)
            assert hashlib.sha256(head + stream.read()).hexdigest() == mounted["sha256_head_tail"]
    pool = pd.read_parquet(CACHE / "pool_meta.parquet")
    cols = ["pool_row", "inchikey14", "pubchem_cid", "compound_name", "pop"]
    annotations = pd.read_csv(CACHE / "pool_popularity.csv", usecols=cols).sort_values("pool_row")
    assert len(pool) == 710701 and np.array_equal(pool.pid, np.arange(len(pool)))
    assert np.array_equal(pool.pid, annotations.pool_row) and np.array_equal(pool.key, annotations.inchikey14)
    assert pool.mass.is_monotonic_increasing and np.isfinite(annotations["pop"]).all()
    return pool.join(annotations.set_index("pool_row")[["pubchem_cid", "compound_name", "pop"]])


def mass_window(pool, mass, rounding=0):
    # Union of possible windows when rounding>0, intersection when rounding<0.
    low = (mass - rounding) * (1 - 1e-5)
    high = (mass + rounding) * (1 + 1e-5)
    return pool.iloc[pool.mass.searchsorted(low):pool.mass.searchsorted(high, side="right")]


def generation_diagnosis(parents, products, generated, truth, key):
    if position(generated, truth, key):
        return "respuesta_admitida"
    if position([p["raw"] for p in products], truth, key):
        return "respuesta_cruda_filtrada"
    if not any(p["matching_combos"] for p in parents):
        return "ningun_padre_con_cambio_de_masa_compatible"
    if not products:
        return "cambio_de_masa_compatible_sin_producto_entregado"
    if not generated:
        return "productos_entregados_todos_descartados"
    return "otras_estructuras_admitidas"


def audit_r78(pool, refs, key):
    official = read(R78 / "R78_KAGGLE_PREDICCIONES.json")
    report = read(R78 / "RESULTS.json")
    results = {r["query"]: r for r in report["per"]}
    ids = set(results)
    assert seal(official["rows"]) == report["lock"] == official["lock"]
    assert sha(CACHE / "r68_engine1_trace.jsonl") == official["trace_sha"]
    assert sha(CACHE / "submission.csv") == official["pre_ext_sha"]
    assert sha(CACHE / "r78_comp/test.parquet") == official["query_sha"]
    assert seal(read(CACHE / "v43_execution_receipt.json")) == official["core_v43_sha"]
    assert official["extlib"]["hits"] == official["extlib"]["promoted"] == 0
    traces = [json.loads(line) for line in (CACHE / "r68_engine1_trace.jsonl").read_bytes().splitlines()]
    assert len(traces) == len(ids) == 40 and {t["query_id"] for t in traces} == ids
    keys = {qid(k): k for k in refs.metric_key.dropna().unique()}
    selected_keys = [keys[q] for q in ids]
    selected_refs = refs[refs.metric_key.isin(selected_keys)]
    scaffolds = selected_refs.groupby("metric_key").scaffold_group
    assert scaffolds.nunique().eq(1).all()
    scaffolds = scaffolds.first()
    selected = {q: dict(key=keys[q], scaffold=int(scaffolds[keys[q]]), stratum=r["stratum"],
                        withdrawn=r["withdrawn"]) for q, r in results.items()}
    assert seal(selected) == read(R78 / "launch_receipt.json")["target_commitment"]
    full_lists = read(CACHE / "e004_candidate_inputs.json")
    assert all(set(channel) == ids for channel in full_lists.values())
    assert full_lists["engine2"] == read(CACHE / "eng_lists.json")
    guard = read(CACHE / "r68_frozen_recovery_check.json")
    assert guard["engine2_coverage"] == official["engine2"]
    for channel, column in [("engine2", "smiles"), ("pubchem", "pc")]:
        count = sum(len(x[column]) for x in full_lists[channel].values())
        assert count == guard[channel]["candidate_count"] and guard[channel]["remaining_forbidden"] == 0
    frozen = pd.read_parquet(CACHE / "frozen_candidate_evidence.parquet").groupby("molecule_id")
    outsiders = pd.read_parquet(CACHE / "outsider_evidence.parquet").groupby("molecule_id").smiles.agg(list)
    final = pd.read_csv(CACHE / "submission.csv").set_index("molecule_id").smiles
    query = pd.read_parquet(CACHE / "r78_comp/test.parquet")
    assert len(query) == 71 and set(query.adduct) == {"[M+H]+"}
    assert set(query.instrument_type) == {"timsTOF"} and query.collision_energy_ev.map(len).eq(1).all()
    mask = read(CACHE / "r78_payload/reference_mask.json")
    windows = read(CACHE / "r68_main_mask.json")["main_pool"]["windows"]
    assert len(windows) == 2 * len(traces)
    rows = []
    for i, t in enumerate(traces):
        q = t["query_id"]
        r, truth = results[q], keys[q]
        assert (truth in mask["forbidden_metric_keys"]) == r["withdrawn"]
        before = mass_window(pool, t["target_mass"])
        hits = before[before.smiles.map(key) == truth]
        assert len(hits) == 1 and metric_key(hits.iloc[0].smiles) == truth
        hit = hits.iloc[0]
        received = t["recovered_candidates"]
        retained = {c["pid"] for c in received}
        removed = set(before.pid) - retained
        assert retained <= set(before.pid)
        assert len(received) == len(retained) and all(pool.at[c["pid"], "smiles"] == c["smiles"] for c in received)
        assert removed == ({hit.pid} if r["withdrawn"] else set())
        expected_window = dict(rows_before=len(before), removed=len(removed),
                               rows_after=len(retained), remaining_forbidden=0)
        assert windows[2*i] == windows[2*i+1] == expected_window
        a = t["generation_audit"]
        assert a["audit_complete"] and not a["observer_errors"] and a["generation_exception"] is None
        parents, products = a["parents"], a["products"]
        generated = [c["smiles"] for c in t["generated_proposals"]]
        diag = generation_diagnosis(parents, products, generated, truth, key)
        frozen_list = frozen.get_group(q).sort_values("baseline_rank").smiles
        positions = {}
        for channel in ("prefusion", "base_tail", "fusion_overflow"):
            positions[channel] = position(full_lists[channel][q], truth, key)
        positions["motor2"] = position(full_lists["engine2"][q]["smiles"], truth, key)
        positions["pubchem"] = position(full_lists["pubchem"][q]["pc"], truth, key)
        positions["antes_redes"] = position(frozen_list, truth, key)
        positions["en_candidatas_neurales_adicionales"] = truth in {key(s) for s in outsiders.get(q, [])}
        final_smiles = final[q].split(";")
        assert [key(s) for s in final_smiles] == official["rows"][q]["baseline"]
        assert position(final_smiles, truth, key) == r["base_rank"]
        candidates = ([c["smiles"] for c in received] + generated)
        reached = bool(position(candidates, truth, key) or any(positions.values()))
        rows.append(dict(consulta=q, identidad=truth, nombre_registro=hit.compound_name, formula=hit.formula,
                         grupo=r["stratum"], retirada=r["withdrawn"], esqueleto=int(scaffolds[truth]),
                         espectros=int((query.molecule_id == q).sum()), masa_observada=t["target_mass"],
                         listado_coconut=bool(hit.src & 2), cid_pubchem=int(hit.pubchem_cid),
                         filas_ventana_original=len(before), rivales_misma_formula=int((before.formula == hit.formula).sum()-1),
                         respuesta_ventana_original=True, respuesta_recuperacion_directa=hit.pid in retained,
                         padres_visitados=len(parents), padres_con_cambio_de_masa=sum(p["matching_combos"]>0 for p in parents),
                         productos_crudos=len(products),
                         productos_rechazados_por_masa=sum(p["status"] == "rejected_mass" for p in products),
                         propuestas_generadas=len(generated), diagnostico_generacion=diag,
                         respuesta_generada_v589=bool(position(generated, truth, key)), **positions,
                         presente_antes_final=reached, puesto_final=r["base_rank"], generada_r77_archivo=r["generated"],
                         foco17=not r["base_rank"] and not r["generated"], library_max=r["library_max"],
                         lider_misma_formula=CalcMolFormula(Chem.MolFromSmiles(final_smiles[0])) == hit.formula))
    return pd.DataFrame(rows).sort_values("consulta")


def popularity_ranks(candidates, truth, key):
    scores = candidates["pop"].groupby(candidates.smiles.map(key)).max()
    assert truth in scores
    score = scores[truth]
    return int((scores > score).sum()+1), int((scores >= score).sum())


def compare_panels(pool, refs, key, cases):
    archive = pd.DataFrame(read(EXP / "b0_e01_panels/results/per_query.json"))
    cohort = archive[archive.panel.isin(["enveda-np-examples", "enveda-180"]) & (archive["mode"] == "C2")]
    assert len(cohort) == cohort.key.nunique() == 500
    prior = read(EXP / "r71_chemical_case_review/evaluation_v1/case_results.json")["records"]
    r74keys = {r["true_metric_key"] for r in prior}
    assert len(r74keys) == 40 and r74keys.isdisjoint(cases.identidad)
    r78keys = set(cases.identidad)
    old = r78keys | r74keys
    sc = refs[refs.metric_key.isin(set(cohort.key) | old)].groupby("metric_key").scaffold_group
    assert sc.nunique().eq(1).all()
    scaffolds = sc.first()
    old_scaffolds = set(scaffolds.loc[sorted(old)])
    views = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "normalized_smiles", "adduct",
                          "ionization_mode"], filters=[("instrument_type", "=", "timsTOF"),
                          ("ingest_lib", "in", list(cohort.panel.unique())),
                          ("normalized_smiles", "in", list(refs[refs.metric_key.isin(cohort.key)].smiles))]).to_pandas()
    views["key"] = views.normalized_smiles.map(key)
    grouped = views.groupby(["ingest_lib", "key"])
    rows = []
    for r in cohort.itertuples():
        original = mass_window(pool, r.mass)
        hits = original[original.smiles.map(key) == r.key]
        assert not hits.empty and all(metric_key(s) == r.key for s in hits.smiles)
        # E01 archived measured neutral masses to 4 decimals. Test both envelope bounds.
        best, worst = popularity_ranks(original, r.key, key)
        inner = popularity_ranks(mass_window(pool, r.mass, -0.00005), r.key, key)
        outer = popularity_ranks(mass_window(pool, r.mass, 0.00005), r.key, key)
        acquisition = grouped.get_group((r.panel, r.key))
        rows.append(dict(biblioteca=r.panel, identidad=r.key, esqueleto=scaffolds[r.key],
                         comparte_esqueleto_r74_r78=scaffolds[r.key] in old_scaffolds, identidad_en_r78=r.key in r78keys,
                         masa_observada_e01=r.mass, aductos_timsTOF_disponibles=acquisition.adduct.nunique(),
                         polaridades_timsTOF_disponibles=acquisition.ionization_mode.nunique(),
                         respuesta_en_ventana=True, filas_ventana_v589=len(original),
                         fuente_coconut=bool((hits.src & 2).any()), anotacion_cid=bool((hits.pubchem_cid > 0).any()),
                         rank_pop_mejor=best, rank_pop_peor=worst, lider_unico_pop=worst == 1,
                         lider_unico_pop_estable_redondeo=(outer[1] == 1) == (inner[1] == 1),
                         puesto_historico_e01_sin_espectros_identidad=r.rank,
                         lider_historico_e01_misma_formula=r.winner_same_formula))
    return pd.DataFrame(rows).sort_values(["biblioteca", "identidad"])


def main():
    assert rdBase.rdkitVersion == "2026.03.3"
    for name, digest in read(HERE / "fuentes.json")["sha256"].items():
        assert sha(ROOT / name) == digest, name
    refs, key = identities()
    pool = load_pool()
    cases = audit_r78(pool, refs, key)
    panel = compare_panels(pool, refs, key, cases)
    for name, frame in [("casos_r78.csv", cases), ("comparacion_500.csv", panel)]:
        frame.to_csv(HERE / name, index=False, lineterminator="\n")
    print(cases[cases.foco17].diagnostico_generacion.value_counts())
    print(panel.groupby("biblioteca")[["respuesta_en_ventana", "fuente_coconut", "anotacion_cid", "lider_unico_pop"]].sum())


if __name__ == "__main__":
    main()
