"""Experimento 3, prueba previa (solo CPU, sin GPU, sin Kaggle, sin tocar el proyecto).

Recompone fuera de linea las capas del notebook 0.479 a partir de las exportaciones de R10
(neural_candidate_features.parquet = 25 candidatos finales por consulta con rango congelado,
rangos por motor, ICE/GL y puntajes neurales) y mide MRR@25 de cada ablacion sobre el panel
R10 (384 confirmacion, 128 calibracion, 512 total). Lee las etiquetas de R10, que no son
reservas selladas (evaluate.py y audit_local.py ya las abrieron).

Capas del 0.479 segun el codigo decodificado (consensus.py, post.py, capa final del notebook):
  frozen   = salida del 0.465 congelado (baseline_rank)
  V1       = RRF lider 0.25 / resto 0.25 (receta 0.466)
  V2       = lider 0.25 / resto 0.50 (0.468)
  CUSTOM   = lider 0.25 / resto 0.75 (entrada de la capa final)
  final    = lider del fragment check (3 movimientos en R10) + resto CUSTOM reordenado por el
             prior documental (pop/spectral/NP) con el lider viejo fijado en rango 2.
Sin pool_popularity.csv en local, el prior se aisla por diferencia con la lista final.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
R10 = Path(r"C:\Kaggle\CASMI 2026\experiments\r10_r8_confirmation_0479_gpu")
OUT = Path(__file__).resolve().parent
H25 = sum(1.0 / k for k in range(1, 26))

# ---------- utilidades identicas a ranking.py / consensus.py ----------
def stable_rank(values):
    values = np.asarray(values, dtype=float)
    assert np.isfinite(values).all()
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks

def rrf_order(neural_scores, weight, offset=3.0):
    n = len(neural_scores)
    baseline = np.arange(1, n + 1)
    if weight == 0:
        return np.arange(n)
    ranks = stable_rank(neural_scores)
    return np.argsort(-(1 / (offset + baseline) + weight / (offset + ranks)), kind="stable")

def leader_safe_order(scores, w_top, w_mid, offset=3.0):
    s = np.asarray(scores, dtype=float)
    first = np.asarray(rrf_order(s, w_top, offset), dtype=int)
    if w_mid == w_top:
        return first
    lead = int(first[0])
    rest = [int(i) for i in rrf_order(s, w_mid, offset) if int(i) != lead]
    return np.asarray([lead] + rest, dtype=int)

def rr(keys, target):
    return next((1.0 / (i + 1) for i, k in enumerate(keys[:25]) if k == target), 0.0)

def ci(delta, groups, seed=10101, n=5000):
    delta = np.asarray(delta, float)
    unique, ix = np.unique(groups, return_inverse=True)
    counts = np.bincount(ix); sums = np.bincount(ix, weights=delta)
    rng = np.random.default_rng(seed); values = []
    for start in range(0, n, 100):
        sampled = rng.integers(0, len(unique), (min(100, n - start), len(unique)))
        values.extend((sums[sampled].sum(1) / counts[sampled].sum(1)).tolist())
    lo, hi = np.quantile(values, [.025, .975])
    return dict(delta=float(delta.mean()), ci95=[float(lo), float(hi)], clusters=int(len(unique)))

# ---------- datos ----------
nf = pd.read_parquet(R10 / "output/neural_candidate_features.parquet")
rp = json.load(open(R10 / "output/r10_ranked_predictions.json", encoding="utf-8"))
final_keys = dict(zip(rp["ids"], rp["baseline"]))
integrity = json.load(open(R10 / "output/r10_baseline_integrity.json", encoding="utf-8"))
moved = set(integrity["merge"]["moved_ids"])
labels = {r["molecule_id"]: r for r in json.load(open(R10 / "output/r10_payload/labels.json", encoding="utf-8"))}
conf_ids = [r["molecule_id"] for r in json.load(open(R10 / "output/r10_payload/confirmation_labels.json", encoding="utf-8"))]
cal_ids = [r["molecule_id"] for r in json.load(open(R10 / "output/r10_payload/calibration_labels.json", encoding="utf-8"))]
formula_of = {m["smiles"]: m["formula"] for m in json.load(open(R10 / "output/r10_features/molecules.json", encoding="utf-8"))}
assert set(conf_ids) | set(cal_ids) == set(labels) == set(final_keys) and len(labels) == 512

# ---------- reconstruccion de capas ----------
orderings = {}            # nombre -> {mid: [claves]}
per_mol = {}              # diagnosticos por molecula
checks = dict(final_top1_equals_custom_top1=0, final_rest_equals_custom_rest=0, moved_seen=0)
NAMES = ["final_0479", "sin_fragment_check", "sin_prior_documental", "custom_025_075", "v2_025_050",
         "v1_025_025_0466", "v4_025_100", "frozen_0465", "solo_neural", "solo_main", "solo_prefusion",
         "solo_engine2", "solo_pubchem", "solo_ice", "solo_gl", "azar_esperado", "oraculo_25"]
for n_ in NAMES:
    orderings[n_] = {}

for mid, g in nf.groupby("molecule_id", sort=False):
    g = g.sort_values("baseline_rank", kind="stable")
    assert g.baseline_rank.tolist() == list(range(1, 26))
    keys = g.metric_key.tolist(); smi = g.smiles.tolist()
    ns = g.neural_score.to_numpy(float)
    final = final_keys[mid]
    assert set(final) == set(keys) and len(set(keys)) == 25
    frozen = keys
    v1 = [keys[i] for i in leader_safe_order(ns, .25, .25)]
    v2 = [keys[i] for i in leader_safe_order(ns, .25, .50)]
    custom = [keys[i] for i in leader_safe_order(ns, .25, .75)]
    v4 = [keys[i] for i in leader_safe_order(ns, .25, 1.0)]
    if mid in moved:
        checks["moved_seen"] += 1
        assert final[0] != custom[0]
        nofrag = [custom[0]] + [k for k in final if k != custom[0]]
        noprior = [final[0]] + [k for k in custom if k != final[0]]
    else:
        assert final[0] == custom[0], mid
        checks["final_top1_equals_custom_top1"] += 1
        nofrag = final
        noprior = custom
    if final[1:] == custom[1:]:
        checks["final_rest_equals_custom_rest"] += 1
    neural_only = [keys[i] for i in np.argsort(-ns, kind="stable")]

    def by_rank(col):
        v = g[col].to_numpy(float)
        present = [i for i in np.argsort(v, kind="stable") if v[i] > 0]
        absent = [i for i in range(25) if not v[i] > 0]
        return [keys[i] for i in present + absent]

    def by_value(col):
        v = g[col].to_numpy(float)
        fin = np.isfinite(v)
        present = [i for i in np.argsort(-np.where(fin, v, -np.inf), kind="stable") if fin[i]]
        absent = [i for i in range(25) if not fin[i]]
        return [keys[i] for i in present + absent]

    truth = labels[mid]["key"]
    present = truth in keys
    o = dict(final_0479=final, sin_fragment_check=nofrag, sin_prior_documental=noprior, custom_025_075=custom,
             v2_025_050=v2, v1_025_025_0466=v1, v4_025_100=v4, frozen_0465=frozen, solo_neural=neural_only,
             solo_main=by_rank("main_rank"), solo_prefusion=by_rank("prefusion_rank"), solo_engine2=by_rank("engine2_rank"),
             solo_pubchem=by_rank("pubchem_rank"), solo_ice=by_value("ice"), solo_gl=by_value("gl"))
    for name, lst in o.items():
        orderings[name][mid] = lst
    # controles analiticos: permutacion aleatoria de los mismos 25 y oraculo de orden
    orderings["azar_esperado"][mid] = H25 / 25 if present else 0.0
    orderings["oraculo_25"][mid] = 1.0 if present else 0.0
    tf = labels[mid]["formula"]
    cand_formulas = [formula_of.get(s, "?") for s in smi]
    same_formula_n = sum(f == tf for f in cand_formulas)
    pos_final = final.index(truth) + 1 if present else 0
    above_same_formula = sum(1 for k, s in zip(smi, smi) if False)  # placeholder, calculado abajo
    key_to_formula = dict(zip(keys, cand_formulas))
    above = [key_to_formula[k] for k in final[:pos_final - 1]] if present else []
    per_mol[mid] = dict(
        split="confirmation" if mid in set(conf_ids) else "calibration",
        present=present, pos_final=pos_final, library_max=float(g.library_max.iloc[0]),
        n_spectra=int(g.n_spectra.iloc[0]), n_adducts=int(g.n_adducts.iloc[0]),
        same_formula_candidates=int(same_formula_n), truth_formula=tf,
        top1_same_formula_as_truth=bool(key_to_formula[final[0]] == tf),
        n_above_same_formula=int(sum(f == tf for f in above)), n_above_other_formula=int(sum(f != tf for f in above)),
        main_has_truth=bool(float(g.loc[g.metric_key == truth, "main_rank"].iloc[0]) > 0) if present else None,
        engine2_has_truth=bool(float(g.loc[g.metric_key == truth, "engine2_rank"].iloc[0]) > 0) if present else None,
        pubchem_has_truth=bool(float(g.loc[g.metric_key == truth, "pubchem_rank"].iloc[0]) > 0) if present else None,
        ice_has_truth=bool(np.isfinite(float(g.loc[g.metric_key == truth, "ice"].iloc[0]))) if present else None,
        gl_has_truth=bool(np.isfinite(float(g.loc[g.metric_key == truth, "gl"].iloc[0]))) if present else None,
    )

print("CHECKS", json.dumps(checks), "| esperado: top1 igual en 509, resto igual en 13 (512-499 reordenados), movidos 3")

# ---------- metricas ----------
def scores_for(name, ids):
    out = []
    for mid in ids:
        v = orderings[name][mid]
        out.append(float(v) if isinstance(v, float) else rr(v, labels[mid]["key"]))
    return np.asarray(out)

panels = {"confirmation_384": conf_ids, "calibration_128": cal_ids, "total_512": conf_ids + cal_ids}
results = {}
for pname, ids in panels.items():
    groups = [labels[m]["scaffold"] for m in ids]
    base = scores_for("final_0479", ids)
    table = {}
    for name in NAMES:
        s = scores_for(name, ids)
        row = dict(mrr25=float(s.mean()), top1=int((s == 1).sum()), recall25=int((s > 0).sum()), n=len(ids))
        if name != "final_0479" and name not in ("azar_esperado",):
            row["delta_vs_final"] = ci(s - base, groups)
            row["improved"] = int((s > base).sum()); row["worsened"] = int((s < base).sum())
        elif name == "azar_esperado":
            row["delta_vs_final"] = dict(delta=float((s - base).mean()), ci95=None, clusters=None)
        table[name] = row
    results[pname] = table

# ---------- estratos (solo confirmacion 384) ----------
pm = pd.DataFrame.from_dict(per_mol, orient="index")
pm_c = pm[pm.split == "confirmation"].copy()
strata = {}
def stratum(name, mask):
    ids = pm_c.index[mask].tolist()
    if not ids: return
    groups = [labels[m]["scaffold"] for m in ids]
    base = scores_for("final_0479", ids)
    d = dict(n=len(ids), recall25=int(sum(per_mol[m]["present"] for m in ids)))
    for nm in ("final_0479", "frozen_0465", "custom_025_075", "sin_prior_documental", "solo_neural", "solo_main", "solo_engine2", "solo_pubchem"):
        s = scores_for(nm, ids); d[nm] = dict(mrr25=float(s.mean()), top1=int((s == 1).sum()))
        if nm != "final_0479": d[nm]["delta_vs_final"] = ci(s - base, groups) if len(set(groups)) > 1 else None
    strata[name] = d
q = pm_c.library_max.quantile([1/3, 2/3]).tolist()
stratum(f"library_max_bajo_<{q[0]:.3f}", pm_c.library_max < q[0])
stratum(f"library_max_medio", (pm_c.library_max >= q[0]) & (pm_c.library_max < q[1]))
stratum(f"library_max_alto_>={q[1]:.3f}", pm_c.library_max >= q[1])
stratum("un_espectro", pm_c.n_spectra == 1)
stratum("varios_espectros", pm_c.n_spectra > 1)
stratum("respuesta_en_25", pm_c.present)
stratum("respuesta_en_25_con_isomeros_en_lista", pm_c.present & (pm_c.same_formula_candidates > 1))
stratum("respuesta_en_25_sin_isomeros_en_lista", pm_c.present & (pm_c.same_formula_candidates == 1))

# diagnostico de isomeros en la lista final (confirmacion)
pres = pm_c[pm_c.present].copy()
for col in ("main_has_truth", "engine2_has_truth", "pubchem_has_truth", "ice_has_truth", "gl_has_truth", "top1_same_formula_as_truth"):
    pres[col] = pres[col].astype(bool)
iso = dict(
    presentes=int(len(pres)), top1_correcto=int((pres.pos_final == 1).sum()),
    errores_de_orden=int((pres.pos_final > 1).sum()),
    errores_con_top1_de_misma_formula=int(((pres.pos_final > 1) & pres.top1_same_formula_as_truth).sum()),
    errores_con_solo_isomeros_por_encima=int(((pres.pos_final > 1) & (pres.n_above_other_formula == 0)).sum()),
    errores_con_alguna_otra_formula_por_encima=int(((pres.pos_final > 1) & (pres.n_above_other_formula > 0)).sum()),
    mediana_isomeros_en_lista_cuando_presente=float(pres.same_formula_candidates.median()),
    presentes_en_main=int(pres.main_has_truth.sum()), presentes_en_engine2=int(pres.engine2_has_truth.sum()),
    presentes_en_pubchem=int(pres.pubchem_has_truth.sum()), con_ice=int(pres.ice_has_truth.sum()), con_gl=int(pres.gl_has_truth.sum()),
    solo_pubchem_la_tiene=int((pres.pubchem_has_truth & ~pres.main_has_truth & ~pres.engine2_has_truth).sum()),
    solo_main_la_tiene=int((pres.main_has_truth & ~pres.pubchem_has_truth & ~pres.engine2_has_truth).sum()),
    solo_engine2_la_tiene=int((pres.engine2_has_truth & ~pres.pubchem_has_truth & ~pres.main_has_truth).sum()),
    ningun_motor_la_marca=int((~pres.engine2_has_truth & ~pres.pubchem_has_truth & ~pres.main_has_truth).sum()),
)

# rejilla de pesos del consenso (descriptiva; elegir un peso aqui seria post hoc sobre el mismo panel)
grid = {}
groups_c = [labels[m]["scaffold"] for m in conf_ids]
base_c = scores_for("final_0479", conf_ids)
neural_by_mid = {mid: g.sort_values("baseline_rank", kind="stable") for mid, g in nf.groupby("molecule_id", sort=False)}
for w_top in (0.0, 0.25, 0.5, 1.0):
    for w_mid in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        vals = []; top1_changed = 0
        for mid in conf_ids:
            g = neural_by_mid[mid]; keys = g.metric_key.tolist(); ns = g.neural_score.to_numpy(float)
            order = leader_safe_order(ns, w_top, w_mid)
            lst = [keys[i] for i in order]; top1_changed += int(order[0] != 0)
            vals.append(rr(lst, labels[mid]["key"]))
        s = np.asarray(vals)
        grid[f"w_top={w_top}|w_mid={w_mid}"] = dict(mrr25=float(s.mean()), top1=int((s == 1).sum()), top1_changed_vs_frozen=top1_changed,
                                                   delta_vs_final=ci(s - base_c, groups_c))

out = dict(checks=checks, H25_over_25=H25 / 25, panels=results, strata_confirmation=strata, isomer_diagnostic_confirmation=iso,
           consensus_weight_grid_confirmation=grid,
           layer_constants_r10=dict(leader_moves=len(moved), ranks_reordered=integrity["merge"]["ranks_reordered"],
                                    old_leader_pinned=integrity["merge"]["old_leader_pinned"], outsider_fills=integrity["merge"]["outsider_fills"],
                                    lib_hit_molecules=integrity["merge"]["lib_hit_molecules"], fragment_check_changed_rows=integrity["physical"]["changed_rows"],
                                    fragment_check_adjacent_swaps=integrity["physical"]["adjacent_swaps"]))
(OUT / "exp3_pretest_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
pm.to_csv(OUT / "exp3_pretest_per_molecule.csv", encoding="utf-8")

# ---------- tabla ----------
lines = []
for pname, table in results.items():
    lines.append(f"\n### {pname}\n")
    lines.append("| orden | MRR@25 | Top1 | Recall25 | delta vs final | IC95 esqueleto | mejora/empeora |")
    lines.append("|---|---|---|---|---|---|---|")
    for name in NAMES:
        r = table[name]; d = r.get("delta_vs_final")
        ds = f"{d['delta']:+.4f}" if d else ""
        cs = f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]" if d and d.get("ci95") else ""
        iw = f"{r['improved']}/{r['worsened']}" if "improved" in r else ""
        lines.append(f"| {name} | {r['mrr25']:.4f} | {r['top1']} | {r['recall25']} | {ds} | {cs} | {iw} |")
lines.append("\n### estratos (confirmacion 384)\n")
lines.append("| estrato | n | recall25 | final | frozen | custom | sin prior | solo neural | solo main | solo engine2 | solo pubchem |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
for k, d in strata.items():
    lines.append(f"| {k} | {d['n']} | {d['recall25']} | {d['final_0479']['mrr25']:.4f} | {d['frozen_0465']['mrr25']:.4f} | {d['custom_025_075']['mrr25']:.4f} | {d['sin_prior_documental']['mrr25']:.4f} | {d['solo_neural']['mrr25']:.4f} | {d['solo_main']['mrr25']:.4f} | {d['solo_engine2']['mrr25']:.4f} | {d['solo_pubchem']['mrr25']:.4f} |")
lines.append("\n### diagnostico de isomeros (confirmacion, respuesta presente en los 25)\n")
for k, v in iso.items():
    lines.append(f"- {k}: {v}")
lines.append("\n### rejilla de pesos del consenso (confirmacion 384; descriptiva, sin seleccion)\n")
lines.append("| w_top | w_mid | MRR@25 | Top1 | top1 cambiado vs congelado | delta vs final | IC95 |")
lines.append("|---|---|---|---|---|---|---|")
for k, d in grid.items():
    wt, wm = k.split("|"); c = d["delta_vs_final"]
    lines.append(f"| {wt.split('=')[1]} | {wm.split('=')[1]} | {d['mrr25']:.4f} | {d['top1']} | {d['top1_changed_vs_frozen']} | {c['delta']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] |")
(OUT / "exp3_pretest_table.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
