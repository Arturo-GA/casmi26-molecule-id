"""Score frozen analyst predictions against the private answers (run ONLY after FREEZE.json exists).

Usage: python -I score.py <predictions.json> <answers.json> <out_dir>
Outputs per_case.csv, summary.json and a short text summary. CPU one thread.
"""
import os
for n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[n] = '1'
import sys, json, re, collections
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors as D
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/r10_r8_confirmation_0479_gpu/upload'))
from metric_key import metric_key  # noqa: E402

pred = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
ans = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))['cases']
out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
FT = re.compile(r'([A-Z][a-z]?)(\d*)')


def norm_formula(f):
    if not f:
        return None
    c = collections.Counter()
    for el, n in FT.findall(str(f)):
        c[el] += int(n) if n else 1
    return tuple(sorted(c.items()))


def mol(s):
    m = Chem.MolFromSmiles(s) if s else None
    if m is not None:
        Chem.RemoveStereochemistry(m)
    return m


def fp(m):
    return AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m is not None else None


def scaffold(m):
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m)) if m is not None else None
    except Exception:
        return None


def ranked_keys(smiles_list):
    keys, seen = [], set()
    for s in smiles_list:
        k = metric_key(s) if s else None
        if k is None or k in seen:
            continue
        seen.add(k); keys.append((k, s))
        if len(keys) == 25:
            break
    return keys


def rank_of(keys, truth):
    for i, (k, _) in enumerate(keys, 1):
        if k == truth:
            return i
    return 0


def rrf(lists, k=60):
    sc = collections.defaultdict(float)
    first = {}
    for L in lists:
        for i, (key, s) in enumerate(L, 1):
            sc[key] += 1.0 / (k + i)
            first.setdefault(key, s)
    return [(key, first[key]) for key, _ in sorted(sc.items(), key=lambda kv: -kv[1])][:25]


rows = []
for cid, a in sorted(ans.items()):
    p = pred.get(cid)
    truth = a['key']
    tm = mol(a['smiles']); tfp = fp(tm); tsc = scaffold(tm)
    base = ranked_keys(a['base_top25'])
    r_base = rank_of(base, truth)
    row = dict(case=cid, stratum=a['stratum'], base_rank=r_base, base_rank_r53=a['base_rank'],
               truth_formula=a['formula'], truth_mass=a['mass'])
    if not p:
        row.update(missing=True); rows.append(row); continue
    smi = [x.get('smiles') for x in sorted(p.get('top25', []), key=lambda x: x.get('rank', 99))]
    keys = ranked_keys(smi)
    r = rank_of(keys, truth)
    origins = {metric_key(x.get('smiles')): x.get('origen') for x in p.get('top25', []) if x.get('smiles')}
    mols = [mol(s) for _, s in keys]
    fps = [fp(m) for m in mols]
    sims = [DataStructs.TanimotoSimilarity(tfp, f) if (f is not None and tfp is not None) else 0.0 for f in fps]
    bm = [mol(s) for _, s in base]
    bsims = [DataStructs.TanimotoSimilarity(tfp, fp(m)) if (m is not None and tfp is not None) else 0.0 for m in bm]
    top1_formula = D.CalcMolFormula(mols[0]) if mols and mols[0] is not None else None
    hyps = [h.get('formula') for h in p.get('formula_hipotesis', [])]
    tf = norm_formula(a['formula'])
    fused_rrf = rrf([base, keys])
    protected = ([base[0]] if base else []) + [x for x in keys if not base or x[0] != base[0][0]]
    seen = set(); prot = []
    for k_, s_ in protected + base:
        if k_ not in seen:
            seen.add(k_); prot.append((k_, s_))
    row.update(missing=False, n_pred=len(keys), analyst_rank=r,
               analyst_origin_of_truth=origins.get(truth) if r else None,
               top1_formula_ok=(norm_formula(top1_formula) == tf),
               chosen_formula_ok=(norm_formula(p.get('formula_elegida')) == tf),
               truth_formula_in_hypotheses=any(norm_formula(h) == tf for h in hyps),
               tanimoto_top1=round(sims[0], 3) if sims else 0.0, tanimoto_max25=round(max(sims), 3) if sims else 0.0,
               base_tanimoto_top1=round(bsims[0], 3) if bsims else 0.0, base_tanimoto_max25=round(max(bsims), 3) if bsims else 0.0,
               scaffold_top1_ok=(scaffold(mols[0]) == tsc) if mols else False,
               scaffold_any25_ok=any(scaffold(m) == tsc for m in mols),
               n_generated=sum(1 for x in p.get('top25', []) if x.get('origen') == 'generada'),
               class3_judgement=(p.get('posible_clase3') or {}).get('juicio'),
               confidence=p.get('confianza_top1'),
               rrf_rank=rank_of(fused_rrf, truth), protected_rank=rank_of(prot[:25], truth),
               decisive=';'.join(p.get('informacion_decisiva', [])), missing_info=';'.join(p.get('informacion_faltante', [])),
               step_categories=';'.join(s.get('categoria', '') for s in p.get('pasos', [])))
    if r:
        cause = 'acierto' if r == 1 else 'en_lista_mal_ordenada'
    elif not row['chosen_formula_ok'] and not row['top1_formula_ok']:
        cause = 'formula_equivocada'
    else:
        cause = 'formula_correcta_estructura_no_propuesta'
    row['failure_cause'] = cause
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(out / 'per_case.csv', index=False)


def mrr(ranks):
    ranks = np.asarray(ranks)
    return float(np.mean(np.where(ranks > 0, 1.0 / np.maximum(ranks, 1), 0.0))) if len(ranks) else 0.0


summ = {}
for name, g in list(df.groupby('stratum')) + [('TODOS', df)]:
    g = g[~g.missing.astype(bool)] if 'missing' in g else g
    summ[name] = dict(n=int(len(g)), analyst_mrr=mrr(g.analyst_rank), base_mrr=mrr(g.base_rank),
                      analyst_top1=int((g.analyst_rank == 1).sum()), base_top1=int((g.base_rank == 1).sum()),
                      analyst_recall25=int((g.analyst_rank > 0).sum()), base_recall25=int((g.base_rank > 0).sum()),
                      union_recall25=int(((g.analyst_rank > 0) | (g.base_rank > 0)).sum()),
                      rrf_mrr=mrr(g.rrf_rank), protected_mrr=mrr(g.protected_rank),
                      formula_top1_ok=int(g.top1_formula_ok.sum()), formula_in_hypotheses=int(g.truth_formula_in_hypotheses.sum()),
                      mean_tanimoto_max25=float(g.tanimoto_max25.mean()), base_mean_tanimoto_max25=float(g.base_tanimoto_max25.mean()),
                      scaffold_any25=int(g.scaffold_any25_ok.sum()),
                      causes=g.failure_cause.value_counts().to_dict())
d_ok = df[~df.missing.astype(bool)]
c3 = d_ok.stratum.str.startswith('C3')
summ['juicio_clase3_vs_estrato'] = pd.crosstab(d_ok.class3_judgement, c3).to_dict()
summ['top1_correcciones_vs_base'] = int(((d_ok.analyst_rank == 1) & (d_ok.base_rank != 1)).sum())
summ['top1_danos_vs_base'] = int(((d_ok.analyst_rank != 1) & (d_ok.base_rank == 1)).sum())
cat_hit = collections.Counter(); cat_miss = collections.Counter()
for r in d_ok.itertuples():
    cats = set(x for x in str(r.step_categories).split(';') if x)
    (cat_hit if r.analyst_rank > 0 else cat_miss).update(cats)
summ['categorias_en_aciertos_recall25'] = dict(cat_hit.most_common())
summ['categorias_en_fallos'] = dict(cat_miss.most_common())
(out / 'summary.json').write_text(json.dumps(summ, indent=1, default=str), encoding='utf-8')
print(json.dumps({k: v for k, v in summ.items() if k in ('TODOS',)}, indent=1, default=str))
for k, v in summ.items():
    if isinstance(v, dict) and 'n' in v:
        print(f"{k:8s} n={v['n']:2d} analista MRR {v['analyst_mrr']:.3f} Top1 {v['analyst_top1']} R25 {v['analyst_recall25']} | base MRR {v['base_mrr']:.3f} Top1 {v['base_top1']} R25 {v['base_recall25']} | union R25 {v['union_recall25']} | RRF {v['rrf_mrr']:.3f} protegido {v['protected_mrr']:.3f}")
