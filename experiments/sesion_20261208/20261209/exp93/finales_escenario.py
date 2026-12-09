"""EXP93: the four candidate finals vs .531 on the 357 external replay queries, reweighted to the private-test
profile (perfil_test_privado_pesos.json): novelty class 1/2/3 (scenarios base / alt / estres), polarity, NP pathway
(private), neutral mass (enveda-np-examples distribution) and panel block (congeners 0.25 / varied standards 0.75).

Class is read from what each query already has in its replay (no re-masking):
  clase1  the truth InChIKey14 has reference spectra in train.parquet (the library the .531 base searches)
  clase2  no reference spectrum, but the truth is in the .531 candidate pool (casmi26-v2-pool pool_meta)
  clase3  neither (absent from catalogues / only generable)
Weights by raking (iterative proportional fitting) to all marginals at once, capped at 10x the mean.
Delta MRR@25 vs .531 with a family (scaffold) bootstrap; first places gained/lost overall and in class 1.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp23'))
from scaffold_sensitivity import family  # noqa: E402

PROFILE = json.loads((HERE / 'perfil_test_privado_pesos.json').read_text(encoding='utf-8'))
TRAIN = Path(r'C:\casmi_data\competitions\enveda-CASMI26-molecule-id-mass-spectra\train.parquet')
POOL = Path(r'C:\casmi_data\datasets\dmitriigluzdov\casmi26-attributed-v4g-reproduction-assets\casmi26-v2-pool\pool_meta.parquet')
NPT = ROOT / 'research_wide/catalogue_inputs/natural_products.parquet'
PANELS = {'rypar': ROOT / 'exp03/panel', 'ciead': ROOT / 'exp03/panel/ciead', 'myco': ROOT / 'exp07/myco_panel',
          'exp83': ROOT / 'exp83/panel'}
ARMS = {'Exp64': 'actual_frnet_ice_tail_rank', 'FRNet + cola (brazo 1)': 'actual_frnet_tail_rank',
        'FRNet solo': 'actual_frnet_rank', 'Exp19 solo cola': 'tail_only_rank'}
PW = {'Shikimates and Phenylpropanoids': 'shikimato_fenilpropanoide', 'Alkaloids': 'alcaloide',
      'Terpenoids': 'terpenoide', 'Polyketides': 'policetido', 'Amino acids and Peptides': 'aminoacido_peptido',
      'Fatty acids': 'acido_graso', 'Carbohydrates': 'carbohidrato'}
PRIO = ['alcaloide', 'terpenoide', 'shikimato_fenilpropanoide', 'policetido', 'aminoacido_peptido', 'acido_graso', 'carbohidrato']


def rr(x):
    x = np.asarray(x, float)
    return np.where((x >= 1) & (x <= 25), 1 / np.where(x > 0, x, 1), 0.0)


def load():
    labels, pol, mass, panel_of = {}, {}, {}, {}
    for pn, f, spf in [('rypar', ROOT / 'exp03/panel', None), ('ciead', ROOT / 'exp03/panel/ciead', None),
                       ('myco', ROOT / 'exp07/myco_panel', None), ('mfsa', ROOT / 'exp29', 'x'),
                       ('mycoext', ROOT / 'exp83/panel', 'x')]:
        for r in json.loads((f / 'labels.json').read_bytes()):
            labels[r['molecule_id']] = r
            panel_of[r['molecule_id']] = pn
        sp = pd.read_parquet(ROOT / 'exp83/replay/upload/casmi_blind_panel.parquet' if spf else f / 'blind/casmi_blind_panel.parquet')
        for mid, g in sp.groupby('molecule_id'):
            modes = set(g.ionization_mode.str.lower())
            pol[mid] = 'ambas' if {'positive', 'negative'} <= modes else ('solo_negativo' if 'negative' in modes else 'solo_positivo')
    a = pd.read_csv(ROOT / 'exp64/paired.csv').merge(pd.read_csv(ROOT / 'exp85/tail_only_ranks.csv'), on=['panel', 'mid'])
    a = a[['mid', 'baseline_rank'] + list(ARMS.values())]
    b = pd.read_csv(ROOT / 'exp87/p63_ranks.csv').rename(columns={'Unnamed: 0': 'mid'})
    b = b[['mid', 'baseline_rank'] + list(ARMS.values())]
    df = pd.concat([a, b], ignore_index=True).set_index('mid')
    assert df.index.is_unique and len(df) == 357, len(df)
    df['key'] = [labels[m]['truth_metric_key'] for m in df.index]
    df['smiles'] = [labels[m]['smiles'] for m in df.index]
    df['panel'] = [panel_of[m] for m in df.index]
    df['polaridad'] = [pol[m] for m in df.index]
    df['family'] = [family(s) for s in df.smiles]
    from rdkit.Chem import Descriptors, MolFromSmiles
    df['mass'] = [Descriptors.ExactMolWt(MolFromSmiles(s)) for s in df.smiles]
    trk = set(pq.read_table(TRAIN, columns=['inchikey14']).column(0).unique().to_pylist())
    pool = set(pq.read_table(POOL, columns=['key']).column(0).to_pylist())
    df['clase'] = np.where(df.key.isin(trk), 'clase1', np.where(df.key.isin(pool), 'clase2', 'clase3'))
    npt = pd.read_parquet(NPT, columns=['ik14', 'np_pathway']).dropna()
    paths = npt.groupby('ik14').np_pathway.agg(lambda v: set('|'.join(v).split('|')))

    def via(k):
        s = {PW[p] for p in paths.get(k, set()) if p in PW}
        for p in PRIO:
            if p in s:
                return p
        return 'sin_via'
    df['via'] = [via(k) for k in df.key]
    df['bloque'] = np.where(df.panel.isin(['rypar', 'mfsa']), 'un_solo_extracto_congeneres', 'estandares_variados')
    npm = pq.read_table(TRAIN, columns=['inchikey14', 'normalized_smiles'], filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    npm = npm.drop_duplicates('inchikey14')
    npmass = np.array([Descriptors.ExactMolWt(MolFromSmiles(s)) for s in npm.normalized_smiles])
    edges = np.quantile(npmass, [0, .2, .4, .6, .8, 1.0]); edges[0], edges[-1] = 0, 1e9
    df['masa_bin'] = pd.cut(df.mass, edges, labels=[f'q{i}' for i in range(5)]).astype(str)
    return df


def rake(df, targets, iters=200, cap=10.0):
    w = np.ones(len(df))
    for _ in range(iters):
        for col, tgt in targets.items():
            cur = pd.Series(w).groupby(df[col].to_numpy()).sum() / w.sum()
            for lvl, t in tgt.items():
                m = (df[col] == lvl).to_numpy()
                if m.any() and cur.get(lvl, 0) > 0:
                    w[m] *= t / cur[lvl]
        w = np.minimum(w, cap * w.mean())
    return pd.Series(w / w.sum(), index=df.index)


def summarize(df, w, col, seed=9301):
    d = pd.Series(rr(df[col]) - rr(df.baseline_rank), index=df.index)
    w = w.reindex(df.index).fillna(0)
    if w.sum() <= 0:
        return None
    fam_w = w.groupby(df.family).sum(); fam_e = (d * w).groupby(df.family).sum().reindex(fam_w.index)
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(fam_w), size=(10000, len(fam_w)))
    st = fam_e.to_numpy()[draw].sum(1) / np.maximum(fam_w.to_numpy()[draw].sum(1), 1e-12)
    c1 = df.clase == 'clase1'
    return dict(n=int(len(df)), delta=round(float((d * w).sum() / w.sum()), 4),
                ci95=[round(float(q), 4) for q in np.quantile(st, [.025, .975])],
                p_neg=round(float((st < 0).mean()), 3), ess=round(float(w.sum() ** 2 / (w * w).sum()), 1),
                first_gain=int(((df[col] == 1) & (df.baseline_rank != 1)).sum()),
                first_loss=int(((df[col] != 1) & (df.baseline_rank == 1)).sum()),
                c1_first_loss=int((c1 & (df[col] != 1) & (df.baseline_rank == 1)).sum()),
                c1_first_gain=int((c1 & (df[col] == 1) & (df.baseline_rank != 1)).sum()))


def main():
    df = load()
    base_t = dict(polaridad=PROFILE['polaridad_por_molecula'], via=PROFILE['via_quimica']['privado'],
                  bloque={k: v for k, v in PROFILE['bloques_de_panel'].items() if k != 'nota'},
                  masa_bin={f'q{i}': 0.2 for i in range(5)})
    res = dict(composition={c: df[c].value_counts().to_dict() for c in ['clase', 'polaridad', 'via', 'bloque', 'panel', 'masa_bin']},
               scenarios={}, strata={})
    W = {'uniforme': pd.Series(1 / len(df), index=df.index)}
    for sc, cls in PROFILE['novedad_clase']['escenarios'].items():
        W[sc] = rake(df, dict(clase=cls, **base_t))
    for wn, w in W.items():
        res['scenarios'][wn] = {a: summarize(df, w, c) for a, c in ARMS.items()}
        res['scenarios'][wn]['_ess'] = round(float(1 / (w * w).sum()), 1)
    for col in ['clase', 'polaridad', 'via', 'bloque']:
        for lvl in sorted(df[col].unique()):
            sub = df[df[col] == lvl]
            res['strata'][f'{col}={lvl}'] = {a: summarize(sub, W['base'], c) for a, c in ARMS.items()}
    df.drop(columns=['smiles']).to_csv(HERE / 'tabla_357.csv')
    (HERE / 'finales_escenario.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(res['composition'], ensure_ascii=False))
    for wn in W:
        print(wn, {a: (r['delta'], r['ci95'], r['first_gain'], -r['first_loss'], 'c1-', r['c1_first_loss'])
                   for a, r in res['scenarios'][wn].items() if not a.startswith('_')}, 'ess', res['scenarios'][wn]['_ess'])
    for s, v in res['strata'].items():
        print(s, {a: (r['n'], r['delta'], r['ci95']) for a, r in v.items() if r})


if __name__ == '__main__':
    main()
