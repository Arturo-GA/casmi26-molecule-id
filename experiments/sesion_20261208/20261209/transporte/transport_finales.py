"""Enveda-weighted comparison of the four final candidates on the native .531 replays.

Weights: each of the public Enveda NP examples (train.parquet, ingest_lib=enveda-np-examples)
spreads one unit of mass over the external replay queries with a Gaussian kernel on
  - neutral mass (log ratio / log 1.25),
  - median peak count (log ratio / log 2),
  - ion modes present ({[M+H]+}, {[M-H]-} or both; mismatch = +1),
  - instrument family (timstof/orbitrap/qtof; mismatch = +1),
  - NP pathway from the LOTUS/NPClassifier table (both known and disjoint = +1).
d^2 is the sum of squares; K = exp(-d^2/2). Variants drop the chemistry or instrument term.
Delta MRR@25 vs .531 with a family (scaffold) bootstrap, effective sample size and strata.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'research_wide'))
from enveda_transfer import characterize, FIELDS  # noqa: E402
sys.path.insert(0, str(ROOT / 'exp23'))
from scaffold_sensitivity import family  # noqa: E402

PANELS = {'rypar': ROOT / 'exp03/panel', 'ciead': ROOT / 'exp03/panel/ciead', 'myco': ROOT / 'exp07/myco_panel'}
TRAIN = Path(r'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\data\train.parquet')
NP = pd.read_parquet(ROOT / 'research_wide/catalogue_inputs/natural_products.parquet',
                     columns=['ik14', 'np_pathway', 'np_superclass'])
PATH = NP.dropna(subset=['np_pathway']).groupby('ik14').np_pathway.agg(lambda v: frozenset('|'.join(v).split('|')))
SUPER = NP.dropna(subset=['np_superclass']).groupby('ik14').np_superclass.agg(lambda v: '|'.join(sorted(set(v))))
GLYCO = Chem.MolFromSmarts('[OX2;R0,R]([#6;!$(C=O)])[C;R1]1[O;R1][C;R1][C;R1][C;R1][C;R1]1')  # O-glycoside, pyranose
GLYCO5 = Chem.MolFromSmarts('[OX2]([#6])[C;R1]1[O;R1][C;R1][C;R1][C;R1]1')
ARMS = {'FRNet solo': 'actual_frnet_rank', 'Exp64': 'actual_frnet_ice_tail_rank',
        'FRNet + cola (brazo 1)': 'actual_frnet_tail_rank', 'Exp19 solo cola': 'tail_only_rank'}
DONOR = {'FRNet solo': 'donor_frnet_rank', 'Exp64': 'donor_frnet_ice_tail_rank',
         'FRNet + cola (brazo 1)': 'donor_frnet_tail_rank'}


def chem(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return dict(heavy=np.nan, glyco=False)
    return dict(heavy=m.GetNumHeavyAtoms(), glyco=m.HasSubstructMatch(GLYCO) or m.HasSubstructMatch(GLYCO5))


def describe(spectra, key_of, smiles_of):
    out = []
    for mid, g in characterize(spectra).groupby('molecule_id'):
        g = g[g.adduct.isin(['[M+H]+', '[M-H]-'])]
        if g.empty:
            g = characterize(spectra[spectra.molecule_id == mid])
        fam = g.instrument_family.dropna()
        k = key_of(mid)
        c = chem(smiles_of(mid))
        out.append(dict(mid=mid, mass=float(g.mass.median()), peaks=float(max(g.peaks.median(), 1)),
                        modes=frozenset(g.adduct) & {'[M+H]+', '[M-H]-'},
                        instrument=fam.mode().iat[0] if len(fam) else None,
                        pathway=PATH.get(k, frozenset()), superclass=SUPER.get(k, ''), **c))
    return pd.DataFrame(out)


def kernel_weights(pub, ext, use_chem=True, use_inst=True):
    lm = np.log(pub.mass.to_numpy())[:, None] - np.log(ext.mass.to_numpy())[None]
    lp = np.log(pub.peaks.to_numpy())[:, None] - np.log(ext.peaks.to_numpy())[None]
    d2 = (lm / np.log(1.25)) ** 2 + (lp / np.log(2)) ** 2
    d2 += np.array([[a != b for b in ext.modes] for a in pub.modes], float)
    if use_inst:
        d2 += np.array([[a is not None and b is not None and a != b for b in ext.instrument] for a in pub.instrument], float)
    if use_chem:
        d2 += np.array([[bool(a) and bool(b) and not (a & b) for b in ext.pathway] for a in pub.pathway], float)
    k = np.exp(-d2 / 2)
    k = k / k.sum(1, keepdims=True)
    return pd.Series(k.sum(0), index=ext.mid)


def rr(x):
    x = np.asarray(x, float)
    return np.where((x >= 1) & (x <= 25), 1 / np.where(x > 0, x, 1), 0.0)


def summarize(df, w, col, ref='baseline_rank', seed=8501):
    d = pd.Series(rr(df[col]) - rr(df[ref]), index=df.index)
    w = w.reindex(df.index).fillna(0)
    if w.sum() <= 0:
        return None
    eff = d * w
    fam_w = w.groupby(df.family).sum()
    fam_e = eff.groupby(df.family).sum().reindex(fam_w.index)
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(fam_w), size=(10000, len(fam_w)))
    stats = fam_e.to_numpy()[draw].sum(1) / np.maximum(fam_w.to_numpy()[draw].sum(1), 1e-12)
    first_gain = int(((df[col] == 1) & (df[ref] != 1)).sum())
    first_loss = int(((df[col] != 1) & (df[ref] == 1)).sum())
    return dict(n=int(len(df)), delta=round(float(eff.sum() / w.sum()), 5),
                ci95=[round(float(q), 5) for q in np.quantile(stats, [.025, .975])],
                ess=round(float(w.sum() ** 2 / (w * w).sum()), 1), first_gain=first_gain, first_loss=first_loss,
                rescues=int(((df[col] > 0) & (df[ref] == 0)).sum()), losses=int(((df[col] == 0) & (df[ref] > 0)).sum()))


def build():
    pub_raw = pq.read_table(TRAIN, columns=['inchikey14', 'normalized_smiles'] + FIELDS,
                            filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas()
    pub_raw = pub_raw.rename(columns={'inchikey14': 'molecule_id'})
    smi = pub_raw.groupby('molecule_id').normalized_smiles.first()
    pub = describe(pub_raw, lambda m: m, smi.get)
    ext_parts, labels = [], {}
    for panel, folder in PANELS.items():
        lab = {r['molecule_id']: r for r in json.loads((folder / 'labels.json').read_bytes())}
        labels.update(lab)
        sp = pd.read_parquet(folder / 'blind/casmi_blind_panel.parquet', columns=['molecule_id'] + FIELDS)
        e = describe(sp, lambda m: lab[m]['truth_metric_key'], lambda m: lab[m]['smiles'])
        e['panel'] = panel
        ext_parts.append(e)
    ext = pd.concat(ext_parts, ignore_index=True)
    paired = pd.read_csv(ROOT / 'exp64/paired.csv').merge(pd.read_csv(HERE / 'tail_only_ranks.csv'),
                                                          on=['panel', 'mid'], validate='1:1')
    df = paired.merge(ext.drop(columns='panel'), on='mid', validate='1:1').set_index('mid')
    df['family'] = [family(labels[m]['smiles']) for m in df.index]
    assert len(df) == 294

    weights = {'uniforme': pd.Series(1.0, index=df.index),
               'Enveda completo (masa, picos, modos, instrumento, vía NP)': kernel_weights(pub, df.reset_index()),
               'Enveda sin química': kernel_weights(pub, df.reset_index(), use_chem=False),
               'Enveda sin instrumento': kernel_weights(pub, df.reset_index(), use_inst=False)}
    return pub, df, weights


def strata_of(df):
    return {'todas': df.index == df.index,
            'NP con modo negativo': df.modes.map(lambda s: '[M-H]-' in s),
            '>30 átomos pesados': df.heavy > 30,
            'glucósidos': df.glyco,
            'terpenoides': df.pathway.map(lambda s: any('Terpenoid' in x for x in s)),
            'alcaloides': df.pathway.map(lambda s: 'Alkaloids' in s),
            'timsTOF (instrumento de Enveda)': df.instrument.eq('timstof')}


def main():
    pub, df, weights = build()
    strata = {'todas': df.index == df.index,
              'NP con modo negativo': df.modes.map(lambda s: '[M-H]-' in s),
              'sin [M+H]+': df.modes.map(lambda s: '[M+H]+' not in s),
              '>30 átomos pesados': df.heavy > 30,
              'glucósidos': df.glyco,
              'terpenoides': df.pathway.map(lambda s: any('Terpenoid' in x for x in s)),
              'alcaloides': df.pathway.map(lambda s: 'Alkaloids' in s),
              'timsTOF (instrumento de Enveda)': df.instrument.eq('timstof')}
    res = {'public_examples': int(len(pub)), 'external': int(len(df)), 'weights': {}, 'strata': {}, 'donor': {}}
    for wn, w in weights.items():
        res['weights'][wn] = {a: summarize(df, w, c) for a, c in ARMS.items()}
        res['weights'][wn]['_source_share'] = (w.groupby(df.panel).sum() / w.sum()).round(3).to_dict()
    wmain = weights['Enveda completo (masa, picos, modos, instrumento, vía NP)']
    for sn, mask in strata.items():
        sub = df[np.asarray(mask, bool)]
        res['strata'][sn] = {'uniforme': {a: summarize(sub, weights['uniforme'], c) for a, c in ARMS.items()},
                             'Enveda': {a: summarize(sub, wmain, c) for a, c in ARMS.items()}}
    for a, c in DONOR.items():
        res['donor'][a] = {'uniforme': summarize(df, weights['uniforme'], ARMS[a], ref=c),
                           'Enveda': summarize(df, wmain, ARMS[a], ref=c)}

    def comp(frame, w=None):
        w = pd.Series(1.0, index=frame.index) if w is None else w.reindex(frame.index).fillna(0)
        tot = w.sum()
        pw = {}
        for s, x in zip(frame.pathway, w):
            for p in (s or {'sin anotación'}):
                pw[p] = pw.get(p, 0) + x / max(len(s), 1)
        return dict(mass_median=round(float(frame.mass.median()), 1), heavy_median=float(frame.heavy.median()),
                    neg_mode=round(float(w[frame.modes.map(lambda s: '[M-H]-' in s)].sum() / tot), 3),
                    no_protonated=round(float(w[frame.modes.map(lambda s: '[M+H]+' not in s)].sum() / tot), 3),
                    heavy_gt30=round(float(w[frame.heavy > 30].sum() / tot), 3),
                    glycosides=round(float(w[frame.glyco].sum() / tot), 3),
                    instrument=(w.groupby(frame.instrument.fillna('?')).sum() / tot).round(3).to_dict(),
                    pathway={k: round(v / tot, 3) for k, v in sorted(pw.items(), key=lambda kv: -kv[1])})
    res['composition'] = {'Enveda públicos (250)': comp(pub.set_index('mid')),
                          'paneles 294 sin ponderar': comp(df), 'paneles 294 ponderados Enveda': comp(df, wmain)}
    (HERE / 'transport_finales.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=list), encoding='utf-8')
    print(json.dumps(res, indent=1, ensure_ascii=False, default=list))


if __name__ == '__main__':
    main()
