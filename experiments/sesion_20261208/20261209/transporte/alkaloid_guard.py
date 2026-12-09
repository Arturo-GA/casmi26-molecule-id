"""Exp64 variant: skip the ICEBERG+ISDB fallback head when the proposed head is nitrogen-basic.

Decision uses only the proposed candidate (no labels): the ICE head key from exp64/blind.json,
its SMILES recovered from the .531 base list / Exp19 parity list, and either
  (a) NPClassifier pathway 'Alkaloids' in the LOTUS table, or
  (b) a basic nitrogen (sp3 amine not amide/sulfonamide/aniline/N-heteroatom) by SMARTS.
Where the guard fires the query takes the arm-1 (FRNet + tail) rank; otherwise the Exp64 rank.
"""
import json, sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
sys.path.insert(0, str(HERE))
import transport_finales as T  # noqa: E402

canonical = lru_cache(maxsize=None)(metric_key)
BASES = {'rypar': ROOT / 'exp03/base531/results', 'ciead': ROOT / 'exp03/base531/ciead/results',
         'myco': ROOT / 'exp07/base531/results'}
PAR = ROOT / 'exp19/competition_candidate/parity'
BASIC_N = Chem.MolFromSmarts('[NX3;!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-a);!$(N-[N,O])]')
NP = pd.read_parquet(ROOT / 'research_wide/catalogue_inputs/natural_products.parquet', columns=['ik14', 'np_pathway'])
ALK = set(NP.loc[NP.np_pathway.fillna('').str.contains('Alkaloids'), 'ik14'])


def main():
    blind = json.loads((ROOT / 'exp64/blind.json').read_bytes())
    smiles = {}
    for panel in BASES:
        for f in (BASES[panel] / 'replay_ranked.csv', PAR / f'{panel}_head_tail.csv'):
            for s in pd.read_csv(f, dtype=str, keep_default_na=False).smiles:
                for x in s.split(';'):
                    smiles.setdefault(canonical(x), x)
    rows = []
    for panel, d in blind.items():
        for mid, v in d.items():
            ice = v.get('ice')
            s = smiles.get(ice) if ice else None
            m = Chem.MolFromSmiles(s) if s else None
            rows.append(dict(mid=mid, ice=ice, ice_smiles=s, guard_np=bool(ice) and ice in ALK,
                             guard_basic=bool(m is not None and m.HasSubstructMatch(BASIC_N))))
    g = pd.DataFrame(rows).set_index('mid')
    out = {'ice_heads': int(g.ice.notna().sum()), 'ice_missing_smiles': int((g.ice.notna() & g.ice_smiles.isna()).sum()),
           'guard_np': int(g.guard_np.sum()), 'guard_basic': int(g.guard_basic.sum())}
    pub, df, weights = T.build()
    df = df.join(g, how='left')
    diff = df.actual_frnet_ice_tail_rank != df.actual_frnet_tail_rank
    out['exp64_vs_arm1_diff'] = int(diff.sum())
    out['diff_with_ice'] = int((diff & df.ice.notna()).sum())
    arms = {'Exp64': ('actual_frnet_ice_tail_rank', 'donor_frnet_ice_tail_rank'),
            'Brazo 1': ('actual_frnet_tail_rank', 'donor_frnet_tail_rank')}
    for name, gcol in [('guarda vía NP', df.guard_np), ('guarda N básico', df.guard_basic),
                       ('guarda NP o N básico', df.guard_np | df.guard_basic)]:
        gcol = gcol.fillna(False).astype(bool)
        col = 'v_' + str(len(arms))
        df[col] = np.where(gcol, df.actual_frnet_tail_rank, df.actual_frnet_ice_tail_rank)
        df[col + 'd'] = np.where(gcol, df.donor_frnet_tail_rank, df.donor_frnet_ice_tail_rank)
        arms[name] = (col, col + 'd')
        out.setdefault('fired', {})[name] = int((gcol & df.ice.notna()).sum())
    wu, we = weights['uniforme'], weights['Enveda completo (masa, picos, modos, instrumento, vía NP)']
    out['arms'] = {}
    for a, (c, cd) in arms.items():
        out['arms'][a] = {'uniforme': T.summarize(df, wu, c), 'Enveda': T.summarize(df, we, c),
                          'vs Exp64 Enveda': T.summarize(df, we, c, ref='actual_frnet_ice_tail_rank'),
                          'real - donante Enveda': T.summarize(df, we, c, ref=cd),
                          'strata_Enveda': {s: T.summarize(df[np.asarray(m, bool)], we, c)
                                            for s, m in T.strata_of(df).items()}}
    out['changed_queries'] = df.loc[df.ice.notna() & diff, ['panel', 'ice', 'ice_smiles', 'guard_np', 'guard_basic',
                                     'baseline_rank', 'actual_frnet_tail_rank', 'actual_frnet_ice_tail_rank']].reset_index().to_dict('records')
    (HERE / 'alkaloid_guard.json').write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding='utf-8')
    return out


if __name__ == '__main__':
    o = main()
    print({k: v for k, v in o.items() if k not in ('arms', 'changed_queries')})
    for a, v in o['arms'].items():
        e = v['Enveda']; x = v['vs Exp64 Enveda']
        print(f"{a:24s} Enveda {e['delta']:+.5f} {e['ci95']} 1st +{e['first_gain']}/-{e['first_loss']} | vs Exp64 {x['delta']:+.5f} {x['ci95']} | alc {v['strata_Enveda']['alcaloides']['delta']:+.4f} | uni {v['uniforme']['delta']:+.5f}")
    for r in o['changed_queries']:
        print(r)
