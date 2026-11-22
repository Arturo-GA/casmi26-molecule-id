"""P18 (exploratory): is the molecule that somebody measured the best documented among its pool isomers?

For every training structure outside enveda-180 that is a natural product in the public pool table (np_coconut or
np_lotus), rank its documentation (pop = log1p substances + log1p PubMed) among the pool structures of the same
formula. Large-n complement of P16 (250 panel molecules). These molecules HAVE public spectra, so they are better
documented than a class-2 answer is expected to be: strata by the number of libraries and spectra show the trend
towards less studied molecules.

    .cache/casmi-gpu/Scripts/python.exe -I -X utf8 -B experiments/exactmass_prod_20261121/p18_pop_rank_measured.py
Output: results/p18_pop_rank_measured.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
SRC = HERE.parent / 'col_signals_20261120' / 'results'
EXT = HERE.parents[1] / 'research' / 'external' / 'pubchem_popularity_prior'


def main():
    pool = pd.read_csv(EXT / 'pool_popularity.csv', usecols=['inchikey14', 'formula', 'pop', 'np_coconut', 'np_lotus', 'src_spectral_library'])
    pool = pool.groupby('inchikey14', as_index=False).agg(formula=('formula', 'first'), pop=('pop', 'max'), np_coconut=('np_coconut', 'max'),
                                                         np_lotus=('np_lotus', 'max'), spec=('src_spectral_library', 'max'))
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'in_enveda180', 'in_np_examples'])
    pk = pd.read_parquet(SRC / 'packall_meta.parquet', columns=['inchikey14', 'ingest_lib'])
    per = pk.groupby('inchikey14').agg(n_spec=('ingest_lib', 'size'), n_lib=('ingest_lib', 'nunique'))
    libs = pk.drop_duplicates(['inchikey14', 'ingest_lib']).groupby('inchikey14').ingest_lib.agg(lambda x: ';'.join(sorted(x)))
    pool['is_np'] = (pool.np_coconut > 0) | (pool.np_lotus > 0)
    pool['rank_desc'] = pool.groupby('formula')['pop'].rank(ascending=False, method='average')
    pool['n_iso'] = pool.groupby('formula')['pop'].transform('size')
    # rank among NATURAL-PRODUCT isomers only (the pool windows of a natural-product query are mostly these)
    npp = pool[pool.is_np].copy()
    npp['rank_np'] = npp.groupby('formula')['pop'].rank(ascending=False, method='average')
    npp['n_iso_np'] = npp.groupby('formula')['pop'].transform('size')
    pool = pool.merge(npp[['inchikey14', 'rank_np', 'n_iso_np']], on='inchikey14', how='left')
    tr = sm[~sm.in_enveda180].merge(pool, on='inchikey14', how='inner')
    tr = tr[tr.is_np & (tr.n_iso_np >= 2)].copy()
    tr = tr.join(per, on='inchikey14').join(libs.rename('libs'), on='inchikey14')
    print(f"pool structures {len(pool)} | natural products {int(pool.is_np.sum())} | median pop of all pool natural products {pool[pool.is_np]['pop'].median():.2f}")
    print(f"measured natural products (train outside enveda-180, >= 2 natural-product isomers in the pool): {len(tr)} | median pop {tr['pop'].median():.2f} "
          f"| median natural-product isomers {tr.n_iso_np.median():.0f}")

    def stats(d):
        rr = 1.0 / d.rank_np
        return dict(n=int(len(d)), median_pop=float(d['pop'].median()), median_isomers=float(d.n_iso_np.median()),
                    top1=float((d.rank_np < 1.5).mean()), top3=float((d.rank_np <= 3).mean()), mrr=float(np.where(d.rank_np <= 25, rr, 0).mean()),
                    chance_top1=float((1.0 / d.n_iso_np).mean()))

    res = {}
    strata = {'all measured natural products': tr.index == tr.index,
              'enveda-np-examples (the panel)': tr.in_np_examples.values,
              'one library only': (tr.n_lib == 1).values, 'one library, one or two spectra': ((tr.n_lib == 1) & (tr.n_spec <= 2)).values,
              'three or more libraries': (tr.n_lib >= 3).values,
              'pop < 8': (tr['pop'] < 8).values, 'pop < 5': (tr['pop'] < 5).values,
              '>= 10 natural-product isomers': (tr.n_iso_np >= 10).values, '>= 50 natural-product isomers': (tr.n_iso_np >= 50).values}
    for lib in ('riken', 'gnps', 'pluskal_ms2', 'massbank', 'mona'):
        strata[f'only in {lib}'] = (tr.libs == lib).values
    print('documentation rank of the measured molecule among natural-product pool isomers of its formula')
    for name, m in strata.items():
        d = tr[m]
        if len(d) < 30:
            continue
        s = stats(d)
        res[name] = s
        print(f"  {name:40s} n={s['n']:6d} | median pop {s['median_pop']:5.2f} | isomers {s['median_isomers']:4.0f} | most documented {100 * s['top1']:5.1f} % "
              f"(chance {100 * s['chance_top1']:4.1f} %) | within 3 {100 * s['top3']:5.1f} % | MRR {s['mrr']:.3f}")
    (OUT / 'p18_pop_rank_measured.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
