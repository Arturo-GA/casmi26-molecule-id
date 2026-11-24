"""Read-only. Emulates the FPNet per-polarity merged item of molecule_logits (vt_core.py / pubchem/CORE.py, 'exactly like
Engine.model_logits'): prec = median precursor of the polarity group, adduct = most frequent (first occurrence wins ties),
peaks kept if mz <= prec + 1.5. Counts molecules whose merged item carries a precursor that is not the precursor of the adduct
label it is given (|median - median prec of the label's spectra| > 0.5 Da), by dataset."""
import sys, json
import numpy as np, pandas as pd, pyarrow.parquet as pq
ROOT, OUT = sys.argv[1], sys.argv[2]
def audit(df, key):
    rows = []
    for mid, g in df.groupby(key, sort=False):
        for pol, gg in g.groupby('ionization_mode', sort=False):
            ads = list(gg.adduct); precs = gg.precursor_mz.values
            lab = max(ads, key=ads.count)
            med = float(np.median(precs))
            lab_prec = float(np.median(precs[np.array(ads) == lab]))
            bad = abs(med - lab_prec) > 0.5
            # does the +1.5 Da filter drop the label adduct's own precursor region?
            drop_own = med + 1.5 < lab_prec - 0.01
            rows.append(dict(mid=mid, pol=pol, n=len(ads), n_types=len(set(ads)), bad=bad, drop_own=drop_own,
                             shift=med - lab_prec, combo='+'.join(sorted(set(ads)))))
    R = pd.DataFrame(rows)
    mol_bad = R.groupby('mid').bad.any()
    out = dict(molecules=int(R.mid.nunique()), polarity_groups=len(R), groups_multi_adduct=int((R.n_types > 1).sum()),
               groups_bad=int(R.bad.sum()), molecules_with_bad_merged_item=int(mol_bad.sum()),
               share_molecules_bad=round(float(mol_bad.mean()), 3), groups_dropping_label_precursor=int(R.drop_own.sum()),
               median_abs_shift_Da_bad=round(float(R.loc[R.bad, 'shift'].abs().median()), 2) if R.bad.any() else None,
               top_bad_combos=R.loc[R.bad, 'combo'].value_counts().head(8).to_dict())
    allpos = R[R.pol == 'positive'].groupby('mid').size().index
    return out
res = {}
cols = ['ingest_lib', 'inchikey14', 'adduct', 'ionization_mode', 'precursor_mz']
tr = pq.read_table(f'{ROOT}/data/train.parquet', columns=cols).to_pandas()
res['np_examples'] = audit(tr[tr.ingest_lib == 'enveda-np-examples'], 'inchikey14')
te = pd.read_parquet(f'{ROOT}/data/test.parquet', columns=['molecule_id', 'adduct', 'ionization_mode', 'precursor_mz'])
res['test_visible'] = audit(te, 'molecule_id')
ten = ['[M+H]+', '[M-H]-', '[M+CH2O2-H]-', '[M+NH4]+', '[M+Na]+', '[M-H2O+H]+', '[M+K]+', '[M-2H2O+H]+', '[M+Cl]-', '[M-H2O-H]-']
e = tr[(tr.ingest_lib == 'enveda-180') & tr.adduct.isin(ten)]
res['enveda180_ten_adducts'] = audit(e, 'inchikey14')
for lib in ['riken', 'gnps', 'mona', 'msdial', 'pluskal_ms2', 'massbank']:
    g = tr[(tr.ingest_lib == lib) & tr.adduct.isin(ten)]
    keys = g.inchikey14.drop_duplicates()
    if len(keys) > 20000:
        keys = keys.sample(20000, random_state=0)
    res[f'train_{lib}'] = audit(g[g.inchikey14.isin(set(keys))], 'inchikey14')
json.dump(res, open(OUT, 'w'), indent=1, default=str)
print(json.dumps({k: (v['share_molecules_bad'], v['molecules_with_bad_merged_item'], v['molecules']) for k, v in res.items()}))
