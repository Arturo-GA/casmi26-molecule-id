"""EXP102 E-4: does the ExtLib overlay's NIST filter actually bite, and is the panel itself inside the library?

The sealed code (cell 18, _apex_extlib_overlay) filters Source A like this:

    if EXTLIB_NIST_CLEAN and 'source_library' in meta_df.columns:
        _nist = meta_df['source_library'].str.contains('NIST', case=False)
        meta_df = meta_df[~_nist]

Two ways that can be hollow, and both are checked here against the datasets on disk:
  1. the column is absent -> the guard short-circuits and EVERY row passes, NIST included;
  2. Source B (MassBank) and Source C get no such filter at all.
And one leakage question that decides whether a TAU sweep could ever be interpreted: are the panel's own
spectra/identities inside these libraries? If they are, a lower TAU would "rescue" truths by matching the
panel against itself, and the precision of the extra firings would be meaningless.
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

DATASETS = Path(r'C:\casmi_data\datasets')
SRC_A = DATASETS / 'taeyangg4/casmi26-extlib-gnps-full'
SRC_B = DATASETS / 'samartalwar/casmi-2026-spectral-library-massbankharmonized'


def survey(root, label):
    print(f'\n=== {label}: {root}')
    files = sorted(root.rglob('*.parquet'))
    for f in files:
        try:
            sch = pq.ParquetFile(f).schema_arrow
        except Exception as e:
            print(f'  {f.name}: unreadable ({type(e).__name__})')
            continue
        n = pq.ParquetFile(f).metadata.num_rows
        print(f'  {f.name}: {n} rows, {len(sch.names)} cols')
        print(f'     cols: {", ".join(sch.names[:18])}{" ..." if len(sch.names) > 18 else ""}')
    return files


def main():
    truths = {v[0] for v in p7.LAB.values()}
    print(f'panel truth metric keys: {len(truths)}')

    for root, label in ((SRC_A, 'Source A: GNPS rebuild'), (SRC_B, 'Source B: MassBank harmonized')):
        files = survey(root, label)
        for f in files:
            sch = pq.ParquetFile(f).schema_arrow.names
            # 1) the NIST filter's column
            if 'source_library' in sch:
                col = pd.read_parquet(f, columns=['source_library'])['source_library'].astype(str)
                nist = col.str.contains('NIST', case=False, na=False)
                print(f'  [{f.name}] source_library PRESENT | rows {len(col)} | NIST-marked {int(nist.sum())}')
                print('     top values: ' + ', '.join(f'{k}={v}' for k, v in col.value_counts().head(8).items()))
            else:
                print(f'  [{f.name}] source_library ABSENT -> the NIST guard short-circuits for this file')
            # 2) is the panel inside the library?
            keycols = [c for c in sch if c.lower() in ('inchikey14', 'inchikey_14', 'ik14', 'metric_key', 'key')]
            if keycols:
                c = keycols[0]
                k = pd.read_parquet(f, columns=[c])[c].astype(str).str[:14]
                hit = k.isin(truths)
                print(f'     via {c}: rows matching a PANEL TRUTH key = {int(hit.sum())} '
                      f'({k[hit].nunique()} distinct of {len(truths)} truths)')
            elif 'smiles' in [s.lower() for s in sch]:
                sc = [s for s in sch if s.lower() == 'smiles'][0]
                s = pd.read_parquet(f, columns=[sc])[sc].astype(str)
                uniq = s.drop_duplicates()
                sample = uniq.head(40000)
                keys = {p7.mk(x) for x in sample}
                inter = keys & truths
                print(f'     via {sc}: {len(uniq)} distinct SMILES; first {len(sample)} give '
                      f'{len(inter)} panel truths')


if __name__ == '__main__':
    main()
