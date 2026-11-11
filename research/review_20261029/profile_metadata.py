"""Read-only metadata audit. No training, inference, or submissions."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
pa.set_cpu_count(1)
ROOT = Path(__file__).resolve().parents[2]
report = {}
for name in ('train', 'test'):
    file = pq.ParquetFile(ROOT/'data'/f'{name}.parquet')
    cols = [c for c in ('ingest_lib','adduct','ionization_mode','instrument_type',
            'base_peak_intensity','collision_energy_ev','collision_energy_orig',
            'collision_energy_orig_units','precursor_mz','precursor_error_ppm')
            if c in file.schema_arrow.names]
    counts = {c: Counter() for c in ('adduct','ionization_mode','instrument_type','collision_energy_orig_units')}
    nulls = Counter(); energy = Counter(); by_source = defaultdict(Counter)
    samples = []
    for batch in file.iter_batches(batch_size=65536,columns=cols,use_threads=False):
        for c in cols:
            nulls[c] += batch.column(c).null_count
        for c in counts:
            for v in pc.value_counts(batch.column(c)).to_pylist():
                counts[c][str(v['values'])] += v['counts']
        for row in batch.select([c for c in ('ingest_lib','collision_energy_ev','base_peak_intensity','collision_energy_orig','collision_energy_orig_units') if c in cols]).to_pylist():
            e = row['collision_energy_ev']; source = row.get('ingest_lib','visible_test')
            kind = 'null' if e is None else ('empty' if len(e)==0 else 'single' if len(e)==1 else 'multiple')
            energy[kind] += 1; by_source[source]['rows'] += 1; by_source[source]['energy_'+kind] += 1
            b = row['base_peak_intensity']
            by_source[source]['base_peak_missing_or_nonpositive'] += int(b is None or not np.isfinite(b) or b<=0)
            if name=='test' and len(samples)<8:
                samples.append(row)
    report[name] = dict(rows=file.metadata.num_rows,columns=file.schema_arrow.names,nulls=dict(nulls),
                        categories={c:dict(v) for c,v in counts.items()},energy_list_lengths=dict(energy),
                        by_source={c:dict(v) for c,v in by_source.items()},examples=samples)
test = pq.read_table(ROOT/'data'/'test.parquet',use_threads=False).to_pandas()
groups = test.groupby('molecule_id')
report['visible_test_molecules'] = dict(count=len(groups),multiple_spectra=int((groups.size()>1).sum()),
    multiple_adducts=int((groups.adduct.nunique()>1).sum()),both_polarities=int((groups.ionization_mode.nunique()>1).sum()))
out=Path(__file__).with_name('metadata_profile.json')
out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(report,indent=2,ensure_ascii=False))
