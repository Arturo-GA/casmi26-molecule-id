"""Apply the preregistered full-MassSpecGym exclusion and separate blinded labels."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import collections,hashlib,json,shutil
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent;UP=HERE/'upload';CACHE=HERE/'cache';pa.set_cpu_count(1)
manifest=json.loads((UP/'panel_manifest.json').read_text(encoding='utf-8'))
assert not manifest.get('full_msg_exclusion_applied'),'Already finalized'
msg=json.loads((CACHE/'msg_excluded_keys.json').read_text(encoding='utf-8'));excluded=set(msg['keys'])
labels=json.loads((UP/'labels.json').read_text(encoding='utf-8'));selected=[r for r in labels if r['key'] not in excluded]
counts=dict(collections.Counter(r['split'] for r in selected));assert counts.get('calibration',0)>=64 and counts.get('confirmation',0)>=128,counts
for name in ('panel_manifest.json','queries.parquet','labels.json','sample.csv'):shutil.copyfile(UP/name,CACHE/('pre_full_msg_'+name))
ids={r['molecule_id'] for r in selected};frame=pq.read_table(UP/'queries.parquet',use_threads=False).to_pandas();frame=frame[frame.molecule_id.isin(ids)]
assert set(frame.columns)==set(pq.ParquetFile(HERE.parents[1]/'data/test.parquet').schema_arrow.names)
assert not {'smiles','key','formula','scaffold','normalized_smiles','NAME'}&set(frame.columns)
adducts={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
quality={}
for row in selected:
    g=frame[frame.molecule_id==row['molecule_id']]
    mass=float(np.median([float(r.precursor_mz)-adducts[r.adduct] for r in g.itertuples()]))
    row['precursor_error_ppm']=(mass-row['mass'])/row['mass']*1e6
    quality[row['molecule_id']]=dict(views=len(g),precursor_error_ppm=row['precursor_error_ppm'])
pq.write_table(pa.Table.from_pandas(frame,preserve_index=False),UP/'queries.parquet')
(UP/'labels.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
for split in ('calibration','confirmation'):
    (UP/(split+'_labels.json')).write_text(json.dumps([r for r in selected if r['split']==split],indent=2),encoding='utf-8')
(UP/'sample.csv').write_text('molecule_id,smiles\n'+''.join(r['molecule_id']+',C\n' for r in selected),encoding='utf-8')
manifest.update(full_msg_exclusion_applied=True,full_msg_source=msg['url'],full_msg_rows=msg['rows'],full_msg_identities=len(excluded),
    full_msg_keys_sha256=hashlib.sha256((CACHE/'msg_excluded_keys.json').read_bytes()).hexdigest(),removed_selected_due_to_full_msg=len(labels)-len(selected),selected=counts,spectra=len(frame),
    new_r8_scaffold=dict(collections.Counter(r['split'] for r in selected if r['new_r8_scaffold'])),new_r8_formula=dict(collections.Counter(r['split'] for r in selected if r['new_r8_formula'])),
    precursor_within10ppm=dict(collections.Counter(r['split'] for r in selected if abs(r['precursor_error_ppm'])<=10)),adduct_spectra=frame.adduct.value_counts().to_dict())
manifest['files']={name:hashlib.sha256((UP/name).read_bytes()).hexdigest() for name in ('queries.parquet','sample.csv','labels.json','calibration_labels.json','confirmation_labels.json')}
(UP/'panel_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
(CACHE/'panel_quality.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2))
