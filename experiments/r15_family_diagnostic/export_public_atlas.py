"""Export only public example records and frozen aggregate diagnostics; CPU only."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import ast,collections,ctypes,hashlib,json,math
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
DEST=ROOT/'sites/casmi-family-atlas/dist';DEST.mkdir(parents=True,exist_ok=True)
pa.set_cpu_count(1)
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
def clean(x):
    if isinstance(x,float) and not math.isfinite(x):return None
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    return x
def populated(x):
    if x is None:return False
    if isinstance(x,float):return math.isfinite(x)
    if isinstance(x,list):return bool(x) and any(populated(v) for v in x)
    return bool(str(x).strip())
def write(p,x):p.write_text(json.dumps(clean(x),ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8')
data=json.loads((HERE/'view_data.json').read_text(encoding='utf-8'))
panel=json.loads((ROOT/'experiments/r6_multiview_transfer_gpu/upload/panel.json').read_text())
lookup={p['key']:p for p in panel};keys={f['example']['key'] for f in data['families'] if f.get('example')}
target=sorted({v['row'] for k in keys for v in lookup[k]['views']});target_arr=np.array(target)
pf=pq.ParquetFile(ROOT/'data/train.parquet');offset=0;records={}
for batch in pf.iter_batches(batch_size=8192,use_threads=False):
    lo,hi=np.searchsorted(target_arr,[offset,offset+len(batch)])
    if hi>lo:
        for rid,row in zip(target_arr[lo:hi],batch.take(pa.array(target_arr[lo:hi]-offset)).to_pylist()):records[int(rid)]=row
    offset+=len(batch)
assert set(records)==set(target)
mk=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',use_threads=False).to_pydict()
keyof=dict(zip(mk['normalized_smiles'],mk['metric_key']))
examples={}
for key in sorted(keys):
    p=lookup[key];views=[]
    for j,v in enumerate(p['views']):
        r=records[v['row']];assert keyof[r['normalized_smiles']]==key
        assert 'NIST' not in str(r['ingest_lib']).upper()
        x=np.array(r['ms2_mzs']);y=np.array(r['ms2_normalized_intensities']);pr=r['precursor_mz']
        ok=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<pr-1.5)&(y>0)
        indices=np.flatnonzero(ok);take=indices[np.argsort(-y[indices],kind='stable')[:128]]
        take=take[np.argsort(x[take])]
        views.append(dict(index=j,public_row_zero_based=v['row'],valid_in_frozen_model=v['valid'],raw=clean(r),
            processed=dict(raw_peaks=len(x),eligible_peaks=int(ok.sum()),kept_peaks=len(take),
                kept_indices=take.tolist(),discarded_peaks=len(x)-len(take),
                retained_intensity_share=float(y[take].sum()/y[np.isfinite(y)&(y>0)].sum()),
                neutral_mass_used=v['neutral'],energy_mean_used=v['ce'][0] if v['ce'][2] else None,
                energy_range_used=v['ce'][1] if v['ce'][2] else None,energy_known=bool(v['ce'][2]),
                energy_mixed=bool(v['ce'][3]),instrument_as_learned_input=False)))
    examples[key]=dict(key=key,source=p['source'],views=views,n_views_used=p['n_views'],candidate_count=p['candidate_count'],
        formula=p['formula'],has_both_polarities=p['has_both_polarities'],has_multi_adduct=p['has_multi_adduct'])
te=pq.read_table(ROOT/'data/test.parquet',use_threads=False).to_pylist();traincols=pf.schema_arrow.names;testcols=list(te[0])
cols=list(dict.fromkeys(traincols+testcols));coverage={}
for c in cols:
    vals=[r[c] for r in records.values()] if c in traincols else []
    tv=[r[c] for r in te] if c in testcols else []
    coverage[c]=dict(in_train=c in traincols,in_test=c in testcols,examples_nonempty=sum(map(populated,vals)),examples_total=len(vals),
        visible_test_nonempty=sum(map(populated,tv)),visible_test_total=len(tv),type=str(pf.schema_arrow.field(c).type) if c in traincols else 'string')
test_summary=dict(spectra=len(te),molecules=len({r['molecule_id'] for r in te}),
    instruments=dict(collections.Counter(str(r['instrument_type']) for r in te)),adducts=dict(collections.Counter(r['adduct'] for r in te)),
    energy_units=dict(collections.Counter(str(r['collision_energy_orig_units']) for r in te)),
    base_peak_available=sum(populated(r['base_peak_intensity']) for r in te))
data.update(examples=examples,column_coverage=coverage,columns=cols,train_columns=traincols,test_columns=testcols,
    visible_test_summary=test_summary,export_date='2026-11-01',example_records=len(records),
    scope='Examples are held-out labelled public TRAIN records, not hidden-test answers. No R10 panel or predictions exported.')
write(DEST/'data.json',data)
audit=dict(status='PASS',families=len(data['families']),families_with_examples=sum(bool(f.get('example')) for f in data['families']),
    unique_example_molecules=len(examples),spectra=len(records),columns=len(cols),train_columns=len(traincols),test_columns=len(testcols),
    raw_all_train_columns_preserved=all(set(v['raw'])==set(traincols) for e in examples.values() for v in e['views']),
    metric_identity_checked=True,public_examples_only=True,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'view_data.json',DEST/'data.json']})
write(HERE/'public_atlas_export_audit.json',audit);print(json.dumps(audit));print(json.dumps(test_summary))
# Unpack literal embedded Python for static use audit. Never execute external code.
sources=HERE/'column_audit_sources';sources.mkdir(exist_ok=True)
for path in (ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache/frozen').glob('*.py'):
    text=path.read_text(encoding='utf-8')
    try:tree=ast.parse(text)
    except SyntaxError:continue
    (sources/path.name).write_text(text,encoding='utf-8')
    for j,node in enumerate(ast.walk(tree)):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and '\ndef ' in node.value:
            (sources/(path.stem+'_'+str(j)+'.py')).write_text(node.value,encoding='utf-8')
