"""Replace only object-typed scaffold labels with portable Unicode, without pickle."""
import sys,zipfile,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r49_common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'METRIC_SERIALIZATION_REPAIR.json').exists()
    source=HERE/'evaluation/metrics.npz';archive=HERE/'checks/metric_serialization_issue';archive.mkdir(exist_ok=False)
    for name in ('RUN_FREEZE.json','PREDICTION_FREEZE.json','RESULTS.json','state.json','phase_audit.log','evaluate.py','audit.py'):shutil.copyfile(HERE/name,archive/name)
    shutil.copyfile(source,archive/'metrics.npz')
    headers={}
    with zipfile.ZipFile(source) as z:
        for name in z.namelist():
            with z.open(name) as f:
                version=np.lib.format.read_magic(f)
                shape,fortran,dtype=(np.lib.format.read_array_header_1_0(f) if version==(1,0) else np.lib.format.read_array_header_2_0(f))
                headers[name]=dict(shape=list(shape),dtype=str(dtype),has_object=dtype.hasobject)
    assert {k for k,v in headers.items() if v['has_object']}=={'groups.npy'}
    roster=pd.read_parquet(HERE/'inputs/evaluation_roster.parquet',columns=['scaffold_group'])
    groups=roster.scaffold_group.to_numpy(dtype=str);assert list(groups.shape)==headers['groups.npy']['shape']
    with np.load(source,allow_pickle=False) as z:arrays={k:z[k] for k in z.files if k!='groups'}
    arrays['groups']=groups
    assert all(not v.dtype.hasobject for v in arrays.values())
    dest=HERE/'evaluation/metrics_portable.npz';np.savez_compressed(dest,**arrays)
    loaded=loadz(dest)
    for name,value in arrays.items():np.testing.assert_array_equal(loaded[name],value)
    before=sha(source);os.replace(dest,source)
    result=dict(utc=utc(),status='PORTABLE_TEXT_SERIALIZATION_REPAIRED',original_sha256=before,repaired_sha256=sha(source),headers_before=headers,reconstructed_text_field='groups',text_source_sha256=sha(HERE/'inputs/evaluation_roster.parquet'),numeric_arrays_unchanged=True,pickle_enabled=False,prediction_sha256=sha(HERE/'predictions/public_scores.npz'),results_sha256=sha(HERE/'RESULTS.json'),original_evaluate_source_preserved=True,scientific_predictions_repeated=False)
    assert result['results_sha256']==sha(archive/'RESULTS.json')
    assert result['prediction_sha256']==read(HERE/'PREDICTION_FREEZE.json')['files']['public_scores.npz']
    save(HERE/'METRIC_SERIALIZATION_REPAIR.json',result);log('METRIC_SERIALIZATION_REPAIRED',**result)

if __name__=='__main__':main()
