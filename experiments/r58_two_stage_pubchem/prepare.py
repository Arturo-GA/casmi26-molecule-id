import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import sys,json,shutil,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,loadz,disk
import numpy as np

def main():
    assert not (HERE/'PREPARED.json').exists(),'Reconcile prepared payload before any rerun'
    assert read(ROOT/'experiments/r57_stored_fingerprint_contract/RESULTS.json')['coarse_stage_contract_passed'] is True
    spec=importlib.util.spec_from_file_location('r58_query_only_functions',HERE/'kernel_template.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=np.arange(6000,dtype=np.int64);primary=np.arange(6000,dtype=float);prior=-primary;ppm=abs(primary-3000)
    valid=np.ones(6000,dtype=bool);valid[-1]=False
    selected,flags=module.choose_beam(rows,primary,prior,ppm,valid)
    assert len(selected)<=2304 and 5999 not in selected and np.all(np.isin(np.arange(3951,5999),selected))
    assert set(flags)<=set(range(1,8))
    q=[dict(molecule_id='x',neutral=[100.,100.001],precursor=[101.,101.001])]
    test=module.observed_windows(np.array([99.99,100.,100.001,200.]),q)
    assert test[0].tolist()==[1,2]
    r37=ROOT/'experiments/r37_strong_base_transfer';r57=ROOT/'experiments/r57_stored_fingerprint_contract'
    queries=read(ROOT/'experiments/r54_pubchem_open_windows/queries.json');pools=read(r37/'inputs/candidate_pools.json')
    assert [q['molecule_id'] for q in queries]==[p['molecule_id'] for p in pools]
    manifest=read(r37/'prediction_freeze.json');obs=loadz(r37/'inputs/spectra.npz');query_logits={};replay={}
    for arm in ('pretrained','scratch','acquisition'):
        path=r37/f'predictions/{arm}_query_logits.npy';assert sha(path)==manifest['files'][path.name]
        values=np.load(path,allow_pickle=False);assert values.shape==(512,4096) and np.isfinite(values).all()
        spectral_path=r37/f'predictions/{arm}_spectral_logits.npy';assert sha(spectral_path)==manifest['files'][spectral_path.name]
        spectral=np.load(spectral_path,allow_pickle=False)
        reconstructed=np.stack([spectral[obs['query']==i].mean(axis=0) for i in range(512)])
        error=float(np.max(abs(values-reconstructed)));assert error<=1e-5,(arm,error)
        query_logits[arm]=values;replay[arm]=error
    stats_path=ROOT/'experiments/r34_structural_finetuning/inputs/target_statistics.json'
    freq=np.clip(np.asarray(read(stats_path)['fp_frequency'],dtype=np.float64),1e-6,1-1e-6)
    median=np.array([np.median(q['neutral']) for q in queries]);ordered=np.argsort(median,kind='stable')
    permutation=np.arange(512,dtype=np.int64);rng=np.random.default_rng(58058)
    for group in np.array_split(ordered,10):
        scrambled=rng.permutation(group);permutation[scrambled]=np.roll(scrambled,1)
    assert np.all(permutation!=np.arange(512)) and np.array_equal(np.sort(permutation),np.arange(512))
    upload=HERE/'upload';upload.mkdir(exist_ok=True)
    save(upload/'queries.json',queries)
    np.savez_compressed(upload/'query_logits.npz',**query_logits,prior=np.log(freq/(1-freq)),permutation=permutation,
        query_ids=np.asarray([q['molecule_id'] for q in queries],dtype=str))
    shutil.copy2(r57/'output/fingerprint_fixture.npz',upload/'r57_fixture.npz')
    shutil.copy2(r57/'output/SOURCE_VERIFY_COMPLETE.json',upload/'r57_source_receipt.json')
    shutil.copy2(r57/'EXPECTED.json',upload/'EXPECTED_SOURCE.json')
    save(upload/'PROVENANCE.json',dict(utc=utc(),experiment='R58',query_only=True,labels_read=False,
        query_model_freeze=manifest,source_queries_sha256=sha(ROOT/'experiments/r54_pubchem_open_windows/queries.json'),
        fit_statistics_sha256=sha(stats_path),spectral_mean_replay_max_error=replay,permutation_seed=58058,permutation_mass_bins=10,
        public_source_contract_sha256=sha(r57/'RESULTS.json'),oracle_inputs_used=False))
    names=['queries.json','query_logits.npz','r57_fixture.npz','r57_source_receipt.json','EXPECTED_SOURCE.json','PROVENANCE.json']
    save(upload/'R58_INPUT_MANIFEST.json',dict(experiment='R58',utc=utc(),files={name:sha(upload/name) for name in names},query_only=True))
    save(upload/'dataset-metadata.json',dict(id='jarturo/casmi26-r58-query-only-inputs',title='CASMI26 R58 Query Only Inputs',licenses=[{'name':'other'}]))
    expected=dict(manifest_sha256=sha(upload/'R58_INPUT_MANIFEST.json'))
    source=(HERE/'kernel_template.py').read_text(encoding='utf8');assert source.count("'__EXPECTED_INPUT_JSON_PLACEHOLDER__'")==1
    source=source.replace("'__EXPECTED_INPUT_JSON_PLACEHOLDER__'",repr(json.dumps(expected,separators=(',',':'))));compile(source,'kernel.py','exec')
    launch=HERE/'launch';launch.mkdir(exist_ok=True);(launch/'kernel.py').write_text(source,encoding='utf8')
    save(launch/'kernel-metadata.json',dict(id='jarturo/casmi26-r58-two-stage-pubchem-gpu',title='CASMI26 R58 Two Stage PubChem GPU',code_file='kernel.py',language='python',kernel_type='script',
        is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,dataset_sources=['dmitriigluzdov/casmi26-pubchem-popularity-prior','jarturo/casmi26-r58-query-only-inputs'],
        kernel_sources=[],competition_sources=[],model_sources=[]))
    files=[HERE/'PROTOCOL.txt',HERE/'prepare.py',HERE/'kernel_template.py',HERE/'gpu_preflight.py',launch/'kernel.py',launch/'kernel-metadata.json',stats_path,r37/'prediction_freeze.json']
    files+=list(upload.iterdir())
    save(HERE/'PREPARED.json',dict(status='PREPARED_PENDING_NUMERICAL_PREFLIGHT',utc=utc(),cpu_tests_passed=True,mean_replay=replay,
        files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files},upload_bytes=sum(p.stat().st_size for p in upload.iterdir()),free_disk_gib=disk()))
    save(HERE/'state.json',dict(experiment='R58',stage='PREPARED_PENDING_GPU_PREFLIGHT',active_process=False,updated_utc=utc()))
    print('R58 prepared:512query-only rows, no new labels, mean replay',replay,'upload MB',round(sum(p.stat().st_size for p in upload.iterdir())/1e6,2),flush=True)

if __name__=='__main__':main()
