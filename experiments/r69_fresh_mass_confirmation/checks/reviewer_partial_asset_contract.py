"""CPU-only fake asset bytes: test partial-vs-full historical provenance."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import hashlib
import json
import sys
import uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent));sys.dont_write_bytecode=True
from engine2_producer import bind_assets


def main():
    folder=HERE/('reviewer_assets_'+uuid.uuid4().hex[:10]);folder.mkdir()
    filenames=['competition/train.parquet','catalogue/coco_fp.npy','catalogue/coco_mass.npy',
        'catalogue/coco_meta.pkl','catalogue/fp_bits.npy',
        'casmi-chebi-lmsd-structures/bio_fp.npy','casmi-chebi-lmsd-structures/bio_mass.npy',
        'casmi-chebi-lmsd-structures/bio_meta.pkl',
        'casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_fp.npy',
        'casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_mass.npy',
        'casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_meta.pkl',
        'ranker/sim_rank_rows_nofp.npz','ranker/rank_train.npz',
        'casmi26-fp-models-v2/fp_single_0.pt','casmi26-fp-models-v2/fp_merged_0.pt']
    for name in filenames:
        path=folder/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(('SYNTHETIC NEVER DESERIALIZE '+name).encode())
    train=folder/'competition/train.parquet'
    observed=bind_assets(train,folder)
    full={k:v['sha256'] for k,v in observed['assets'].items()}
    selected=('train','ranker/sim_rank_rows_nofp.npz','ranker/rank_train.npz')
    partial={k:full[k] for k in selected}
    passed=bind_assets(train,folder,historical_partial=partial)
    assert passed['historical_partial_verified_keys']==sorted(selected)
    assert not passed['historical_full_roster_verified'] and not passed['historical_hashes_verified']
    assert passed['arrays_or_checkpoints_deserialized'] is False
    assert bind_assets(train,folder,expected=full)['historical_full_roster_verified']
    fail_closed=[]
    for name,bad in [('bad_digest',{**partial,'train':'0'*64}),
                     ('unknown_key',{**partial,'old_relative_name':'1'*64})]:
        try:bind_assets(train,folder,historical_partial=bad)
        except AssertionError:fail_closed.append(name)
        else:raise AssertionError('Invalid historical pin accepted: '+name)
    try:bind_assets(train,folder,expected=partial)
    except AssertionError:fail_closed.append('partial_cannot_claim_full_roster')
    else:raise AssertionError('Partial roster passed full comparison')
    result=dict(status='PASS_PARTIAL_ASSET_PROVENANCE',synthetic_files=len(filenames),
                partial_verified=sorted(selected),historical_full_roster_verified=False,
                fail_closed_cases=fail_closed,model_or_array_deserialization=False,
                real_input_assets_accessed=False,gpu_used=False,
                producer_sha256=hashlib.sha256((HERE.parent/'engine2_producer.py').read_bytes()).hexdigest())
    (HERE/'reviewer_partial_asset_contract.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
