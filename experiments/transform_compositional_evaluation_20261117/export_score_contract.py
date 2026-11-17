"""Export source schema/hashes only. No score inspection or query truth."""
import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];MODEL=ROOT/'experiments/structural_transform_model_20261117'
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(65536),b''):h.update(b)
    return h.hexdigest()
def main():
    receipt=json.loads((MODEL/'attempt02/SCORES_FREEZE.json').read_text());training=json.loads((MODEL/'attempt02/TRAIN_SUMMARY.json').read_text())
    assert training['status']=='COMPLETE_ALL_ARMS_AND_SCORES' and training['heldout_labels_opened'] is False
    arms=('COSINE_1TO1','MASS_ACQUISITION','ASSOCIATION_CONTROL','FULL');files={}
    for arm in arms:
        name=arm+'_scores.npy';p=MODEL/'data'/name;assert sha(p)==receipt['files'][name]
        files[arm]={'path':str(p.relative_to(ROOT)),'sha256':receipt['files'][name],'dtype':'float32','shape':[160972],'direction':'higher_is_better','view_reduction':'mean_all_compatible_views'}
    for name in ('bank_q','bank_r'):
        p=MODEL/'data'/str(name+'.npy');assert sha(p)==receipt[name+'_sha256']
        files[name]={'path':str(p.relative_to(ROOT)),'sha256':receipt[name+'_sha256'],'dtype':'int32','shape':[160972]}
    value={'status':'SEALED_SCORE_BANK_CONTRACT','source_scores_freeze_sha256':sha(MODEL/'attempt02/SCORES_FREEZE.json'),'files':files,
           'evaluation_queries':186,'total_heldout_queries':5031,'total_anchor_identities':5304,'complete_compatible_bank':True,
           'query_truth_read':False,'scores_decoded':False,'primary_generation_arm':'COSINE_1TO1','FULL_diagnostic_only':True,
           'PRIOR_MASS':'Computed separately by generator from known precursor/adduct metadata; not a learned score array'}
    (HERE/'SCORE_BANK_CONTRACT.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');print(value['status'])
if __name__=='__main__':main()
