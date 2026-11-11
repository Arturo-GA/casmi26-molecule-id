"""Independent CPU1 synthetic40 test of the unchanged Engine2 coverage guard."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
module_path=HERE.parent/'engine2_mask.py'
spec=importlib.util.spec_from_file_location('reviewed_engine2_mask',module_path)
mask=importlib.util.module_from_spec(spec);spec.loader.exec_module(mask)


def main():
    directory=HERE/'reviewer_empty40_fixture'
    directory.mkdir(exist_ok=True)
    target=directory/'mask.json'
    ids=[f'SYNTHETIC_REVIEW_{i:02d}' for i in range(40)]
    empty={ids[0],ids[17],ids[39]}
    frame=pd.DataFrame({'molecule_id':ids+ids[::2]})
    report={'status':'PASS_ENGINE2_RETRIEVAL_MASK','record_checks':[
        {'query_id':q,'candidates':0 if q in empty else 5,'remaining_forbidden':0,
         'neutral_mass_valid':True,'target_mass':100.+i} for i,q in enumerate(ids)]}
    lists={q:{'smiles':['CCO'],'keys':['synthetic']} for q in ids if q not in empty}
    def check(value,eng=lists):
        target.write_text(json.dumps(value),encoding='utf-8')
        return mask.audit_engine2_coverage({'te':frame,'ENG':eng},target)
    result=check(report)
    assert result['queries']==40 and result['queries_with_candidates']==37
    assert result['audited_empty_queries']==sorted(empty)
    failures=[]
    def rejected(name,r,eng=lists):
        try:check(r,eng)
        except AssertionError:failures.append(name)
        else:raise AssertionError('Accepted invalid synthetic contract: '+name)
    bad=copy.deepcopy(report);bad['record_checks'].pop();rejected('missing_query',bad)
    bad=copy.deepcopy(report);bad['record_checks'][-1]=bad['record_checks'][0];rejected('duplicate_query',bad)
    bad=copy.deepcopy(report);bad['record_checks'][0]['target_mass']=0.;rejected('invalid_mass_on_empty',bad)
    bad=copy.deepcopy(report);bad['record_checks'][4]['remaining_forbidden']=1;rejected('forbidden_candidate',bad)
    rejected('invented_empty_list',report,{**lists,ids[0]:{'smiles':['CCO'],'keys':['synthetic']}})
    rejected('missing_nonempty_list',report,{q:v for q,v in lists.items() if q!=ids[1]})
    check(report)
    result={'status':'PASS_SYNTHETIC40_EMPTY_WINDOW_CONTRACT','queries':40,
            'spectrum_rows':len(frame),'exported_nonempty_lists':37,'audited_empties':3,
            'fail_closed_cases':failures,
            'module_sha256':hashlib.sha256(module_path.read_bytes()).hexdigest(),
            'synthetic_data_only':True,'model_execution':False,'gpu_used':False}
    out=HERE/'reviewer_empty_window_contract.json'
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
