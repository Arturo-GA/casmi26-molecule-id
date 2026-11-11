"""Blinded pools adapted to the frozen packer; empty retrievals retained as failures."""
from common import *
import pandas as pd
import pack_inference
def main():
    arm=sys.argv[1];assert arm in ('original','expanded');chosen=read(HERE/'retrieval_choice.json')['chosen'];policy='R0' if arm=='original' else chosen
    ret=read(HERE/'retrieval.json');work=HERE/arm;work.mkdir(exist_ok=True)
    assert not (work/'r10_feature_preparation.json').exists(),'Do not overwrite packed arm'
    pools={mid:[c['smiles'] for c in r['policies'][policy]['candidates']] for mid,r in ret.items()}
    save(work/'empty_queries.json',[mid for mid,ss in pools.items() if not ss]);save(work/'all_candidate_pools.json',pools)
    pd.DataFrame([dict(molecule_id=mid,smiles=';'.join(ss)) for mid,ss in pools.items() if ss]).to_csv(work/'r10_baseline_0479.csv',index=False)
    save(work/'r10_candidate_context.json',{})
    sys.argv=['pack_inference',str(HERE/'inputs'),str(work)];pack_inference.main()
    actual=read(work/'r10_features/candidate_pools.json');assert actual=={mid:ss for mid,ss in pools.items() if ss}
    audit=read(work/'r10_feature_preparation.json');audit.update(arm=arm,policy=policy,empty_queries_retained_as_failures=sum(not ss for ss in pools.values()),labels_read=False)
    save(work/'packing_audit.json',audit)
if __name__=='__main__':main()
