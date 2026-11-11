"""Development-only calibration; never opens confirmation answers."""
from common import *
from datetime import datetime,timezone
assert not (HERE/'retrieval_choice.json').exists()
prep=read(HERE/'preparation_audit.json')
for rel,digest in prep['hashes'].items():assert sha(HERE/rel)==digest
ret=read(HERE/'retrieval.json');cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json')
dev=read(HERE/'sealed/development_answers.json');assert len(dev)==100 and set(dev)==set(read(HERE/'development_ids.json'))
summaries={}
for n in ('R0','R1','R2','R3','R4','R5'):
    rr=[ret[mid]['policies'][n] for mid in dev]
    summaries[n]=dict(retrieved=sum(any(cat[c['index']]['key']==dev[mid]['key'] for c in ret[mid]['policies'][n]['candidates']) for mid in dev),mean_pool=float(np.mean([len(r['candidates']) for r in rr])),truncated=sum(r['truncated']>0 for r in rr))
limit=max(80,4*summaries['R0']['mean_pool']);eligible=[n for n,r in summaries.items() if r['mean_pool']<=limit]
chosen=min(eligible,key=lambda n:(-summaries[n]['retrieved'],summaries[n]['mean_pool'],n))
out=dict(utc=datetime.now(timezone.utc).isoformat(),chosen=chosen,development_n=100,confirmation_labels_read=False,policies=summaries,cost_limit_mean_candidates=limit,
    pins={p:sha(HERE/p) for p in ('technical_config.json','PROTOCOL.txt','retrieval.json','select_retrieval.py','retrieve.py')})
save(HERE/'retrieval_choice.json',out);print(json.dumps(out,indent=2))
