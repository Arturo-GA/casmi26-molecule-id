import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from family_rank import fuse, WEIGHT, LIBRARY_GATE

def main():
    p=argparse.ArgumentParser();p.add_argument('--work',required=True);p.add_argument('--baseline',required=True);p.add_argument('--library',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();work=Path(args.work)
    frame=pd.read_csv(args.baseline,dtype=str,keep_default_na=False)
    rows=json.loads((work/'inference_rows.json').read_text())
    assert frame.molecule_id.tolist()==rows['ids']
    assert frame.smiles.tolist()==[';'.join(c) for c in rows['candidates']]
    nf=pd.read_parquet(args.library,columns=['molecule_id','library_max'])
    nf['molecule_id']=nf.molecule_id.astype(str)
    nf=nf[nf.molecule_id.isin(rows['ids'])]
    assert np.isfinite(nf.library_max).all()
    library=nf.groupby('molecule_id').library_max.max().to_dict()
    assert set(rows['ids'])<=set(library),'Missing library protection diagnostics'
    with np.load(work/'family_scores.npz') as z:a={k:z[k] for k in z.files}
    assert len(a['offsets'])==len(frame)+1
    diagnostics=[];answers=[];scores=a['scores'].mean(0)
    for i,(mid,candidates) in enumerate(zip(rows['ids'],rows['candidates'])):
        lo,hi=a['offsets'][i:i+2];support=a['supported'][lo:hi]
        reason='reference_match' if library[mid]>=LIBRARY_GATE else 'unsupported_query' if not a['query_supported'][i] else ''
        result=fuse(candidates,scores[lo:hi],support,WEIGHT,bool(reason));answers.append(';'.join(result))
        diagnostics.append(dict(molecule_id=mid,protected=reason,library_max=float(library[mid]),
                                candidates=len(candidates),supported=int(support.sum()),changed=result!=candidates,
                                top1_changed=result[0]!=candidates[0],positions_changed=sum(x!=y for x,y in zip(result,candidates))))
    out=frame.copy();out['smiles']=answers
    assert out.molecule_id.tolist()==frame.molecule_id.tolist() and out.molecule_id.is_unique
    out.to_csv(args.output,index=False)
    verify=pd.read_csv(args.output,dtype=str,keep_default_na=False)
    assert verify.equals(out)
    report=dict(status='PASS',weight=WEIGHT,library_gate=LIBRARY_GATE,queries=len(out),
                changed_rows=sum(r['changed'] for r in diagnostics),top1_changed=sum(r['top1_changed'] for r in diagnostics),
                candidate_membership_unchanged=True,public_gain_validated=False,
                baseline_sha256=hashlib.sha256(Path(args.baseline).read_bytes()).hexdigest(),
                output_sha256=hashlib.sha256(Path(args.output).read_bytes()).hexdigest(),rows=diagnostics)
    (work/'integration_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('R14 FUSION',json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)

if __name__=='__main__':main()
