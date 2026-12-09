"""Score negative spectra in a fixed isomer panel before opening truth labels."""

from collections import Counter
import gzip
import json
import sys

import numpy as np
import pandas as pd

from molnet_run import HERE,ROOT,ORIGINAL,PACKAGE,ENERGIES,read,save,digest


sys.path[:0]=[str(ROOT/'exp15'),str(PACKAGE)]
from audit_lists import scorer
from negative import normalized,read_mgf,cosine,scans
from molnetpack.data_utils.encoding import mz_to_bin


METHODS=('molnet_negative','molnet_donor','molnet_positive','fiora_binned','fiora_donor','fiora_fine','fiora_fine_donor')


def binned(mz,intensity,precursor):
    signal=np.zeros(7500,dtype=float)
    for x,y in zip(mz,intensity,strict=True):
        if 0<x<precursor-.05 and y>0:
            idx=mz_to_bin(x,.2)
            if 0<=idx<len(signal):
                signal[idx]+=y
    signal=np.sqrt(signal)
    n=np.linalg.norm(signal)
    return signal/n if n else None


def average(left,right):
    if left is None or any(spec is None for spec in right):
        return None
    return float(np.mean([np.dot(left,profile) for profile in right]))


def order(native, scores):
    if any(x is None for x in scores):
        return native
    indices=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
    if len(indices)>1 and np.isclose(scores[indices[0]],scores[indices[1]],atol=1e-10,rtol=0):
        return native
    return [native[i] for i in indices]


def predict():
    source=HERE/'fixture_freeze.json'
    model_profiles=HERE/'profiles.json.gz'
    stamp=HERE/'profiles_freeze.json'
    verified=read(stamp)
    lock=read(source)
    assert all(digest(ROOT/path)==value for path,value in lock['deps'].items())
    assert verified['fixture']==digest(source) and verified['profiles']==digest(model_profiles)
    profile=json.loads(gzip.decompress(model_profiles.read_bytes()))
    fiora=read_mgf(ORIGINAL/'fiora.mgf')
    measured=scans(ROOT/'exp03/panel/blind/casmi_blind_panel.parquet')
    rows=[]
    for query in lock['queries']:
        mid=query['molecule_id']
        scan,control=measured.loc[mid],measured.loc[query['donor_id']]
        mz=float(scan.precursor_mz)
        shifted=np.asarray(control.ms2_mzs)+mz-control.precursor_mz
        real_binned=binned(scan.ms2_mzs,scan.ms2_normalized_intensities,mz)
        donor_binned=binned(shifted,control.ms2_normalized_intensities,mz)
        real_fine=normalized(scan.ms2_mzs,scan.ms2_normalized_intensities,mz)
        donor_fine=normalized(shifted,control.ms2_normalized_intensities,mz)
        rec=[]
        for c in query['candidates']:
            token=c['token']
            p3d={}
            for mode in ('negative','positive'):
                entries=[profile.get(f'{token}_{mode}_{e}') for e in ENERGIES]
                p3d[mode]=[binned(p['mz'],p['intensity'],mz) if p else None for p in entries]
            fiora_fine=[fiora.get(f'{token}_{e}') for e in ENERGIES]
            fiora_bins=[binned(p[0],np.square(p[1]),mz) if p and len(p[0]) else None for p in fiora_fine]
            fine_ok=all(p and len(p[0]) for p in fiora_fine)
            rec.append(dict(c, molnet_negative=average(real_binned,p3d['negative']),
                            molnet_donor=average(donor_binned,p3d['negative']),
                            molnet_positive=average(real_binned,p3d['positive']),
                            fiora_binned=average(real_binned,fiora_bins),fiora_donor=average(donor_binned,fiora_bins),
                            fiora_fine=float(np.mean([cosine(real_fine,p) for p in fiora_fine])) if fine_ok else None,
                            fiora_fine_donor=float(np.mean([cosine(donor_fine,p) for p in fiora_fine])) if fine_ok else None))
        orders={mode:order([r['token'] for r in rec],[r[mode] for r in rec]) for mode in METHODS}
        rows.append(dict(molecule_id=mid,donor_id=query['donor_id'],scores=rec,orders=orders))
    controls={}
    for sid in lock['fixtures']:
        controls[sid]=[]
        for energy in ENERGIES:
            a,b=(profile[f'{sid}_{mode}_{energy}'] for mode in ('negative','positive'))
            left=binned(a['mz'],a['intensity'],1500.)
            right=binned(b['mz'],b['intensity'],1500.)
            controls[sid].append(dict(energy=energy,negative_peaks=len(a['mz']),positive_peaks=len(b['mz']),
                                       cosine=float(np.dot(left,right)) if left is not None and right is not None else None))
    save(HERE/'blind_scores.json',dict(inputs={f.name:digest(f) for f in (source,model_profiles,stamp)},
                                     scoring_sha256=digest(HERE/'evaluate.py'),controls=controls,rows=rows))


def official_rank(score,mid,label,smiles):
    ans=pd.DataFrame({'molecule_id':[mid],'smiles':[label]})
    contribution=score(ans,pd.DataFrame({'molecule_id':[mid],'smiles':[';'.join(smiles)]}),'molecule_id')
    return round(1/contribution) if contribution else 0


def summary(rows):
    totals={}
    for arm in ('native',*METHODS):
        ranks=[r['ranks'][arm] for r in rows]
        values=np.array([1/r if r else 0. for r in ranks])
        totals[arm]=dict(top1=int(sum(x==1 for x in ranks)),mrr=float(values.mean()),
                         mrr_covered=float(values.sum()/np.count_nonzero(values)) if np.count_nonzero(values) else None)
    return totals


def evaluate():
    path=HERE/'blind_scores.json'
    sealed=read(path)
    assert all(digest(HERE/p)==sha for p,sha in sealed['inputs'].items())
    assert digest(HERE/'evaluate.py')==sealed['scoring_sha256']
    labels={r['molecule_id']:r for r in read(ROOT/'exp03/panel/labels.json')}
    qc=read(ROOT/'exp03/panel/label_qc.json')
    omit={r['molecule_id'] for r in qc['exclude_from_sensitivity']}
    metric=scorer()['score']
    rows=[]
    for row in sealed['rows']:
        mid=row['molecule_id']
        label=labels[mid]
        candidates={r['token']:r for r in row['scores']}
        orders=dict(native=list(candidates),**row['orders'])
        ranking={arm:official_rank(metric,mid,label['smiles'],[candidates[k]['smiles'] for k in keys])
                 for arm,keys in orders.items()}
        truth=next((r for r in row['scores'] if r['metric_key']==label['truth_metric_key']),None)
        rows.append(dict(molecule_id=mid,name=label['name'],source_qc=mid not in omit,ranks=ranking,
                         truth_cosine={arm:truth[arm] if truth else None for arm in METHODS},
                         fully_scored={arm:all(c[arm] is not None for c in row['scores']) for arm in METHODS},
                         distinct_top={arm:keys[0]!=orders['native'][0] for arm,keys in orders.items()}))
    out=dict(scoring=digest(path),total=len(rows),truth_covered=sum(r['ranks']['native']>0 for r in rows),
             complete={arm:sum(r['fully_scored'][arm] for r in rows) for arm in METHODS},
             changed={arm:sum(r['distinct_top'][arm] for r in rows) for arm in METHODS},
             all=summary(rows),verified_labels=summary([r for r in rows if r['source_qc']]),
             controls=sealed['controls'],rows=rows)
    save(HERE/'results.json',out)
    print({k:v for k,v in out.items() if k!='rows'},flush=True)


if __name__=='__main__':
    {'freeze':predict,'evaluate':evaluate}[sys.argv[1]]()
