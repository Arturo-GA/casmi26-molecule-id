import numpy as np
V=4
def ce(v,unit):
    if unit!='eV' or v is None:return 0.,0.,0.,0.
    arr=np.asarray(v,dtype=float).reshape(-1);arr=arr[np.isfinite(arr)&(arr>=0)&(arr<=200)]
    if not len(arr):return 0.,0.,0.,0.
    return float(arr.mean()),float(np.ptp(arr)),1.,float(len(arr)>1)

def choose_views(records):
    values=sorted(records.values(),key=lambda r:(-r['quality'][0],-r['quality'][1],r['row']))
    first=values[0];chosen=[first];remaining=values[1:]
    while remaining and len(chosen)<V:
        def diversity(r):
            adduct_new=int(all(r['adduct']!=x['adduct'] for x in chosen))
            gap=min(abs(r['ce'][0]-x['ce'][0]) for x in chosen)
            return adduct_new,gap,r['quality'][0],r['quality'][1],-r['row']
        selected=max(remaining,key=diversity);chosen.append(selected);remaining.remove(selected)
    return chosen
