import numpy as np
from pack_helpers import ce,choose_views
ADDUCTS={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
def pack_views(frame,ids):
    spectra=np.zeros((len(ids),4,128,6),np.float32);metadata=np.zeros((len(ids),4,11),np.float32);valid=np.zeros((len(ids),4),bool)
    grouped={str(mid):g for mid,g in frame.groupby('molecule_id',sort=False)};audit=[]
    for i,mid in enumerate(ids):
        records={}
        for j,row in enumerate(grouped[mid].to_dict('records')):
            ad=row['adduct'];pr=float(row['precursor_mz'])
            if ad not in ADDUCTS:continue
            x=np.asarray(row['ms2_mzs'],float);y=np.asarray(row['ms2_normalized_intensities'],float)
            if len(x)!=len(y):continue
            keep=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<pr-1.5)&(y>0);x,y=x[keep],y[keep]
            if len(x)<5:continue
            bpi=row.get('base_peak_intensity');bpi=float(bpi) if bpi is not None and np.isfinite(bpi) else 0.
            records[j]=dict(row=j,quality=(len(x),bpi),adduct=ad,prec=pr,neutral=pr-ADDUCTS[ad],ce=ce(row['collision_energy_ev'],row['collision_energy_orig_units']),x=x,y=y)
        selected=choose_views(records) if records else []
        for j,v in enumerate(selected):
            x,y=v['x'],v['y'];pr=v['prec'];nm=v['neutral']
            ix=np.argsort(-y,kind='stable')[:128];ix=ix[np.argsort(x[ix])];x,y=x[ix],y[ix];y=y/y.max();n=len(x)
            spectra[i,j,:n]=np.stack([x/1000,x/pr,np.sqrt(y),np.log1p(100*y)/np.log(101),(pr-x)/1000,x/nm],axis=1)
            mean,spread,known,mixed=v['ce'];metadata[i,j,:7]=[pr/1000,nm/1000,mean/100,known,mixed,spread/100,np.log1p(n)/5]
            metadata[i,j,7+list(ADDUCTS).index(v['adduct'])]=1;valid[i,j]=True
        audit.append(dict(molecule_id=mid,available=len(records),selected=len(selected),known_ce=int(metadata[i,:,3].sum())))
    return spectra,metadata,valid,audit
