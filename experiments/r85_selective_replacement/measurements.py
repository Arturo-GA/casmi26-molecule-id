"""Convert the available acquisitions and the competing structures into candidate-level evidence."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import CACHE,HERE,OLD_CACHE,PREV,R80_CACHE,read,save,sha
from compare import ADDUCT_MASS
from conditions import energy_values,setting
from features import ADDUCTS,adduct_profile,fingerprint,forward,log_probabilities,spectrum_vector
from protected import exact_mass
from shortlists import queries

ANCHORS=["score40","score60","mean40_60","agreement40_60"]
SIMPLE=ANCHORS+[n+s for n in ("score40","score60","mean40_60") for s in ("_margin","_percentile")]
CHANNELS=("conditional_all","conditional_anchor","conditional_extra","conditional_stepped","conditional_low",
          "conditional_negative","conditional_alt","conditional_min","conditional_spread")


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-8)


def contrasts(values):
    values=np.asarray(values,float)
    if len(values)<2 or not np.isfinite(values).all():
        return np.full(len(values),np.nan),np.full(len(values),np.nan)
    sort=np.sort(values)
    competitors=np.full(len(values),sort[-1])
    best=np.argmax(values)
    competitors[best]=sort[-2]
    pct=(sort.searchsorted(values,side="left")+sort.searchsorted(values,side="right")-1)/(2*max(1,len(values)-1))
    return values-competitors,pct


def describe(scans):
    masses=[];peaks=[];bp=[];entropy=[];energy=[];max_ratio=[];views=[]
    for r in scans:
        if r["instrument_type"]!="timsTOF" or r["adduct"] not in ADDUCTS: continue
        if r["ionization_mode"]!=("positive" if r["adduct"].endswith("+") else "negative"): continue
        ev=energy_values(r["collision_energy_ev"],r["collision_energy_orig"],r["collision_energy_orig_units"])
        masses.append(r["precursor_mz"]-ADDUCT_MASS[r["adduct"]])
        if ev: energy.extend(ev)
        mz=np.asarray(r["ms2_mzs"],float);inten=np.asarray(r["ms2_normalized_intensities"],float)
        mask=(mz>0)&(mz<r["precursor_mz"]-.5)&(inten>=.01)&np.isfinite(inten)
        useful=inten[mask]
        peaks.append(np.log1p(len(useful)))
        if len(useful):
            proportion=useful/useful.sum();entropy.append(float(-(proportion*np.log(proportion)).sum()))
            max_ratio.append(float(proportion.max()))
        base=r.get("base_peak_intensity")
        if base is not None and np.isfinite(base) and base>0: bp.append(np.log1p(base))
        v=spectrum_vector(r["precursor_mz"],mz,inten)
        if ev and v is not None:
            views.append((setting(r["adduct"],ev),r["adduct"],ev,v))
    if not masses: return None
    med=float(np.median(masses))
    pos40=[v for _,a,e,v in views if a=="[M+H]+" and e==(40.,)]
    pos60=[v for _,a,e,v in views if a=="[M+H]+" and e==(60.,)]
    meta=dict(scans=np.log1p(len(scans)),unique_adducts=len({r["adduct"] for r in scans}),
              has_negative=any(r["ionization_mode"]=="negative" for r in scans),mass=med,
              spread_ppm=(max(masses)-min(masses))*1.e6/max(med,.1),peak_support=np.mean(peaks),min_peak_support=np.min(peaks),
              spectral_entropy=np.mean(entropy) if entropy else np.nan,dominant_fraction=np.mean(max_ratio) if max_ratio else np.nan,
              log_base_peak=np.median(bp) if bp else np.nan,base_peak_range=np.ptp(bp) if bp else np.nan,
              max_ev=max(energy) if energy else np.nan,energy_span=np.ptp(energy) if energy else np.nan,
              paired_shape=float(pos40[0]@pos60[0]) if pos40 and pos60 else np.nan)
    return meta,views,np.asarray(masses)


class MeasurementModel:
    def __init__(self,structures):
        receipt=read(HERE/"net_receipt.json")
        assert sha(CACHE/"r85_model.npz")==receipt["model_sha"]
        with np.load(CACHE/"r85_model.npz",allow_pickle=False) as w:self.w=dict(w)
        self.cond={str(c):i for i,c in enumerate(self.w["names"])}
        context=self.w["context"]@self.w["ctx_w"].T+self.w["ctx_b"]
        scale,self.shift=np.split(context,2,axis=1)
        self.scale=1.+np.tanh(scale)
        r81=OLD_CACHE/"r81_v1/r81_model.npz"
        assert sha(r81)==read(PREV/"r81_receipt.json")["model_sha"]
        self.lookup={s:i for i,s in enumerate(structures)}
        self.hidden=np.zeros((len(structures),256),np.float32)
        self.adduct=np.zeros((len(structures),len(ADDUCTS)),np.float32)
        self.mass=np.array([exact_mass(s) for s in structures])
        self.valid=np.array([np.isfinite(m) for m in self.mass])
        with np.load(r81,allow_pickle=False) as old:
            self.support=old["supported"]
            for a in range(0,len(structures),256):
                batch=structures[a:a+256]
                arr=np.zeros((len(batch),2048),np.float32)
                for j,s in enumerate(batch):
                    bits=fingerprint(s)
                    if bits is None:self.valid[a+j]=False
                    else:arr[j]=bits
                self.hidden[a:a+len(batch)]=np.maximum(0.,arr@self.w["chem_w"].T+self.w["chem_b"])
                self.adduct[a:a+len(batch)]=log_probabilities(forward(old,arr),self.support)

    def assess(self,scans,items,anchor):
        described=describe(scans)
        if described is None:return None
        meta,views,masses=described
        ids=[self.lookup[s] for s in items]
        valid=self.valid[ids]
        chem=self.hidden[ids]
        channels={name:[] for name in CHANNELS[:7]}
        # Average repeats within the same acquisition condition before combining conditions.
        groups={}
        for name,adduct,ev,spec in views:
            if name in self.cond:groups.setdefault((name,adduct,ev),[]).append(spec)
        for (name,adduct,ev),spectra in groups.items():
            c=self.cond[name]
            h=np.maximum(0.,chem*self.scale[c]+self.shift[c])
            prediction=normalize(h@self.w["out_w"].T+self.w["out_b"])
            target=normalize((np.mean(spectra,axis=0)-self.w["means"][c])@self.w["basis"])
            score=prediction@target
            anchor_cond=adduct=="[M+H]+" and ev in ((40.,),(60.,))
            channels["conditional_all"].append(score)
            channels["conditional_anchor" if anchor_cond else "conditional_extra"].append(score)
            if len(ev)>1:channels["conditional_stepped"].append(score)
            if len(ev)==1 and ev[0]<=25:channels["conditional_low"].append(score)
            if adduct.endswith("-"):channels["conditional_negative"].append(score)
            if adduct not in ("[M+H]+","[M-H]-"):channels["conditional_alt"].append(score)
        nan=np.full(len(items),np.nan)
        result={n:(np.mean(z,axis=0) if z else nan) for n,z in channels.items()}
        all_scores=channels["conditional_all"]
        result["conditional_min"]=np.min(all_scores,axis=0) if all_scores else nan
        result["conditional_spread"]=np.std(all_scores,axis=0) if all_scores else nan
        result["score40"],result["score60"]=anchor.T
        result["mean40_60"]=anchor.mean(axis=1)
        result["agreement40_60"]=-np.abs(anchor[:,0]-anchor[:,1])
        profile=adduct_profile(scans,self.support)
        result["adduct_logp"]=self.adduct[ids][:,list(profile)].mean(1) if profile else nan
        mass=self.mass[ids]
        errors=(masses[None,:]-mass[:,None])*1e6/np.maximum(.1,mass[:,None])
        result["mass_error_ppm"]=np.abs(np.median(errors,axis=1))
        result["max_mass_error_ppm"]=np.abs(errors).max(1)
        for name in ["score40","score60","mean40_60","conditional_all","conditional_extra","conditional_stepped",
                     "conditional_negative","adduct_logp"]:
            result[name+"_margin"],result[name+"_percentile"]=contrasts(result[name])
        meta.update(supported_conditions=len(groups),extra_conditions=len(channels["conditional_extra"]))
        for name,value in meta.items():result[name]=np.full(len(items),value)
        result["valid"]=valid
        return pd.DataFrame(result)


def features_for(lists,scans):
    eligible={q:r for q,r in lists.items() if len(r.get("score40_60",[])) and r["smiles"]}
    structures=sorted({s for r in eligible.values() for s in r["smiles"]})
    model=MeasurementModel(structures)
    frames=[]
    for q,r in eligible.items():
        f=model.assess(scans[q],r["smiles"],np.asarray(r["score40_60"],dtype=np.float32))
        if f is None:continue
        f.insert(0,"slot",np.arange(len(f)))
        f.insert(0,"query",q)
        frames.append(f)
    if not frames:return pd.DataFrame()
    return pd.concat(frames,ignore_index=True)


def build():
    pins=read(HERE/"list_lock.json")
    result={}
    for name,spectra in [("reference",CACHE/"reference_queries.parquet"),("panel",R80_CACHE/"queries.parquet")]:
        path=CACHE/(name+"_lists.json")
        assert sha(path)==pins[name]
        frame=features_for(read(path),queries(spectra))
        out=CACHE/(name+"_features.parquet")
        frame.to_parquet(out,index=False,compression="zstd")
        result[name]=sha(out)
        print(name,frame["query"].nunique(),len(frame),flush=True)
    save(HERE/"feature_lock.json",dict(files=result,net=read(HERE/"net_receipt.json")["model_sha"],code=sha(HERE/"measurements.py")))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        build()
