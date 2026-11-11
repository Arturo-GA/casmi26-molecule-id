"""Selection and chemical dossiers; never reads labels. Scores stay in a separate file."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import collections,ctypes,hashlib,json,math
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors,rdMolDescriptors
HERE=Path(__file__).resolve().parent;WORK=HERE/'work';INPUT=WORK/'r10_features'
ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
pa.set_cpu_count(1)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def save(p,x):p.write_text(json.dumps(clean(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (HERE/'phase_A_cases.json').exists(),'Do not replace fixed cases'
z=np.load(WORK/'frozen_scores.npz');scores=z['scores'];base=z['base'];offsets=z['offsets'];cids=z['cids']
a=np.load(INPUT/'arrays.npz');panel=read(INPUT/'panel.json');mols=read(INPUT/'molecules.json');catalogue=read(HERE/'reservoir/catalogue.json')
raw=collections.defaultdict(list)
for r in pq.read_table(HERE/'reservoir/queries.parquet',use_threads=False).to_pylist():raw[r['molecule_id']].append(r)
h1=np.unpackbits(np.load(INPUT/'one_hits.npy'),axis=-1).astype(bool)
h2=np.unpackbits(np.load(INPUT/'two_hits.npy'),axis=-1).astype(bool)
strata=['multiple_adducts','multiple_known_energies','unknown_energy_or_sparse','other_close_candidates']
selection=[]
for qi,p in enumerate(panel):
    lo,hi=offsets[qi:qi+2];v=a['view_valid'][qi];meta=a['metadata'][qi,v]
    ads=set(np.argmax(meta[:,7:],axis=1).tolist());ce=set(np.round(meta[meta[:,3]>0,2]*100,2).tolist())
    sparse=bool(np.any(np.sum(a['spectra'][qi,v,:,2]>0,axis=1)<10))
    group=strata[0] if len(ads)>1 else strata[1] if len(ce)>1 else strata[2] if sparse or np.any(meta[:,3]==0) else strata[3]
    leaders=[int(np.argmax(s[lo:hi])) for s in scores];gaps=[]
    for b in base:
        s=np.sort(b[lo:hi]);gaps.append(float((s[-1]-s[-2])/max(np.std(s),1e-6)))
    selection.append(dict(qi=qi,qid=p['molecule_id'],stratum=group,disagreements=len(set(leaders)),normalized_gap=float(np.median(gaps))))
def ambiguity(r):return (-r['disagreements'],r['normalized_gap'],hashlib.sha256(r['qid'].encode()).hexdigest())
picked=[]
for group in strata:picked.extend(sorted([r for r in selection if r['stratum']==group],key=ambiguity)[:5])
used={r['qid'] for r in picked}
picked.extend(sorted([r for r in selection if r['qid'] not in used],key=ambiguity)[:20-len(picked)])
assert len(picked)==20
rng=np.random.default_rng(17101);picked=[picked[i] for i in rng.permutation(20)]
groups={'acid':'[CX3](=O)[OX2H1]','ester':'[CX3](=O)[OX2H0][#6]','amide':'[CX3](=O)[NX3]',
        'alcohol_phenol':'[OX2H1][#6]','methoxy':'[OX2][CH3]','nitrile':'[CX2]#[NX1]',
        'nitro':'[N+](=O)[O-]','sulfone':'[SX4](=O)(=O)','phosphate':'[PX4](=O)',
        'amine':'[NX3;!$(NC=O);!$(NS=O);!$(N=O)]'}
patterns={k:Chem.MolFromSmarts(v) for k,v in groups.items()}
cases=[];assist=[];mapping=[]
for i,pick in enumerate(picked,1):
    qi=pick['qi'];qid=pick['qid'];bid=f'B{i+20:02d}';lo,hi=map(int,offsets[qi:qi+2]);order=rng.permutation(hi-lo)
    shuffled={int(j):f'C{k+1:02d}' for k,j in enumerate(order)}
    candidates=[];views=[]
    for vi in range(4):
        if not a['view_valid'][qi,vi]:continue
        spec=a['spectra'][qi,vi];meta=a['metadata'][qi,vi];ix=np.flatnonzero(spec[:,2]>0)
        ix=ix[np.argsort(-spec[ix,2],kind='stable')];prec=float(meta[0]*1000)
        ads=['[M+H]+','[M-H]-','[M+Na]+','[M+NH4]+'];ad=ads[int(np.argmax(meta[7:]))]
        peaks=[]
        for pk in ix:
            one=[shuffled[j] for j in range(hi-lo) if h1[lo+j,vi,pk]]
            two=[shuffled[j] for j in range(hi-lo) if h2[lo+j,vi,pk]]
            peaks.append(dict(mz=round(float(spec[pk,0])*1000,5),intensity=round(float(spec[pk,2])**2,5),
                precursor_loss=round(prec-float(spec[pk,0])*1000,5),one_cut=sorted(one),two_cuts_only=sorted(two)))
        views.append(dict(view=f'V{vi+1}',precursor_mz=prec,adduct=ad,energy_ev=round(float(meta[2])*100,2) if meta[3]>0 else None,
            mixed_energy=bool(meta[4]),energy_range_ev=round(float(meta[5])*100,2),peak_count=len(ix),peaks=peaks))
    for j in order:
        m=mols[int(cids[lo+j])];smi=m['smiles'];cat=catalogue[smi];mol=Chem.MolFromSmiles(smi)
        ev=[]
        for vi in range(4):
            if not a['view_valid'][qi,vi]:continue
            it=a['spectra'][qi,vi,:,2].astype(float)**2;it/=it.sum();one=float(it@h1[lo+j,vi]);two=float(it@h2[lo+j,vi]);hits=h1[lo:hi,vi]|h2[lo:hi,vi];rare=np.log((hi-lo+1)/(hits.sum(0)+1))/np.log(hi-lo+1)
            ev.append(dict(view=f'V{vi+1}',one_cut_intensity=round(one,4),two_cut_extra=round(two,4),unexplained=round(1-one-two,4),
                rare_coverage=round(float(it@(hits[j]*rare)),4)))
        mass=float(cat['mass']);nm=np.median(a['metadata'][qi,a['view_valid'][qi],1].astype(float)*1000)
        candidates.append(dict(candidate_id=shuffled[int(j)],smiles=smi,formula=cat['formula'],exact_mass=mass,
            precursor_error_ppm=round(float((nm-mass)/mass*1e6),3),rings=rdMolDescriptors.CalcNumRings(mol),
            aromatic_rings=rdMolDescriptors.CalcNumAromaticRings(mol),groups={k:len(mol.GetSubstructMatches(pattern)) for k,pattern in patterns.items() if mol.HasSubstructMatch(pattern)},
            chemical_evidence=ev))
    cases.append(dict(case_id=bid,selection_stratum=pick['stratum'],views=views,candidates=candidates,
        raw_views=[{k:v for k,v in r.items() if k not in ('molecule_id','spectrum_id')} for r in raw[qid]],
        warning='Fragment coverage is untrained, permissive <=2 graph cuts with hydrogen shifts; not proof of a chemical mechanism or calibrated probability.'))
    ranks=[]
    for si,seed in enumerate((8601,8602,8603)):
        ranking=np.argsort(-scores[si,lo:hi],kind='stable')
        ranks.append(dict(seed=seed,ranking=[shuffled[int(j)] for j in ranking],
            candidates=[dict(candidate_id=shuffled[int(j)],r13_score=float(scores[si,lo+j]),r6_r8_score=float(base[si,lo+j]),family_score=float(z['families'][si,lo+j])) for j in order]))
    assist.append(dict(case_id=bid,models=ranks))
    mapping.append(dict(case_id=bid,query_id=qid,query_index=qi,candidates=[dict(candidate_id=shuffled[int(j)],pool_index=int(j),smiles=mols[int(cids[lo+j])]['smiles']) for j in order]))
save(HERE/'phase_A_cases.json',cases);save(WORK/'model_assistance.json',assist);save(WORK/'case_mapping.json',mapping)
save(WORK/'selection_details.json',picked)
audit=dict(status='PASS',selected=20,reservoir=len(panel),strata=dict(collections.Counter(r['stratum'] for r in picked)),
    candidate_count_distribution=[len(r['candidates']) for r in cases],labels_read=False,chosen_using_correctness=False,phase_A_model_scores_visible=False,
    selection_seed=17101,hashes={str(p.relative_to(HERE)):sha(p) for p in [HERE/'phase_A_cases.json',WORK/'model_assistance.json',WORK/'case_mapping.json',WORK/'frozen_scores.npz']})
save(HERE/'selection_audit.json',audit);print(json.dumps(audit))
