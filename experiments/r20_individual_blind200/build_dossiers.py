"""Anonymous evidence/model dossiers only. Never reads labels, source, or group."""
from common import *
from ranking import load_arm,ordered,rank_scores
from rdkit import Chem,RDLogger
RDLogger.DisableLog('rdApp.*')
assert read(HERE/'frozen_run.json')['status']=='COMPLETE';assert not (HERE/'dossier_manifest.json').exists()
ret=read(HERE/'retrieval.json');ex=read(HERE/'exact_scores.json');cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');props={m['smiles']:m for m in cat}
arms={};audits={}
for arm in ('original','expanded'):arms[arm],audits[arm]=load_arm(arm,ret,ex)
save(HERE/'score_alignment_audit.json',audits)
folder=HERE/'expanded/r10_features';z=np.load(folder/'arrays.npz');panel=read(folder/'panel.json');qix={p['molecule_id']:i for i,p in enumerate(panel)}
one=np.load(folder/'one_hits.npy');two=np.load(folder/'two_hits.npy');phase=np.load(folder/'phase.npy',mmap_mode='r');raw=collections.defaultdict(list)
for r in pq.read_table(HERE/'inputs/queries.parquet',use_threads=False).to_pylist():raw[r['molecule_id']].append({k:v for k,v in r.items() if k not in ('molecule_id','spectrum_id')})
paths=[];automatic={}
patterns={k:Chem.MolFromSmarts(v) for k,v in {'acid':'[CX3](=O)[OX2H1]','ester':'[CX3](=O)[OX2H0][#6]','amide':'[CX3](=O)[NX3]','OH':'[OX2H1][#6]','methoxy':'[OX2][CH3]','nitrile':'[CX2]#[NX1]','sulfone':'[SX4](=O)(=O)','phosphate':'[PX4](=O)','amine':'[NX3;!$(NC=O);!$(NS=O);!$(N=O)]'}.items()}
for mid in read(HERE/'inputs/query_ids.json'):
    main=arms['expanded'][mid];ss=main['smiles'];idmap={s:f'C{i+1:03d}' for i,s in enumerate(ss)};auto={};rr_byarm={}
    for arm,aa in arms.items():
        r=aa[mid];sr=r['smiles'];ranks=[]
        for j,seed in enumerate((8601,8602,8603)):
            ix=ordered(sr,r['neural'][j],mid);auto[f'{arm}_R13_{seed}']=[idmap[sr[i]] for i in ix];ranks.append({sr[i]:rank+1 for rank,i in enumerate(ix)})
        rr_byarm[arm]=ranks
        consensus=np.mean([1/(3+rank_scores(v)) for v in r['neural']],axis=0)
        for name,values in [('consensus',consensus),('coverage',r['coverage']),('exact_blend',.9*r['coverage']+.1*r['exact'])]:auto[arm+'_'+name]=[idmap[sr[i]] for i in ordered(sr,values,mid)]
    automatic[mid]=auto;views=[];candidates=[]
    if ss:
        qi=qix[mid];lo,hi=z['offsets'][qi:qi+2];h1=np.unpackbits(one[lo:hi],axis=-1).astype(bool);h2=np.unpackbits(two[lo:hi],axis=-1).astype(bool);valid=z['view_valid'][qi]
        weights=z['spectra'][qi,:,:,2].astype(float)**2;weights/=np.maximum(1e-12,weights.sum(-1,keepdims=True))
        for vi in range(4):
            if not valid[vi]:continue
            spec=z['spectra'][qi,vi];meta=z['metadata'][qi,vi];ix=np.flatnonzero(spec[:,2]>0);ix=ix[np.argsort(-spec[ix,2],kind='stable')];prec=float(meta[0])*1000;peaks=[]
            for pk in ix:
                peaks.append(dict(mz=round(float(spec[pk,0])*1000,5),intensity=round(float(spec[pk,2])**2,5),loss=round(prec-float(spec[pk,0])*1000,5),one=[idmap[ss[j]] for j in np.flatnonzero(h1[:,vi,pk])],two=[idmap[ss[j]] for j in np.flatnonzero(h2[:,vi,pk])]))
            views.append(dict(view=f'V{vi+1}',adduct=list(AD)[int(meta[7:].argmax())],precursor_mz=prec,energy_ev=float(meta[2])*100 if meta[3] else None,peaks=peaks))
        records={c['smiles']:c for c in ret[mid]['policies']['R4']['candidates']}
        for j,smi in enumerate(ss):
            m=props[smi];rec=records[smi];mol=Chem.MolFromSmiles(smi);perview=[]
            for vi in range(4):
                if valid[vi]:perview.append(dict(view=f'V{vi+1}',one=float(weights[vi]@h1[j,vi]),two=float(weights[vi]@h2[j,vi]),discriminating=float(phase[lo+j,vi,8])))
            candidates.append(dict(candidate_id=idmap[smi],smiles=smi,formula=m['formula'],mass=m['mass'],origin=rec['origin'],direct_ppm=rec['direct_ppm'],water_ppm=rec['water_ppm'],coverage=float(main['coverage'][j]),exact=float(main['exact'][j]),
                original_ranks=[r.get(smi) for r in rr_byarm['original']],expanded_ranks=[r[smi] for r in rr_byarm['expanded']],evidence=perview,groups={k:len(mol.GetSubstructMatches(p)) for k,p in patterns.items() if mol.HasSubstructMatch(p)}))
    if not ss:
        for vi,row in enumerate(raw[mid]):
            x=np.asarray(row['ms2_mzs'],float);y=np.asarray(row['ms2_normalized_intensities'],float);pr=float(row['precursor_mz']);ok=np.isfinite(x)&np.isfinite(y)&(x>10)&(x<pr-1.5)&(y>0);x,y=x[ok],y[ok];ix=np.argsort(-y,kind='stable')[:128];y=y/y.max();energy=ce(row['collision_energy_ev'],row['collision_energy_orig_units'])
            views.append(dict(view=f'V{vi+1}',adduct=row['adduct'],precursor_mz=pr,energy_ev=energy[0] if energy[2] else None,peaks=[dict(mz=round(float(x[j]),5),intensity=round(float(y[j]),5),loss=round(pr-float(x[j]),5),one=[],two=[]) for j in ix]))
    case=dict(case_id=mid,candidate_count=len(ss),original_count=len(arms['original'][mid]['smiles']),views=views,raw_views=raw[mid],candidates=candidates,automatic=auto,
        warning='Candidate formulas, not true formula. Graph-cut coverage permissive; model ranks and formula compatibility do not prove a mechanism. True group/source/identity hidden.')
    p=HERE/'dossiers'/f'{mid}.json';save(p,case);paths.append(p)
save(HERE/'automatic_rankings.json',automatic)
save(HERE/'dossier_manifest.json',dict(status='PASS',queries=200,labels_read=False,answer_keys_never_accessed=True,hashes={str(p.relative_to(HERE)):sha(p) for p in paths+[HERE/'automatic_rankings.json']},source_code_sha256=sha(Path(__file__))))
print('200 anonymous dossiers built; original and expanded model assistance separate')
