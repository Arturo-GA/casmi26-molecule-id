"""Independent small CPU reference and graph invariants, before CUDA production."""
from common import *
import itertools, math, time
from graph_fragments import fragments
from rdkit import Chem
from prepare import clean_view

def graph_checks():
    counts=0
    for smiles in ('CCOC(=O)c1ccccc1','C1CCCCC1','CC(C)(O)C(=O)O','[13CH3]CO','O=P(O)(O)OCCN','Ic1ccc(O)cc1','OB(O)c1ccccc1','C[Si](C)(C)O'):
        f=fragments(smiles);assert f['supported']
        m=Chem.MolFromSmiles(f['canonical']);n=m.GetNumAtoms();edges=[(b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in m.GetBonds()]
        expected={(1<<n)-1:0}
        for cuts in (1,2):
            for removed in itertools.combinations(range(len(edges)),cuts):
                remaining=set(range(n));components=[]
                while remaining:
                    reached={min(remaining)};todo=list(reached)
                    while todo:
                        a=todo.pop()
                        for j,(s,t) in enumerate(edges):
                            if j in removed:continue
                            b=t if s==a else s if t==a else None
                            if b is not None and b not in reached:reached.add(b);todo.append(b)
                    remaining-=reached;components.append(sum(1<<a for a in reached))
                if len(components)>1:
                    for mask in components:expected[mask]=min(expected.get(mask,99),cuts)
        assert dict(zip(f['fragment_mask'].tolist(),f['fragment_cut'].tolist()))==expected
        perm=Chem.RenumberAtoms(m,list(reversed(range(n))));other=fragments(Chem.MolToSmiles(perm,canonical=False))
        for k in ('fragment_mass','fragment_mask','fragment_cut','control_mask'):np.testing.assert_array_equal(f[k],other[k])
        assert set(f['fragment_mask'])==set(f['control_mask'])
        counts+=len(expected)
    assert not fragments('C[N+](C)(C)C')['supported']
    assert not fragments('CCO.CCO')['supported']
    r=dict(adduct='[M+H]+',precursor_mz=200.,ms2_mzs=[50.,100.,150.,180.],ms2_normalized_intensities=[.1,1.,.2,.3],collision_energy_orig_units='eV',collision_energy_ev=[20.])
    clean=clean_view(r);reordered=dict(r,ms2_mzs=r['ms2_mzs'][::-1],ms2_normalized_intensities=r['ms2_normalized_intensities'][::-1]);assert clean==clean_view(reordered)
    dup=dict(r,ms2_mzs=r['ms2_mzs']+[100.],ms2_normalized_intensities=[.1,.4,.2,.3]+[.6]);assert clean==clean_view(dup)
    assert clean_view(dict(r,adduct='unknown')) is None
    assert clean_view(dict(r,ms2_mzs=[],ms2_normalized_intensities=[])) is None
    return counts

def assign_cpu(q,qi,f,ci):
    lo,hi=f['offsets'][ci:ci+2];fm=f['mass'][lo:hi];fk=f['cuts'][lo:hi]
    out=[];counts=np.zeros((V,P),int);window=np.zeros((V,P),bool)
    for vi in range(V):
        peaks=[];ad=int(q['adduct'][qi,vi]);carriers=([-AD['[M+H]+']] if ad==1 else [AD['[M+H]+']])
        if ad in (2,3):carriers.append(list(AD.values())[ad])
        for pi in range(P):
            chosen=[]
            if q['weights'][qi,vi,pi]>0:
                mz=q['mz'][qi,vi,pi];tol=max(.005,mz*5e-6)
                for carrier_id,c in enumerate(carriers):
                    for dh in range(-2,4):
                        target=mz-c-dh*H
                        # Scan all fragment masses; CUDA uses binary search instead.
                        matches=[i for i,v in enumerate(fm) if target-tol<=v<=target+tol]
                        counts[vi,pi]+=len(matches);window[vi,pi]|=len(matches)>WINDOW
                        for i in matches[:WINDOW]:
                            quality=math.exp(-.5*((fm[i]-target)/tol)**2)*(1. if fk[i]<=1 else .6)/(1+.25*abs(dh))
                            chosen.append(dict(quality=quality,index=i,dh=dh,carrier=carrier_id))
            chosen.sort(key=lambda a:-a['quality']);peaks.append(chosen[:K])
        out.append(peaks)
    return out,counts,window

def reference(q,qi,f,ci,m,assignment,control=False):
    if not m['supported']:return np.zeros(12)
    lo,hi=f['offsets'][ci:ci+2];masks=f['control_mask' if control else 'mask'][lo:hi];allmasks=set(f['mask'][lo:hi].tolist());whole=m['whole_mask'];aa,counts,window=assignment
    quality=np.zeros((V,P));coverage=(counts>0).astype(float);root=np.zeros_like(quality);nested=np.zeros_like(quality);cross=np.zeros_like(quality)
    for vi in range(V):
        for pi,possible in enumerate(aa[vi]):
            quality[vi,pi]=max((a['quality'] for a in possible),default=0)
            for a in possible:
                ma=int(masks[a['index']]);comp=whole^ma
                if ma and ma!=whole and comp in allmasks:root[vi,pi]=max(root[vi,pi],a['quality'])
                for pj,parents in enumerate(aa[vi]):
                    if q['mz'][qi,vi,pj]<=q['mz'][qi,vi,pi]+10:continue
                    for p in parents:
                        mp=int(masks[p['index']]);delta=abs(a['dh']-p['dh'])
                        if (mp&ma)==ma and mp!=ma and ma and mp^ma in allmasks and delta<=2 and a['carrier']==p['carrier']:
                            value=math.sqrt(a['quality']*p['quality']*q['amplitude'][qi,vi,pj])/(1+.25*delta)
                            nested[vi,pi]=max(nested[vi,pi],value)
                for vj in range(V):
                    if not q['comparable'][qi,vi,vj]:continue
                    for pj,others in enumerate(aa[vj]):
                        for p in others:
                            if ma and ma==int(masks[p['index']]) and a['dh']==p['dh']:
                                cross[vi,pi]=max(cross[vi,pi],math.sqrt(a['quality']*p['quality']*q['amplitude'][qi,vj,pj]))
    valid=q['valid'][qi];denom=max(1,valid.sum());weights=q['weights'][qi];comparable=q['comparable'][qi].any(1)
    def agg(x):return float(np.sum(x*weights*valid[:,None])/denom)
    neutral=q['precursor'][qi]-np.array(list(AD.values()))[np.maximum(0,q['adduct'][qi])]
    direct=np.abs(m['mass']-neutral)/np.maximum(1,neutral)*1e6<=10
    water=np.abs(m['mass']-neutral-H2O)/np.maximum(1,neutral+H2O)*1e6<=10
    return np.array([agg(coverage),agg(quality),agg(root),agg(nested),float(np.sum(cross*weights*comparable[:,None])/max(1,comparable.sum())),float((direct*valid).sum()/denom),float((water*valid).sum()/denom),agg(np.log1p(counts)),agg(counts>K),agg(window),weights.sum()/denom,float(comparable.sum())])

def main():
    start=time.monotonic();checks=graph_checks()
    with np.load(HERE/'inputs/queries.npz') as z:q={k:z[k] for k in z.files}
    with np.load(HERE/'inputs/fragments.npz') as z:f={k:z[k] for k in z.files}
    ms=read(HERE/'inputs/molecules.json');qs=read(HERE/'inputs/queries.json');rng=np.random.default_rng(21081)
    selected=set(rng.choice(len(q['pair_q']),16,replace=False).tolist())
    for mid in ('R20:X173','R20:X174'):
        qi=next(i for i,r in enumerate(qs) if r['id']==mid);lo,hi=q['offsets'][qi:qi+2];selected.update(range(int(lo),min(int(hi),int(lo)+3)))
    for ad in range(4):
        rows=[i for i,(qi,ci) in enumerate(zip(q['pair_q'],q['pair_c'])) if ad in q['adduct'][qi] and ms[ci]['supported']]
        if rows:selected.add(rows[0])
    unsupported=[i for i,c in enumerate(q['pair_c']) if not ms[c]['supported']];selected.update(unsupported[:2])
    selected=sorted(selected);values=[];control=[]
    for i,ix in enumerate(selected):
        qi=q['pair_q'][ix];ci=q['pair_c'][ix];assignment=assign_cpu(q,qi,f,ci)
        values.append(reference(q,qi,f,ci,ms[ci],assignment));control.append(reference(q,qi,f,ci,ms[ci],assignment,True))
        if (i+1)%5==0:print('CPU independent reference',i+1,'/',len(selected),flush=True)
    np.savez_compressed(HERE/'checks/cpu_reference.npz',indices=selected,features=values,control=control)
    save(HERE/'checks/cpu_contracts.json',dict(status='PASS',utc=utc(),graph_connected_sets_checked=checks,query_candidate_pairs=len(selected),features_compared_per_pair=24,atom_order_peak_order_duplicates_isotopes_unsupported_pass=True,includes=['X173','X174'],labels_read=False,seconds=time.monotonic()-start,reference_sha256=sha(HERE/'checks/cpu_reference.npz'),code_sha256=sha(Path(__file__))))
    print('CPU contracts PASS',len(selected),round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':
    (HERE/'checks').mkdir(exist_ok=True);main()
