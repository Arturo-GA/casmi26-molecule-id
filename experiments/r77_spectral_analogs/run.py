"""R77 spectral analog generation and R77b held-out NP pilot. Run from the CASMI workspace root."""
PROTOCOL="R77 predeclarado. Cat\u00e1logo de COCONUT R35 congelado el 4 de noviembre, 460120 claves. Dos paneles. Hist\u00f3rico R74 con la m\u00e1scara real de las 24 retiradas tambi\u00e9n en el cat\u00e1logo y bibliotecas. Generaci\u00f3n leg\u00edtima a partir de an\u00e1logos ajenos, sin restaurar respuestas. Nuevo: 80 identidades de Enveda-180 con H+ y H-, por hash R77, un grupo de esqueleto cada una, sin NP-examples ni identidades R20/R71/R72/R73, sin seleccionar por cobertura de cat\u00e1logo, facilidad o resultado. Usar ventanas observadas de masa de 10 ppm. Donantes de siete bibliotecas ajenas a Enveda y separados globalmente por clave, grupo y masa. Misma polaridad/aducto y familias de diferencias de masa +/-2.01565, 14.01565, 15.99491, 28.03130, 42.01056, 146.05791, 162.05282 Da. Hasta tres espectros por polaridad en las nuevas, comparar productos y p\u00e9rdidas por coseno modificado, m\u00ednimo tres coincidencias distintas, conservar hasta cinco donantes con similitud >=0.45 por modo. Ordenar candidatos por similitud Morgan R35 a los donantes ponderada por coseno al cuadrado y promediar modos; empate por masa y hash. Comparar masa sola, positivo solo y ambos. Control de 99 permutaciones que sustituye los donantes por otras identidades elegibles de la misma diferencia de masa y polaridad usando los pesos observados. Reportar todos los casos incluidos tambi\u00e9n cuando no existen referencias o no est\u00e1 la estructura. M\u00e9trica primaria fresca top3 en 80 con ganancia sobre masa y distribuci\u00f3n de controles; reportar top25, MRR y p\u00e9rdidas. En hist\u00f3rico, mantener el top3, insertar hasta tres nuevas en puestos 4-6 con 2 o m\u00e1s donantes y similitud estructural ponderada >=0.40, preservando la lista si library_max>=0.90. A\u00f1adir variantes generadas por edici\u00f3n local desde los top donantes cercanos (N/O-metilaci\u00f3n/desmetilaci\u00f3n, oxidaci\u00f3n N/C, reducci\u00f3n N-\u00f3xido y C-OH, acetilaci\u00f3n/desacetilaci\u00f3n, alcohol/carbonilo). Congelar rankings antes de unir respuestas. La utilidad sobre V589 requiere mejora neta de cobertura y MRR; los resultados frescos de componente no equivalen a V589. No usar resultados para retocar umbrales. Solo memoria, un hilo."
PROTOCOL2="R77b, antes de seleccionar productos naturales. Hasta 80 casos nuevos de Enveda NP-examples, por hash R77B-panel, un esqueleto por consulta, [M+H]+ y m\u00ednimo tres energ\u00edas simples observadas. Excluir masas/alias de los paneles hist\u00f3ricos R67B y R69 y las identidades de las revisiones qu\u00edmicas seleccionadas. Usar el mayor n\u00famero disponible hasta 80 sin relajar. Se retienen todos los casos aunque el generador no proponga candidatos. Sin b\u00fasqueda en cat\u00e1logo en la predicci\u00f3n, todas las propuestas deben generarse por las mismas ediciones R77 aplicadas a los mismos an\u00e1logos espectrales fuera de Enveda. Usar las cinco referencias, umbral 0,45, score estructural ponderado y desempate de masa y hash ya fijados. Prueba primaria top25 del generador de espectros contra 49 generaciones de control con otras referencias de la misma diferencia de masa, n\u00famero de donantes y pesos; si hay un solo donante para un desplazamiento el control lo puede conservar. Informar cobertura antes del corte y top3, puestos, precisi\u00f3n de las consultas atendidas y l\u00edmites de incertidumbre. Las mol\u00e9culas son nuevas respecto de R67B y R69; la fuente se hab\u00eda usado en la comunidad. B es validaci\u00f3n del m\u00f3dulo de generaci\u00f3n; a\u00fan no existe un replay completo V589 en estas nuevas consultas. No ajustar transformaciones ni modelo tras evaluar. Auditar despu\u00e9s de congelar la falta de cobertura Enveda-180 comparando el universo COCONUT global y la ventana en la uni\u00f3n train+COCONUT. Auditar las dos recuperaciones hist\u00f3ricas."
import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS","ARROW_NUM_THREADS"):
    os.environ[name]="1"
import sys,json,hashlib,time,math,socket,io
from pathlib import Path
from collections import defaultdict,Counter
from functools import lru_cache
def offline(*args,**kwargs): raise RuntimeError("R77 offline")
socket.socket.connect=socket.socket.connect_ex=socket.getaddrinfo=offline
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
from numba import njit
from rdkit import Chem,DataStructs
from rdkit.Chem import rdMolDescriptors as desc,rdFingerprintGenerator,AllChem
sys.path.insert(0,str(Path('tools').resolve()))
from metric_key import metric_key
official=lru_cache(None)(metric_key)
E=Path("experiments")
A=E/"claude_ciego_clase3_20261106/tools/analog_index"
C=E/"r35_open_retrieval/catalogue"
HIST=E/"r74_v589_amine_transfer/run"
P=1.007276466621
read=lambda p:json.loads(p.read_text(encoding="utf-8-sig"))
def dig(t): return hashlib.sha256(t.encode()).hexdigest()
def seal(x):return dig(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False))
def filesha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,"sha256").hexdigest()
def frame(p):return pq.read_table(p,use_threads=False).to_pandas(use_threads=False)
print('PROTOCOL SHA',dig(PROTOCOL),flush=True)
manifest=read(A/"manifest.json");fm=read(C/"manifest.json")
for root,expected in ((A,manifest['files']),(C,fm['files'])):
    for nm,hashed in expected.items(): assert filesha(root/nm)==hashed,(root,nm)
ar={k:np.load(A/(k+'.npy'),mmap_mode='r') for k in ['adduct','lib','ident','mode','prec','mz','w']}
ident=frame(A/'identities.parquet')
lookup=frame(E/'r70_parent_feasibility_census/upload/reference_identity_lookup.parquet').set_index('normalized_smiles')
ident=ident.join(lookup,on='smiles')
struct=frame(E/'r27_fragment_presence_student/sources/structures.parquet')
scaf=struct.set_index('smiles')['scaffold_group']
ident=ident.join(scaf,on='smiles')
key=ident.metric_key.fillna('').to_numpy()
group=ident.group_token.fillna('').to_numpy()
rawkey=ident.inchikey14.to_numpy()
id_mass=ident.mono_mass.to_numpy()
id_smi=ident.smiles.to_numpy()
sc=ident.scaffold_group.fillna(-1).to_numpy()
L=manifest['libs']; AD=manifest['adducts']; aid=(AD['[M+H]+'],AD['[M-H]-'])
def curate():
    excluded=set()
    for n in ['r72_fixed_isomers','r73_amine_analogs']:
        past=read(E/n/'run/answers.json')
        excluded.update(v['key'] for v in past.values())
    old=read(E/'r71_chemical_case_review/evaluation_v1/case_results.json')['records']
    excluded.update(v['true_metric_key'] for v in old)
    excluded.update(c['official_key'] for v in old for c in v['choices'])
    for rr in read(E/'r20_individual_blind200/public_rows_post_unblind.json').values():
        for v in rr:
            s=v['values']['normalized_smiles']
            if s in lookup.index:excluded.add(lookup.at[s,'metric_key'])
    npids=np.unique(ar['ident'][ar['lib']==L['enveda-np-examples']])
    excluded.update(key[npids])
    oldgroup=set(group[ident.metric_key.isin(excluded).to_numpy()])
    librows=np.flatnonzero((ar['lib']==L['enveda-180']) & np.isin(ar['adduct'],aid) & (ar['mz'][:,4]>0))
    sids=ar['ident'][librows]
    a=ar['adduct'][librows]
    good=(np.abs((ar['prec'][librows] - np.where(a==aid[0],P,-P))-id_mass[sids])<=id_mass[sids]*1e-5)
    good&=ar['mode'][librows]==np.where(a==aid[0],1,-1)
    librows=librows[good]; sids=sids[good];a=a[good]
    eligible=set(map(int,sids[a==aid[0]]))&set(map(int,sids[a==aid[1]]))
    eligible=[i for i in eligible if key[i] and group[i] and group[i] not in oldgroup and sc[i]>=0 and 100<=id_mass[i]<=800]
    seen,sel=set(),[]
    for i in sorted(eligible,key=lambda i:(dig("R77-panel"+key[i]),rawkey[i])):
        if sc[i] in seen:continue
        sel.append(i);seen.add(sc[i])
        if len(sel)==80:break
    assert len(sel)==80
    take=librows[np.isin(sids,sel)]
    wanted=set(map(int,take));ce_by={}
    pf=pq.ParquetFile('data/train.parquet');start=0
    for j in range(pf.num_row_groups):
        n=pf.metadata.row_group(j).num_rows
        ix=sorted(w-start for w in wanted if start<=w<start+n)
        if ix:
            tab=pf.read_row_group(j,columns=['collision_energy_ev','inchikey14','adduct','instrument_type'],use_threads=False).take(pa.array(ix)).to_pylist()
            for v,r in zip(ix,tab):
                idx=start+v
                assert r['inchikey14']==rawkey[ar['ident'][idx]] and AD[r['adduct']]==ar['adduct'][idx]
                ce_by[idx]=(tuple(r['collision_energy_ev'] or []),r['instrument_type'])
        start+=n
    queries={};answers={}
    for i in sel:
        qid='F'+dig("R77-anon"+key[i])[:13];answers[qid]=key[i];modes={}
        for code in aid:
            byce={}
            for ix in take[(ar['ident'][take]==i)&(ar['adduct'][take]==code)]:
                ce,inst=ce_by[int(ix)]
                # retain distinct energies and prefer the predetermined row order among technical replicates.
                byce.setdefault((ce,inst),ix)
            order=sorted(byce,key=lambda t:(t[1]!='timsTOF',len(t[0])!=1,t[0]))[:3]
            modes[code]=[(float(ar['prec'][idx]),np.array(ar['mz'][idx],dtype=float),np.array(ar['w'][idx],dtype=float)) for idx in [byce[o] for o in order]]
        queries[qid]=modes
    return queries,answers, set(group[sel])|set(group[npids]),set(key[sel])|set(key[npids]),set(rawkey[sel])|set(rawkey[npids])
queries,fresh_truth,ban_groups,ban_keys,ban_raw=curate()
def observation(row):
    mz=np.asarray(row.ms2_mzs);it=np.asarray(row.ms2_normalized_intensities)
    valid=(mz>0)&(mz<row.precursor_mz-.5)&(it>=.01)&np.isfinite(mz)&np.isfinite(it)
    ids=np.flatnonzero(valid);ids=ids[np.argsort(-it[ids],kind='stable')[:16]]
    m,w=np.zeros(16),np.zeros(16);m[:len(ids)]=mz[ids];w[:len(ids)]=np.sqrt(it[ids]/max(it[ids].sum(),1e-10))
    return float(row.precursor_mz),m,w
hq=frame(HIST/'input/mass-spectra/test.parquet')
hist={i:{aid[0]:[observation(r) for r in g.itertuples()]} for i,g in hq.groupby('molecule_id')}
base={mid:[official(s) for s in cell.split(';')] for mid,cell in pd.read_csv(HIST/'submission.csv',dtype=str).itertuples(index=False)}
libmax=frame(HIST/'frozen_candidate_evidence.parquet').groupby('molecule_id').library_max.max().to_dict()
assert set(hist)==set(base) and all(len(set(r))==25 for r in base.values())
mask=read(E/'r69_fresh_mass_confirmation/consumers/upload/reference_mask.json')
maskkey=set(mask['forbidden_metric_keys']) | set(mask['forbidden_raw_keys'])
masksmi=set(mask['forbidden_smiles_sha256'])
maskgrp=set(mask['blocked_group_tokens'])
maskkey.update(lookup.loc[lookup.group_token.isin(maskgrp),'metric_key'])
ban_raw.update(mask['forbidden_raw_keys']);ban_keys.update(maskkey);ban_groups.update(maskgrp)
allowedlibs=[L[k] for k in ['massbank','riken','gnps','mona','msdial','masaryk','pluskal_ms2']]
id_ok=~(ident.metric_key.isin(ban_keys).to_numpy()|ident.group_token.isin(ban_groups).to_numpy()|ident.inchikey14.isin(ban_raw).to_numpy())
id_ok &= ident.metric_key.notna().to_numpy() & ident.group_token.notna().to_numpy() & np.isfinite(id_mass)
allowed=np.isin(ar['lib'],allowedlibs)&id_ok[ar['ident']]&(ar['mz'][:,4]>0)
refs={}
for code in aid:
    ix=np.flatnonzero(allowed & (ar['adduct']==code) & (ar['mode']==(1 if code==aid[0] else -1)))
    ix=ix[np.abs(ar['prec'][ix]-id_mass[ar['ident'][ix]]-(P if code==aid[0] else -P))<=id_mass[ar['ident'][ix]]*1.5e-5]
    ix=ix[np.argsort(ar['prec'][ix],kind='stable')];refs[code]=(ar['prec'][ix],ix)
cat=frame(C/'representations.parquet')
fps=np.load(C/'fingerprints.npy',mmap_mode='r')
assert len(fps)==len(cat)
keys=cat.key.to_numpy();smi=cat.smiles.to_numpy();mass=cat.mass.to_numpy()
# Index representative for mapping known reference structures to the same molecular-fingerprint encoding.
eligible_c=np.flatnonzero((cat.source.to_numpy()&2)!=0)
sortc=eligible_c[np.argsort(mass[eligible_c],kind='stable')]; sortmass=mass[sortc]
fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
@lru_cache(30000)
def bits(s):
    m=Chem.MolFromSmiles(s)
    if m is None:return None
    Chem.RemoveStereochemistry(m)
    return np.packbits(fpgen.GetFingerprintAsNumPy(m))
assert np.array_equal(bits(smi[sortc[0]]),fps[sortc[0]])
pop=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1).astype(np.uint8)
offsets=np.array([s*x for x in [2.015650,14.015650,15.994915,28.031300,42.010565,146.057909,162.052824] for s in [-1,1]])
print('FROZEN sources, queries, disjoint reference rows',len(sortc),len(queries),len(hist),[len(z[1]) for z in refs.values()],seal(sorted(queries)),flush=True)
@njit
def pair_scores(qm,qw,qprec,dm,dw,dprec):
    scores=np.zeros(len(dm))
    for r in range(len(dm)):
        delta=qprec-dprec[r]; pairs=np.empty(256); rows=np.empty(256,np.int64); cols=np.empty(256,np.int64)
        n=0
        for j in range(16):
            if qm[j]<=0:continue
            for k in range(16):
                if dm[r,k]<=0:continue
                diff=qm[j]-dm[r,k];tol=max(.005,qm[j]*1e-5)
                if abs(diff)<=tol or abs(diff-delta)<=tol:
                    rows[n]=j;cols[n]=k;pairs[n]=qw[j]*dw[r,k];n+=1
        if n<3:continue
        u,v=0,0;s=0.;matched=0
        for pos in np.argsort(pairs[:n])[::-1]:
            a,b=1<<rows[pos],1<<cols[pos]
            if not (u&a) and not (v&b):
                s+=pairs[pos];matched+=1;u|=a;v|=b
        if matched>=3 and s<.995:scores[r]=s
    return scores

def related(views,code,neutral):
    sp,ix=refs[code];ion=neutral+(P if code==aid[0] else -P)
    tracks={};available={};bests={}
    for oi,off in enumerate(offsets):
        target=ion+off;tol=max(.002,target*1.5e-5)
        lo,hi=sp.searchsorted([target-tol,target+tol])
        rows=ix[lo:hi]
        if not len(rows):continue
        ids=ar['ident'][rows]
        kept=np.abs(id_mass[ids]-(neutral+off))<=max(.002,(neutral+off)*1.5e-5)
        rows=rows[kept];ids=ids[kept]
        if not len(rows):continue
        # Collapse repeats, alternative representations and redistributions of the same official identity.
        names=key[ids]
        labs,first,groups=np.unique(names,return_index=True,return_inverse=True)
        reps=ids[first];available[oi]=reps
        means=np.zeros(len(labs))
        dm=np.asarray(ar['mz'][rows],dtype=np.float64);dw=np.asarray(ar['w'][rows],dtype=np.float64)
        for qprec,qm,qw in views:
            s=pair_scores(qm,qw,qprec,dm,dw,ar['prec'][rows])
            per_id=np.zeros(len(labs));np.maximum.at(per_id,groups,s)
            means+=per_id/len(views)
        for j in np.flatnonzero(means>=.45):
            id_=int(reps[j]);t=(float(means[j]),id_,oi)
            if labs[j] not in bests or t[0]>bests[labs[j]][0]:bests[labs[j]]=t
    chosen=sorted(bests.values(),key=lambda x:(-x[0],key[x[1]]))[:5]
    return chosen,available

rxs={
 -14.01565:['[C;H3;D1]-[O;X2:1]-[*:2]>>[OH:1]-[*:2]','[C;H3;D1]-[N;X3:1]>>[NH:1]'],
 14.01565:['[O;H1:1]>>[O:1]C','[N;H1;+0:1]>>[N:1]C','[N;H2;+0:1]>>[NH:1]C'],
 15.994915:['[N;H0;X3;+0:1]>>[N+:1][O-]','[C,c;!H0:1]>>[*:1]O'],
 -15.994915:['[N+;X4:1]-[O-;D1]>>[N;+0:1]','[C,c:1]-[O;H1;D1]>>[*:1]'],
 2.01565:['[C:1]=[O:2]>>[C:1][OH:2]'],
 -2.01565:['[C;H1,H2:1]-[OH:2]>>[C:1]=[O:2]'],
 42.010565:['[O;H1:1]>>[O:1]C(=O)C','[N;H1;+0:1]>>[N:1]C(=O)C','[N;H2;+0:1]>>[NH:1]C(=O)C'],
 -42.010565:['[CH3]-[C](=O)-[O:1]-[*:2]>>[OH:1]-[*:2]','[CH3]-[C](=O)-[N:1]>>[NH:1]']}
rxs={round(d,5):[AllChem.ReactionFromSmarts(v) for v in rs] for d,rs in rxs.items()}
def generate(parents,neutral):
    res={}
    for _,i,oi in parents:
        m=Chem.MolFromSmiles(id_smi[i])
        if m is None:continue
        Chem.RemoveStereochemistry(m)
        for rx in rxs.get(round(-offsets[oi],5),[]):
            for item, in rx.RunReactants((m,)):
                try:
                    Chem.SanitizeMol(item)
                    if Chem.GetFormalCharge(item) or abs(desc.CalcExactMolWt(item)-neutral)>neutral*1e-5:continue
                    s=Chem.MolToSmiles(item);k=official(s)
                    if k:res.setdefault(k,(s,float(desc.CalcExactMolWt(item))))
                except (ValueError,RuntimeError):continue
    return res

def neutral_mass(views):
    return float(np.median([np.median([p-(P if code==aid[0] else -P) for p,_,_ in rr]) for code,rr in views.items()]))
def score_query(qid,views,is_history):
    neutral=neutral_mass(views);tol=neutral*1e-5
    pooled={c:related(v,c,neutral) for c,v in views.items()}
    parents=[a for chosen,_ in pooled.values() for a in chosen]
    edits=generate(parents,neutral) if is_history else {}
    lo,hi=sortmass.searchsorted([neutral-tol,neutral+tol])
    candidates={}
    for idx in sortc[lo:hi]:
        k=keys[idx]
        if is_history and (k in maskkey or dig(smi[idx]) in masksmi):continue
        error=round(abs(mass[idx]/neutral-1)*1e6,5)
        if k not in candidates or error<candidates[k][0]:candidates[k]=(error,int(idx))
    genonly=set(edits)-set(candidates)
    for k in genonly:candidates[k]=(round(abs(edits[k][1]/neutral-1)*1e6,5),None)
    kk=sorted(candidates,key=lambda k:(candidates[k][0],dig('R77-tie'+k)))
    rng=np.random.default_rng(int(dig('R77-control'+qid)[:16],16))
    out=dict(mass=kk[:25],pool=kk,gen=list(sorted(edits)),genonly=list(sorted(genonly)),rankings={}, donor_keys=[key[p[1]] for p in parents],
             per_mode={str(c):len(z[0]) for c,z in pooled.items()})
    nc=0 if is_history else 99
    if not kk:
        out.update(joint=[],pos=[],null=[[] for _ in range(nc)],strong=[]);return out
    cf=np.stack([fps[candidates[k][1]] if candidates[k][1] is not None else bits(edits[k][0]) for k in kk])
    counts=pop[cf].sum(1,dtype=np.uint32)
    @lru_cache(None)
    def sims(i):
        h=bits(id_smi[i])
        if h is None:return np.zeros(len(kk))
        inter=pop[cf&h].sum(1,dtype=np.uint32)
        return inter/np.maximum(1,counts+int(pop[h].sum())-inter)
    scores=[];nulls=[];positive=np.zeros(len(kk))
    for code,(chosen,options) in pooled.items():
        if not chosen:continue
        weights=np.array([z[0]**2 for z in chosen]);weights/=weights.sum()
        curr=np.zeros(len(kk));null=np.zeros((nc,len(kk)))
        for w,(val,i,oi) in zip(weights,chosen):
            curr+=w*sims(i)
            if nc:
                # Preserve donor mass shift, query polarity, weights and number of donors.
                # Sampling with replacement independently across slots also admits fixed/singleton slots.
                for j,k in enumerate(rng.choice(options[oi],size=nc,replace=True)):
                    null[j]+=w*sims(int(k))
        scores.append(curr);nulls.append(null)
        if code==aid[0]:positive=curr
    joined=np.mean(scores,axis=0) if scores else positive
    rand=np.mean(nulls,axis=0) if nulls else np.zeros((nc,len(kk)))
    def order(x):
        return [kk[i] for i in np.argsort(-x.round(10),kind='stable')[:25]]
    out.update(pos=order(positive),joint=order(joined),null=[order(v) for v in rand],
               strong=[kk[i] for i in np.argsort(-joined.round(10),kind='stable') if joined[i]>=.4])
    return out
r={}
for kind,qset in [('fresh',queries),('historical',hist)]:
    for count,(qid,views) in enumerate(sorted(qset.items()),1):
        z=score_query(qid,views,kind=='historical')
        if kind=='historical':
            b=base[qid]
            new=[k for k in z['strong'] if k not in b][:3] if len(set(z['donor_keys']))>=2 and libmax[qid]<.9 else []
            z['integrated']=(b[:3]+new+b[3:])[:25]
            z['inserted']=new
        r[qid]=z
        if count%20==0:print('SCORED',kind,count,flush=True)
pred_hash=seal(r);print('PREDICTION LOCK',pred_hash,flush=True)
# No label joins before the full lock. Curator never supplies a query-to-identity map to score_query.
assert pred_hash==seal(r)
old=read(E/'r76_v589_case_review/results.json')['cases']
old_ids=read(E/'r76_v589_case_review/run/locked_predictions.json')
hist_truth={old_ids[i]['mid']:c['true_key'] for i,c in old.items()}
assert set(hist_truth)==set(hist)
assert not (set(hist_truth.values()) & set(fresh_truth.values()))
assert not (set(fresh_truth.values())|set(hist_truth.values())) & {k for z in r.values() for k in z['donor_keys']}
def ranks(qids,truth,get):
    out=[]
    for q in qids:
        v=get(q);k=truth[q];out.append(v.index(k)+1 if k in v else 0)
    return np.array(out)
def metric(a):
    return dict(n=len(a),top1=int(np.sum(a==1)),top3=int(np.sum((a>0)&(a<=3))),top25=int(np.sum((a>0)&(a<=25))),mrr=float(np.average(np.where(a>0,1/np.maximum(1,a),0))))
def difference(a,b):
    av=(a>0)&(a<=3);bv=(b>0)&(b<=3)
    diff=np.where(a>0,1/np.maximum(1,a),0)-np.where(b>0,1/np.maximum(1,b),0)
    rng=np.random.default_rng(771101)
    ix=rng.integers(0,len(a),(3000,len(a)))
    return dict(gained3=int(sum(av&~bv)),lost3=int(sum(bv&~av)),gained25=int(sum((a>0)&(b==0))),lost25=int(sum((b>0)&(a==0))),
        delta_mrr=float(diff.mean()),interval_mrr=np.quantile(diff[ix].mean(1),[.025,.975]).tolist(),
        interval_net3_fraction=np.quantile((av.astype(float)-bv.astype(float))[ix].mean(1),[.025,.975]).tolist())
rr={}
for title,truth in [('fresh',fresh_truth),('historical',hist_truth)]:
    qids=sorted(truth)
    values={arm:ranks(qids,truth,lambda q:r[q][arm]) for arm in ['mass','pos','joint']}
    ret=dict(pool_coverage=sum(truth[q] in r[q]['pool'] for q in qids),pool_size_median=float(np.median([len(r[q]['pool']) for q in qids])),
       q_with_analogs=sum(any(r[q]['per_mode'].values()) for q in qids),
       q_with_both=sum(all(r[q]['per_mode'].get(str(c),0)>0 for c in aid) for q in qids),
       by_arm={arm:metric(v) for arm,v in values.items()},
       joint_vs_mass=difference(values['joint'],values['mass']),joint_vs_pos=difference(values['joint'],values['pos']))
    if title=='fresh':
        perm=[metric(ranks(qids,truth,lambda q:r[q]['null'][v])) for v in range(99)]
        ret['null']={k:dict(mean=float(np.mean([v[k] for v in perm])),min=float(min(v[k] for v in perm)),
                        max=float(max(v[k] for v in perm)),ge=sum(v[k]>=ret['by_arm']['joint'][k] for v in perm)) for k in ['mrr','top3','top25']}
    else:
        ba=ranks(qids,truth,lambda q:base[q]);it=ranks(qids,truth,lambda q:r[q]['integrated'])
        ret.update(v589=metric(ba),integrated=metric(it),vs_base=difference(it,ba),
            queries_with_changes=sum(bool(r[q]['inserted']) for q in qids),
            n_edits=sum(len(r[q]['gen']) for q in qids), queries_with_edits=sum(bool(r[q]['gen']) for q in qids),
            mass_covered_baseline_misses=sum(truth[q] in r[q]['pool'] and truth[q] not in base[q] for q in qids),
            recovered_by_generation_outside25=sum(truth[q] in r[q]['gen'] and truth[q] not in base[q] for q in qids),
            true_outside25_inserted=sum(truth[q] in r[q]['inserted'] and truth[q] not in base[q] for q in qids),
            forbidden_direct_leaks=sum(k in maskkey for q in qids for k in set(r[q]['pool'])-set(r[q]['gen'])),protected=sum(libmax[q]>=.90 for q in qids))
        assert ret['forbidden_direct_leaks']==0
    rr[title]=ret
print('RESULT_JSON',json.dumps(dict(lock=pred_hash,cohort_lock=seal(sorted(queries)),stats=rr)),flush=True)

ordered_hist={q:r[q] for q in hist}
set_fresh=set(fresh_truth.values())
print("R77B PROTOCOL SHA",dig(PROTOCOL2),flush=True)
def np_panel():
    deny=set(fresh_truth.values())
    deny.update(v['true_metric_key'] for v in read(E/'r71_chemical_case_review/evaluation_v1/case_results.json')['records'])
    for n in ['r72_fixed_isomers','r73_amine_analogs']:
        deny.update(v['key'] for v in read(E/n/'run/answers.json').values())
    for rows in read(E/'r20_individual_blind200/public_rows_post_unblind.json').values():
        for v in rows:
            s=v['values']['normalized_smiles']
            if s in lookup.index:deny.add(lookup.at[s,'metric_key'])
    forbidden_groups=set(group[ident.metric_key.isin(deny).to_numpy()])
    prior_mass=np.array([*frame(E/'r67b_generation_repairs/panel/queries.parquet').precursor_mz,*hq.precursor_mz])
    ix=np.flatnonzero((ar['lib']==L['enveda-np-examples'])&(ar['adduct']==aid[0])&(ar['mode']==1)&(ar['mz'][:,4]>0))
    skip=set()
    for i in np.unique(ar['ident'][ix]):
        if np.any(abs(prior_mass-(id_mass[i]+P))<=max(.006,id_mass[i]*0.000015)):skip.add(int(i))
    ids=ar['ident'][ix]
    allow=(np.abs(ar['prec'][ix]-P-id_mass[ids])<=id_mass[ids]*1e-5) & ~np.isin(ids,list(skip))
    ix=ix[allow];wanted=set(map(int,ix));rows=defaultdict(dict)
    pf=pq.ParquetFile('data/train.parquet');start=0
    for j in range(pf.num_row_groups):
        n=pf.metadata.row_group(j).num_rows
        take=sorted(idx-start for idx in wanted if start<=idx<start+n)
        if take:
            meta=pf.read_row_group(j,columns=['collision_energy_ev','inchikey14','instrument_type','collision_energy_orig_units'],use_threads=False).take(pa.array(take)).to_pylist()
            for v,rec in zip(take,meta):
                row=start+v;i=ar['ident'][row];ce=rec['collision_energy_ev']
                assert rec['inchikey14']==rawkey[i]
                if not ce or len(ce)!=1 or not np.isfinite(ce[0]) or ce[0]<=0 or rec['instrument_type']!='timsTOF' or rec['collision_energy_orig_units']!='eV':continue
                rows[int(i)].setdefault(float(ce[0]),row)
        start+=n
    chosen={};answers={};seen=set()
    for i in sorted(rows,key=lambda i:(dig('R77B-panel'+key[i]),rawkey[i])):
        if not key[i] or not group[i] or sc[i]<0 or group[i] in forbidden_groups or sc[i] in seen or len(rows[i])<3:continue
        seen.add(sc[i]);qid='N'+dig('R77B-query'+key[i])[:13];answers[qid]=key[i]
        chosen[qid]={aid[0]:[(float(ar['prec'][v]),ar['mz'][v].astype(float),ar['w'][v].astype(float)) for ce,v in sorted(rows[i].items())]}
        if len(chosen)==80:break
    assert all(v in ban_keys for v in answers.values())
    return chosen,answers
npq,np_truth=np_panel()
print('NEW NP panel',len(npq),seal(sorted(npq)),flush=True)
@lru_cache(32768)
def variants(i,oi):
    return generate([(1.,i,oi)],id_mass[i]-offsets[oi])
def gen_only(donors,m):
    candidates={}
    for val,i,oi in donors:
        for k,(s,x) in variants(i,oi).items():
            if abs(x-m)<=m*1e-5:candidates.setdefault(k,(s,x))
    kk=sorted(candidates,key=lambda k:(round(abs(candidates[k][1]/m-1)*1e6,5),dig('R77-tie'+k)))
    if not kk:return [],[]
    arr=np.stack([bits(candidates[k][0]) for k in kk]);sz=pop[arr].sum(1,dtype=np.uint32)
    sim=np.zeros(len(kk))
    for val,i,oi in donors:
        b=bits(id_smi[i]);intersection=pop[arr&b].sum(1,dtype=np.uint32)
        sim+=val*val*intersection/np.maximum(1,sz+int(pop[b].sum())-intersection)
    sim/=sum(val*val for val,i,oi in donors)
    return [kk[k] for k in np.argsort(-sim.round(10),kind='stable')[:25]],kk
NP={}
for count,(qid,vv) in enumerate(sorted(npq.items()),1):
    m=neutral_mass(vv);chosen,options=related(vv[aid[0]],aid[0],m)
    actual,allkeys=gen_only(chosen,m)
    rng=np.random.default_rng(int(dig("R77B-MASS-CONTROL"+qid)[:16],16))
    fake=[]
    for t in range(49):
        seen=set();draw=[]
        for val,i,oi in chosen:
            ready=[int(d) for d in options[oi] if key[d] not in seen]
            assert ready
            d=ready[rng.integers(len(ready))];draw.append((val,d,oi));seen.add(key[d])
        fake.append(gen_only(draw,m)[0])
    NP[qid]=dict(actual=actual,pool=allkeys,null=fake,donors=[key[i] for val,i,oi in chosen])
    if count%20==0:print("NP LOCK PROGRESS",count,flush=True)
lock2=seal(NP)
print("R77B PREDICTION LOCK",lock2,flush=True)
assert not(set(np_truth.values()) & {k for z in NP.values() for k in z['donors']})
qs=sorted(np_truth)
obs=ranks(qs,np_truth,lambda q:NP[q]['actual'])
rand=np.stack([ranks(qs,np_truth,lambda q:NP[q]['null'][j]) for j in range(49)])
metrics=[metric(v) for v in rand]
np_result=dict(n=len(qs),n_donors=sum(bool(NP[q]['donors']) for q in qs),n_pool=sum(bool(NP[q]['pool']) for q in qs),n_in_pool=sum(np_truth[q] in NP[q]['pool'] for q in qs),tot_proposals=sum(len(NP[q]['pool']) for q in qs),
               observed=metric(obs),correct_ranks=sorted(obs[obs>0].tolist()),by_null={})
for k,f in [('top25',lambda v:((v>0)&(v<=25)).astype(float)),('top3',lambda v:((v>0)&(v<=3)).astype(float)),('mrr',lambda v:np.where(v>0,1/np.maximum(1,v),0))]:
    real=np_result['observed'][k];perm=[s[k] for s in metrics]
    diff=f(obs)-f(rand).mean(0)
    rng=np.random.default_rng(771102);ind=rng.integers(0,len(qs),(5000,len(qs)))
    np_result['by_null'][k]=dict(mean=float(np.mean(perm)),min=float(min(perm)),max=float(max(perm)),ge=sum(x>=real for x in perm),per_query_delta=float(diff.mean()),CI=np.quantile(diff[ind].mean(1),[.025,.975]).tolist())
# Now use the answers to distinguish lack of reference coverage from bad observed neutral mass.
cat_keys=set(keys[sortc]);whole_keys=set(keys);fs={}
for q,k in fresh_truth.items():
    m=neutral_mass(queries[q]);fs[q]=(k in cat_keys,k in whole_keys)
all_masses=defaultdict(list)
for ki,x in zip(keys,mass):
    if ki in set_fresh:all_masses[ki].append(x)
fresh_audit=dict(in_global_coconut=sum(a for a,b in fs.values()),in_global_union=sum(b for a,b in fs.values()),in_union_window=sum(any(abs(x-neutral_mass(queries[q]))<=1e-5*neutral_mass(queries[q]) for x in all_masses[k]) for q,k in fresh_truth.items()))
old_cases=read(E/'r76_v589_case_review/results.json')['cases']
old_ids=read(E/'r76_v589_case_review/run/locked_predictions.json')
hist_join={old_ids[i]['mid']:(i,c['true_key'],c['name']) for i,c in old_cases.items()}
hist_details=[]
for q,z in ordered_hist.items():
    i,k,n=hist_join[q];rk=lambda arr:arr.index(k)+1 if k in arr else None
    if rk(z['integrated'])!=rk(base[q]) or k in z['gen'] and k not in base[q]:
        hist_details.append(dict(case=i,name=n,before=rk(base[q]),after=rk(z['integrated']),generated=k in z['gen'],generator_catalog_rank=rk(z['joint'])))
print("RESULT_B",json.dumps(dict(cohort_seal=seal(sorted(npq)),prediction_seal=lock2,fresh_audit=fresh_audit,np_result=np_result,historical=hist_details),ensure_ascii=True),flush=True)

def analyze_panel(panel,truth):
    preds={}
    for q,vv in sorted(panel.items()):
        massq=neutral_mass(vv);chosen,_=related(vv[aid[0]],aid[0],massq)
        pred,pool=gen_only(chosen,massq)
        preds[q]=(pred,pool,[(round(val,4),round(float(-offsets[oi]),5),key[i]) for val,i,oi in chosen])
    locked=seal(preds)
    nontrivial={}
    trace=[]
    for tag,idx in [('all',list(sorted(truth))),('at_least_4_candidates',[q for q in sorted(truth) if len(preds[q][1])>=4]),('at_least_2_candidates',[q for q in sorted(truth) if len(preds[q][1])>=2])]:
        if idx:
            nontrivial[tag]=metric(ranks(idx,truth,lambda q:preds[q][0]))
    for q,(arr,pool,parents) in preds.items():
        if truth[q] not in arr:continue
        m=neutral_mass(panel[q]);chosen,_=related(panel[q][aid[0]],aid[0],m)
        supporting=[]
        for val,i,oi in chosen:
            if truth[q] in variants(i,oi):
                supporting.append(dict(parent=key[i],delta=round(float(-offsets[oi]),5),spectral=round(val,3)))
        trace.append(dict(q=q,rank=arr.index(truth[q])+1,proposals=len(pool),nparents=len(chosen),support=supporting))
    return dict(lock=locked,summary=nontrivial,n_proposed=sum(bool(v[1]) for v in preds.values()),trace=trace)
audit_n=analyze_panel(npq,np_truth)
assert audit_n['summary']['all']['top3']==10
audit_f=analyze_panel(queries,fresh_truth)
oc=read(E/'r76_v589_case_review/results.json')['cases']
om=read(E/'r76_v589_case_review/run/locked_predictions.json')
old_j={om[i]['mid']:(i,c['true_key'],c['name']) for i,c in oc.items()}
gate={}
for q,z in ordered_hist.items():
    i,k,n=old_j[q]
    if k not in z['gen'] or k in base[q]:continue
    neutral=neutral_mass(hist[q]);chosen,_=related(hist[q][aid[0]],aid[0],neutral)
    reasons=[]
    if libmax[q]>=.9:reasons.append('protected_library')
    if len(set(z['donor_keys']))<2:reasons.append('fewer_than_2_donors')
    if k not in z['strong']:reasons.append('structure_score_below_0.4')
    gate[i]=dict(name=n,final_rank=z['integrated'].index(k)+1 if k in z['integrated'] else None,gate=reasons,donors=len(chosen),library_max=float(libmax[q]),fragment_parents=[(key[j],round(float(-offsets[oi]),5),round(v,3)) for v,j,oi in chosen if k in variants(j,oi)])
print('AUDIT_RESULT',json.dumps(dict(NP=audit_n,Enveda180=audit_f,historical=gate),ensure_ascii=True),flush=True)

assert pred_hash=='d649af1873ed0209abfa42e77f44fc38683be58b240c47335e7f85368aaa2157'
assert lock2=='86f9933fb272b3e07918082051cc2a500e9c482a4cb88a6e4a64009ac3c63084'
print('BOTH LOCKS VERIFIED')
