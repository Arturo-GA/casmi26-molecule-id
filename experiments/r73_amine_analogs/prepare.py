from collections import Counter, defaultdict
from functools import lru_cache
from shared import *
from spectra import fetch,pick_query
import numpy as np
import pyarrow.parquet as pq
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator as fg
from rdkit.Chem.Scaffolds import MurckoScaffold

lookup_path=ROOT/"experiments/r70_parent_feasibility_census/upload/reference_identity_lookup.parquet"
index_path=ROOT/"experiments/r27_fragment_presence_student/sources/structures.parquet"
t=pq.read_table(lookup_path,columns=["normalized_smiles","metric_key"],use_threads=False)
lookup=dict(zip(t[0].to_pylist(),t[1].to_pylist()))
rows=pq.read_table(index_path,columns=["smiles","inchikey14","identity_group","n_pos","mono_mass","n_heavy","libs"],use_threads=False).to_pylist()
bykey=defaultdict(list)
bygroup=defaultdict(set)
byraw=defaultdict(set)
for r in rows:
    k=lookup[r["smiles"]]
    if k:
        bykey[k].append(r)
        bygroup[r["identity_group"]].add(k)
        byraw[r["inchikey14"]].add(k)


def alias_closure(ks):
    seen=set(ks)
    pending=list(seen)
    while pending:
        for r in bykey.get(pending.pop(),[]):
            more=(bygroup[r["identity_group"]]|byraw[r["inchikey14"]])-seen
            seen.update(more)
            pending.extend(more)
    return seen


old_ans=read(PREV/"run/answers.json")
old_blocks=read(PREV/"run/fixed_catalog.json")
old={k for b in old_blocks.values() for k in b["candidates"]}
old.update(r["key"] for r in old_ans.values())
for r in read(ROOT/"experiments/r71_chemical_case_review/evaluation_v1/case_results.json")["records"]:
    old.add(r["true_metric_key"])
    old.update(c["official_key"] for c in r["choices"])
for rr in read(ROOT/"experiments/r20_individual_blind200/public_rows_post_unblind.json").values():
    old.update(lookup.get(r["values"]["normalized_smiles"]) or metric_key(r["values"]["normalized_smiles"]) for r in rr)
old.update(k for k,rr in bykey.items() if any("np-examples" in r["libs"] for r in rr))
old=alias_closure(old)
old_cores={r["block"] for r in old_ans.values() if r["family"]=="amine"}
known=sorted(bykey,key=lambda k:digest("R73-pick"+k))
prospects=[]
seen_cores=set()
counts=Counter()
official=lru_cache(None)(metric_key)
for k in known:
    if k in old: continue
    valid=[r for r in bykey[k] if r["n_pos"] and 100<=r["mono_mass"]<=750 and r["n_heavy"]<=55 and "N" in r["smiles"] and "O" in r["smiles"] and "." not in r["smiles"]]
    if not valid: continue
    r=valid[0]
    labelled_oxide="[O-]" in r["smiles"]
    if counts["C-hydroxyl"]>=128 and not labelled_oxide: continue
    m=bare(r["smiles"])
    if m is None: continue
    oxide=m.HasSubstructMatch(OXIDE)
    side=CLASSES[0] if oxide else CLASSES[1]
    if counts[side]>=128: continue
    cc=oxide_cores(m) if oxide else hydroxyl_cores(m)
    for core in sorted(cc,key=lambda c:digest("R73-core"+c)):
        if core in seen_cores or digest("R72-blockamine"+core)[:16] in old_cores: continue
        candidates={}
        sides=defaultdict(set)
        for s,label in sorted(variants("amine",core).items()):
            mk=official(s)
            if mk:
                candidates.setdefault(mk,s)
                sides[mk].add(label)
        if sides.get(k)!={side} or len(candidates)<4 or not any(set(CLASSES)-{side}==ss for ss in sides.values()): continue
        mass=desc.CalcExactMolWt(m)
        formula=desc.CalcMolFormula(m)
        assert all(desc.CalcMolFormula(bare(s))==formula and abs(desc.CalcExactMolWt(bare(s))-mass)<1e-6 for s in candidates.values())
        opposites=[mk for mk,v in sides.items() if mk!=k and side not in v]
        scaf=MurckoScaffold.MurckoScaffoldSmiles(mol=bare(core)) or "(acyclic)"
        prospects.append(dict(key=k,side=side,core=core,scaffold=scaf,opposites=opposites,formula=formula,mass=mass,candidates=candidates))
        seen_cores.add(core)
        counts[side]+=1
        break
    if min(counts.values(),default=0)>=128 and len(counts)==2: break
print("structural prospects",dict(counts),flush=True)


def get_spectra(masses):
    aliases={r["smiles"]:k for k in masses for r in bykey[k]}
    return fetch(aliases,masses)


qm=get_spectra({r["key"]:r["mass"] for r in prospects})
selected={s:[] for s in CLASSES}
selected_groups=set()
for r in prospects:
    k,side=r["key"],r["side"]
    if k in qm and k not in selected_groups and len(selected[side])<32:
        selected_groups.update(alias_closure([k]))
        selected[side].append(r)
n=min(map(len,selected.values()))
if not n: raise RuntimeError("One oxidation class has no usable queries")
panel=[r for s in CLASSES for r in selected[s][:n]]
blocks={}
answers={}
queries={}
for r in panel:
    block=digest("R73-catalog"+r["core"])[:16]
    qid=digest("R73-blind"+r["core"]+r["key"])[:18]
    blocks[block]={i:r[i] for i in ["candidates","formula","mass"]}
    answers[qid]={i:r[i] for i in ["key","side","opposites","scaffold","core"]}
    queries[qid]=dict(block=block,spectra=pick_query(qm[r["key"]]))
put(RUN/"catalog.json",blocks)
put(RUN/"answers.json",answers)
put(RUN/"queries.json",dict(sorted(queries.items())))
print("frozen query roster",n,"per class",flush=True)
blocked=alias_closure({k for b in blocks.values() for k in b["candidates"]}|old)

generator=fg.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
library=[]
seen_groups=set()
for k,rr in sorted(bykey.items()):
    if k in blocked or k in seen_groups: continue
    good=[r for r in rr if r["n_pos"] and 75<=r["mono_mass"]<=850 and r["n_heavy"]<=65 and "N" in r["smiles"] and "." not in r["smiles"]]
    if not good: continue
    r=good[0];m=bare(r["smiles"])
    if m is None or not (m.HasSubstructMatch(TERTIARY) or m.HasSubstructMatch(OXIDE)): continue
    library.append((k,desc.CalcExactMolWt(m),generator.GetFingerprint(m),r["smiles"]))
    seen_groups.update(alias_closure([k]))
print("admissible indexed amines",len(library),flush=True)
lib_masses=np.array([row[1] for row in library])
neighbors={}
target=set()
for block,b in blocks.items():
    dd=np.abs(lib_masses-b["mass"])
    ids=np.flatnonzero((dd>=2.)&(dd<=100.))
    fps=[library[i][2] for i in ids]
    keys=sorted(b["candidates"],key=lambda k:digest("R73-order"+k))
    T=np.array([DataStructs.BulkTanimotoSimilarity(generator.GetFingerprint(bare(b["candidates"][k])),fps) for k in keys])
    valid=np.flatnonzero((T.min(axis=0)>=.30)&(T.max(axis=0)>=.50))
    ranks=[sorted(valid,key=lambda j:(-T[i,j],library[ids[j]][0]))[:64] for i in range(len(keys))]
    chosen={}
    for layer in zip(*ranks):
        for j in layer:
            if len(chosen)<64: chosen.setdefault(j,None)
    refs=[]
    for j in chosen:
        k=library[ids[j]][0]
        refs.append(dict(key=k,tanimoto={c:float(T[i,j]) for i,c in enumerate(keys)}))
        target.add(k)
    neighbors[block]=refs
meta={k:dict(smiles=s,mass=m) for k,m,_,s in library if k in target}
put(RUN/"neighbors.json",neighbors)
assert not target&blocked
donors=get_spectra({k:v["mass"] for k,v in meta.items()})
put(RUN/"donors.json",donors)
put(RUN/"donor_structures.json",meta)
inputs=[HERE/x for x in ["PROTOCOL.txt","shared.py","spectra.py","prepare.py","rank_analogs.py","evaluate.py"]]
inputs += [PREV/"chem.py",PREV/"common.py",ROOT/"tools/metric_key.py",index_path,lookup_path]
inputs += [RUN/x for x in ["catalog.json","queries.json","answers.json","neighbors.json","donors.json","donor_structures.json"]]
put(RUN/"freeze.json",dict(utc=utc(),sha256={str(x.relative_to(ROOT)):sha(x) for x in inputs},
                           old_excluded=len(old),indexed_amine_identities=len(library),n_per_class=n,
                           query_reference_alias_overlap=len(target&blocked),training_file_bytes=TRAIN.stat().st_size))
print("frozen",len(queries),"queries;",len(donors),"spectrally available potential references",flush=True)
