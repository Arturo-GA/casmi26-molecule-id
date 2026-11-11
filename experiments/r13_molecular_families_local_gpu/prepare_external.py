"""External family supervision with held-out identity/formula/scaffold exclusion."""
from prepare import *
import importlib.util,sys,re
import pyarrow.parquet as pq
from rdkit.Chem import rdMolDescriptors,rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
sys.path.insert(0,str(ROOT));from tools.metric_key import metric_key
OUT=HERE/'input_external';OUT.mkdir(exist_ok=True)
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
utility_path=ROOT/'experiments/r10_r8_confirmation_0479_gpu/prepare_panel.py'
utility=module('r10_parse_utilities',utility_path)
ADDUCTS={'[M+H]+':1.007276466621,'[M-H]-':-1.007276466621,'[M+Na]+':22.989218,'[M+NH4]+':18.033823}
def save(n,v):(OUT/n).write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')
def prop(s,known):
    mol=Chem.MolFromSmiles(s)
    if mol is None or len(Chem.GetMolFrags(mol))!=1 or Chem.GetFormalCharge(mol)!=0:return None
    if not 8<=mol.GetNumHeavyAtoms()<=55 or mol.GetNumBonds()>65:return None
    mass=rdMolDescriptors.CalcExactMolWt(mol)
    if not 150<=mass<=750:return None
    Chem.RemoveStereochemistry(mol);smi=Chem.MolToSmiles(mol)
    key=known.get(s) or known.get(smi) or metric_key(smi)
    if not key:return None
    return dict(key=key,smiles=smi,formula=rdMolDescriptors.CalcMolFormula(mol),scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or 'ACYCLIC')
def main():
    assert not (OUT/'manifest.json').exists(),'Frozen inputs already exist'
    source=next((ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache').glob('*.mgf.zst'))
    assert sha(source)=='aee5a595960ef1284fe9977b6560a1ff771c07bb28c4a8e2e2ef47020b35724e'
    meta=json.loads((source.parent/'zenodo_metadata.json').read_text());assert meta['metadata']['license']['id']=='cc-by-4.0'
    r6=ROOT/'experiments/r6_multiview_transfer_gpu/upload';panel=json.loads((r6/'panel.json').read_text())
    held=[r for r in panel if r['split']!='train']
    # Read only identity/formula/scaffold fields to EXCLUDE the complete R10 panel.
    # R10 scores, spectra, calibration choices and results are never accessed.
    exclusion_path=ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/labels.json'
    r10=json.loads(exclusion_path.read_text());excluded={f:{r[f] for r in held+r10} for f in ('key','formula','scaffold')}
    save('exclusion_manifest.json',dict(purpose='Exclusion only; no R10 targets enter training/inference',R6_heldout=len(held),R10_all=len(r10),
        source_sha256={str(r6/'panel.json'):sha(r6/'panel.json'),str(exclusion_path):sha(exclusion_path)},counts={f:len(v) for f,v in excluded.items()}))
    known_frame=pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',columns=['normalized_smiles','metric_key'],use_threads=False).to_pandas()
    known=dict(zip(known_frame.normalized_smiles,known_frame.metric_key));del known_frame
    for m in json.loads((r6/'molecules.json').read_text()):known[m['smiles']]=m['key']
    memo={};groups={};conflicts=set();count=collections.Counter()
    for ix,(m,peaks) in enumerate(utility.records(source)):
        count['records']+=1
        if 'NIST' in '|'.join(m.values()).upper():count['excluded_nist_metadata']+=1;continue
        smi=m.get('SMILES','')
        if smi not in memo:
            pr=prop(smi,known)
            if pr is not None:
                for f,values in excluded.items():
                    if pr[f] in values:count['excluded_'+f+'_structures']+=1;pr=None;break
            memo[smi]=pr
            if len(memo)%3000==0:log(f'unique={len(memo)} eligible_with_spectra={len(groups)} records={ix+1}')
        pr=memo[smi]
        if pr is None:continue
        an=labels(m)
        if not any(an.values()):continue
        ad,_=utility.adduct(m)
        if ad is None:count['no_supported_adduct_spectra']+=1;continue
        try:prec=float(m['PEPMASS'].split()[0])
        except (KeyError,ValueError):continue
        if not np.isfinite(prec) or not 100<prec<1200:continue
        xy=np.asarray(peaks,float)
        if xy.ndim!=2 or len(xy)<5:continue
        ok=np.isfinite(xy).all(1)&(xy[:,0]>10)&(xy[:,0]<prec-1.5)&(xy[:,1]>0);xy=xy[ok]
        if len(xy)<5:continue
        raw=m.get('COLLISIONENERGY',m.get('COLLISION_ENERGY',''));ce=0.;ce_known=0.
        if re.fullmatch(r'\s*\d+(?:\.\d+)?\s*eV\s*',raw,re.I):ce=float(re.search(r'\d+(?:\.\d+)?',raw).group());ce_known=float(0<=ce<=200)
        sid=m.get('SPLASH',str(ix));rec=dict(adduct=ad,prec=prec,xy=xy,ce=ce if ce_known else 0.,ce_known=ce_known,
            priority=(-len(xy),h(sid)),source=m.get('SOURCE_DATASET','UNKNOWN'))
        k=pr['key']
        if k not in groups:groups[k]=dict(prop=pr,annotations=an,records=[])
        elif groups[k]['annotations']!=an:conflicts.add(k);continue
        records=groups[k]['records'];records.append(rec)
        # Keep eight bounded candidates, allowing both adduct and energy diversity.
        records.sort(key=lambda x:x['priority']);selected=[]
        while records and len(selected)<8:
            best=max(range(len(records)),key=lambda i:(int(all(records[i]['adduct']!=z['adduct'] for z in selected)),
                min((abs(records[i]['ce']-z['ce']) for z in selected),default=0),-i))
            selected.append(records.pop(best))
        groups[k]['records']=selected
    for k in conflicts:groups.pop(k,None)
    keys=sorted(groups,key=h)[:12000];rows=[groups[k] for k in keys]
    assert len(rows)>=2000,('Insufficient external families',len(rows))
    # Group split by connected scaffold/formula components, established before predictions.
    parent=list(range(len(rows)));seen={}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for field in ('scaffold','formula'):
            v=(field,r['prop'][field])
            if v in seen:parent[root(i)]=root(seen[v])
            else:seen[v]=i
    component=collections.defaultdict(list)
    for i in range(len(rows)):component[root(i)].append(i)
    split=np.zeros(len(rows),np.int64)
    for ids in component.values():
        split[ids]=int(int(h('split:'+min(keys[i] for i in ids))[:8],16)%5==0)
    fit=np.flatnonzero(split==0);val=np.flatnonzero(split==1);vocab=[];group_ids=[];support=[]
    for group,f in enumerate(FIELDS):
        c=collections.Counter(x for i in fit for x in rows[i]['annotations'][f])
        for label in sorted(k for k,v in c.items() if v>=20 and len(fit)-v>=20):
            vocab.append(f+'::'+label);group_ids.append(group);support.append(c[label])
    assert len(fit)>=1500 and len(val)>=200 and len(vocab)>=20,(len(fit),len(val),len(vocab))
    n=len(rows);y=np.zeros((n,len(vocab)),np.float32);mask=np.zeros_like(y)
    spectra=np.zeros((n,4,128,6),np.float32);metadata=np.zeros((n,4,11),np.float32);valid=np.zeros((n,4),bool)
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);fps=[];identities=[]
    for i,r in enumerate(rows):
        for j,name in enumerate(vocab):
            f,label=name.split('::',1)
            if r['annotations'][f]:mask[i,j]=1.;y[i,j]=float(label in r['annotations'][f])
        mol=Chem.MolFromSmiles(r['prop']['smiles']);fps.append(np.packbits(generator.GetFingerprintAsNumPy(mol)))
        identities.append(dict(**r['prop'],split='family_validation' if split[i] else 'family_train',sources=sorted({v['source'] for v in r['records']})))
        for j,v in enumerate(r['records'][:4]):
            xy=v['xy'];x=xy[:,0];inten=xy[:,1];pr=v['prec'];nm=pr-ADDUCTS[v['adduct']]
            order=np.argsort(-inten,kind='stable')[:128];order=order[np.argsort(x[order])];x=x[order];inten=inten[order]/inten[order].max();npeak=len(x)
            spectra[i,j,:npeak]=np.stack([x/1000,x/pr,np.sqrt(inten),np.log1p(100*inten)/np.log(101),(pr-x)/1000,x/nm],axis=1)
            metadata[i,j,:7]=[pr/1000,nm/1000,v['ce']/100,v['ce_known'],0.,0.,np.log1p(npeak)/5]
            metadata[i,j,7+list(ADDUCTS).index(v['adduct'])]=1;valid[i,j]=True
    for f in excluded:
        assert not {r['prop'][f] for r in rows}&excluded[f],f
        assert not {rows[i]['prop'][f] for i in fit}&{rows[i]['prop'][f] for i in val},f
    assert valid.any(1).all() and np.isfinite(spectra).all()
    np.savez_compressed(OUT/'arrays.npz',spectra=spectra,metadata=metadata,view_valid=valid,fp_bits=np.stack(fps),y=y,mask=mask,fit=fit,validation=val,group_ids=np.array(group_ids,np.int64))
    save('vocabulary.json',dict(labels=vocab,group_ids=group_ids,support_in_family_train=support));save('identities.json',identities)
    report=dict(experiment='R13-MOLECULAR-FAMILIES',status='FROZEN',counts=dict(count),source_unique_smiles=len(memo),eligible_identities=len(groups),
        selected_identities=len(rows),family_train=len(fit),family_validation=len(val),labels=len(vocab),labels_per_level={f:sum(x.startswith(f+'::') for x in vocab) for f in FIELDS},
        connected_groups=len(component),conflicting_labels_excluded=len(conflicts),source_url='https://zenodo.org/records/20042904',source_sha256=sha(source),license='CC-BY-4.0',creator='Luca Cappelletti',
        R6_R10_identity_formula_scaffold_overlap=0,external_spectra_used=True,annotations='computational, not experimentally curated',
        sampling='first12000 by fixed key hash; no model predictions used',rdkit=rdBase.rdkitVersion,elapsed_seconds=time.monotonic()-START,
        r6_manifest_sha256=sha(r6/'input_manifest.json'),prepare_sha256=sha(__file__),parser_sha256=sha(utility_path),
        files={n:sha(OUT/n) for n in ('arrays.npz','vocabulary.json','identities.json','exclusion_manifest.json')})
    save('manifest.json',report);log('PREPARATION COMPLETE '+json.dumps(report))
if __name__=='__main__':main()
