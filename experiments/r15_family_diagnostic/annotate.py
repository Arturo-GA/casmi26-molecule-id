"""Post-hoc molecular-family audit of frozen R13 outputs; never feeds inference."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import collections,ctypes,hashlib,io,json,sys,time
from pathlib import Path
import numpy as np
import pyarrow as pa
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from tools.metric_key import metric_key
FIELDS=('NPC_PATHWAYS','NPC_SUPERCLASSES','CHEMONT_SUPERCLASS','CHEMONT_CLASS')
def main():
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)
    pa.set_cpu_count(1);RDLogger.DisableLog('rdApp.*');start=time.monotonic()
    r6=ROOT/'experiments/r6_multiview_transfer_gpu/upload';r13=ROOT/'experiments/r13_molecular_families_local_gpu/results'
    molecules=json.loads((r6/'molecules.json').read_text());rows=json.loads((r13/'evaluation_rows.json').read_text())
    # All top-1 predictions and true keys are needed only for error analysis, never ranking.
    with np.load(r13/'ranking_layout.npz') as z:layout={k:z[k] for k in z.files}
    lookup={int(q):i for i,q in enumerate(layout['qids'])};preds=[];ranks=[];qids=None
    for seed in (8601,8602,8603):
        with np.load(r13/f'evaluation_{seed}.npz') as z:
            if qids is None:qids=z['qids']
            assert np.array_equal(qids,z['qids']);ranks.append(z['families_ranks'])
            flat_scores=z['families_scores'];offsets=z['offsets']
            ids=[]
            for i,q in enumerate(qids):
                lo,hi=offsets[i:i+2];pos=int(np.argmax(flat_scores[lo:hi]))
                j=lookup[int(q)];ids.append(int(layout['cids'][layout['offsets'][j]+pos]))
            preds.append(ids)
    target={r['key'] for r in rows}|{molecules[i]['key'] for ids in preds for i in ids}
    known={r['smiles']:r['key'] for r in molecules};target_smiles={r['key']:r['smiles'] for r in molecules if r['key'] in target}
    for r in json.loads((ROOT/'experiments/r13_molecular_families_local_gpu/input_external/identities.json').read_text()):known[r['smiles']]=r['key']
    target_formulas={r['formula'] for r in molecules if r['key'] in target}
    source=next((ROOT/'experiments/r10_r8_confirmation_0479_gpu/cache').glob('*.mgf.zst'))
    with source.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='aee5a595960ef1284fe9977b6560a1ff771c07bb28c4a8e2e2ef47020b35724e'
    memo={};annot={};conflicts=set();counts=collections.Counter()
    with io.TextIOWrapper(pa.CompressedInputStream(pa.OSFile(str(source),'rb'),'zstd'),encoding='utf-8') as stream:
        m={}
        for line in stream:
            line=line.strip()
            if line=='BEGIN IONS':m={}
            elif '=' in line:
                k,v=line.split('=',1);m[k]=v
            elif line=='END IONS':
                counts['records']+=1
                if counts['records']%50000==0:print('Records',counts['records'],'annotations',len(annot),'seconds',round(time.monotonic()-start,1),flush=True)
                if 'NIST' in '|'.join(m.values()).upper():counts['excluded_nist_records']+=1;continue
                smi=m.get('SMILES','')
                if smi not in memo:
                    key=known.get(smi)
                    if key is None:
                        mol=Chem.MolFromSmiles(smi)
                        if mol is not None:
                            Chem.RemoveStereochemistry(mol);key=known.get(Chem.MolToSmiles(mol))
                            # Canonical tautomer identity cannot change molecular formula.
                            # Avoid expensive identity calculation for impossible target matches.
                            if key is None and rdMolDescriptors.CalcMolFormula(mol) in target_formulas:key=metric_key(smi)
                    memo[smi]=key
                key=memo[smi]
                if key not in target:continue
                value={f:sorted(set(v.strip() for v in m.get(f,'').split('|') if v.strip() and v.strip().lower() not in ('none','nan','n/a','unknown'))) for f in FIELDS}
                if not any(value.values()):continue
                if key in annot and annot[key]!=value:conflicts.add(key)
                else:annot[key]=value
    for key in conflicts:annot.pop(key,None)
    # Store labels separate from the frozen prediction records.
    (HERE/'reference_annotations.json').write_text(json.dumps(annot,indent=2),encoding='utf-8')
    diagnostics=[]
    for i,r in enumerate(rows):
        p=[molecules[ids[i]] for ids in preds]
        diagnostics.append(dict(key=r['key'],smiles=target_smiles[r['key']],formula=r['formula'],scaffold=r['scaffold'],source=r['source'],
            ranks=[int(v[i]) for v in ranks],predictions=[dict(key=m['key'],smiles=m['smiles'],formula=m['formula'],scaffold=m['scaffold']) for m in p],
            candidate_count=int(layout['offsets'][lookup[int(qids[i])]+1]-layout['offsets'][lookup[int(qids[i])]])))
    (HERE/'molecular_results.json').write_text(json.dumps(diagnostics,indent=2),encoding='utf-8')
    support={f:dict(collections.Counter(v for r in rows for v in annot.get(r['key'],{}).get(f,[]))) for f in FIELDS}
    report=dict(status='COMPLETE',counts=dict(counts),annotated_true_molecules=sum(r['key'] in annot for r in rows),
        total_queries=len(rows),annotated_targets=len(annot),conflicting_targets=len(conflicts),family_support=support,
        seconds=time.monotonic()-start,training=False,inference=False,source='Zenodo20042904; computational NPC/ChemOnt annotations',
        labels_used_only_after_predictions_frozen=True)
    (HERE/'annotation_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
