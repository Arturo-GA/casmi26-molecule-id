"""Exact local RDKit replay of independent public-source fixtures."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import sys,ast,typing,gzip,json,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/r49_tims_public_reliability'))
from r49_common import read,save,sha,utc,loadz,disk
import numpy as np
from rdkit import Chem,rdBase,RDLogger
from rdkit.Chem import rdMolDescriptors,rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')

def main():
    t=time.monotonic();assert not (HERE/'RESULTS.json').exists(),'Do not repeat completed fixture evaluation'
    out=HERE/'output';remote=read(out/'FIXTURE_COMPLETE.json')
    for p,v in remote['files'].items():assert sha(out/p)==v['sha256'],p
    assert read(out/'SOURCE_VERIFY_COMPLETE.json')['expected']==read(HERE/'EXPECTED.json')
    for p,h in read(HERE/'PREPARED.json')['files'].items():assert sha(ROOT/p)==h,p
    chem=ROOT/'experiments/r56_public_fingerprint_contract/sources/chem.py'
    save(HERE/'LOCAL_EVALUATION_FREEZE.json',dict(utc=utc(),rdkit=rdBase.rdkitVersion,numpy=np.__version__,files={
        str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [HERE/'evaluate.py',chem,out/'FIXTURE_COMPLETE.json',out/'fingerprint_fixture.npz',out/'fixture_structures.jsonl.gz']},labels_read=False))
    assert rdBase.rdkitVersion=='2026.03.3'
    source=ast.parse(chem.read_text(encoding='utf8'));nodes=[]
    for node in source.body:
        if isinstance(node,ast.FunctionDef) and node.name in {'_rdkit','_fp_gens','raw_fingerprint'}:nodes.append(node)
        if isinstance(node,ast.Assign) and any(isinstance(a,ast.Name) and a.id in {'_rd','FP_BLOCKS','FP_RAW_BITS'} for a in node.targets):nodes.append(node)
    ns={'np':np,'Optional':typing.Optional};exec(compile(ast.Module(body=nodes,type_ignores=[]),'public_fingerprint_only','exec'),ns)
    z=loadz(out/'fingerprint_fixture.npz');bits=z['fp_bits'];stored=np.unpackbits(z['packed'],axis=1,count=len(bits),bitorder='big')
    with gzip.open(out/'fixture_structures.jsonl.gz','rt',encoding='utf8') as f:records=[json.loads(line) for line in f]
    assert len(records)==remote['samples']==len(z['source_rows'])
    assert np.array_equal(bits,np.load(ROOT/'experiments/r56_public_fingerprint_contract/sources/fp_bits.npy',allow_pickle=False))
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=4096,includeChirality=False)
    available=np.flatnonzero(bits<4096);differences=[];own_differences=[];formula_differences=[];status_mismatch=[]
    for i,rec in enumerate(records):
        assert rec['source_row']==int(z['source_rows'][i])
        raw=ns['raw_fingerprint'](rec['smiles']);m=Chem.MolFromSmiles(rec['smiles']);expected_valid=bool(raw is not None and m is not None)
        if expected_valid!=(z['status'][i]==0):status_mismatch.append(rec['source_row'])
        if not expected_valid:continue
        changed=np.flatnonzero(raw[bits]!=stored[i])
        if len(changed):differences.append(dict(source_row=rec['source_row'],count=len(changed),first_positions=changed[:12].tolist()))
        if rdMolDescriptors.CalcMolFormula(m)!=bytes(z['formulas'][i]).decode('ascii').rstrip('\x00'):formula_differences.append(rec['source_row'])
        Chem.RemoveStereochemistry(m);own=gen.GetFingerprintAsNumPy(m)
        if not np.array_equal(own[bits[available]],stored[i,available]):own_differences.append(rec['source_row'])
    passed=bool(not differences and not own_differences and not status_mismatch and not formula_differences)
    result=dict(status='STORED_SUBSET_EXACT_FOR_COARSE_RETRIEVAL' if passed else 'STORED_FINGERPRINT_CONTRACT_FAILED',utc=utc(),seconds=time.monotonic()-t,
        samples=len(records),storage_parts=remote['storage_parts'],full_container_hashes_verified=len(read(out/'SOURCE_VERIFY_COMPLETE.json')['containers']),
        public_selected_bits=len(bits),own_available_bits=len(available),own_missing_bits=4096-len(available),
        different_public_vectors=differences,different_own_available_vectors=own_differences,formula_mismatches=formula_differences,status_mismatches=status_mismatch,
        full_model_direct_replacement_allowed=False,coarse_stage_contract_passed=passed,labels_read=False,gpu_used=False,new_submission=False)
    save(HERE/'RESULTS.json',result)
    save(HERE/'COMPLETED_REVIEW.json',dict(status='PASS' if passed else 'CONTRACT_MISMATCH_REVIEW_NEEDED',utc=utc(),results_sha256=sha(HERE/'RESULTS.json'),
        sample_source_sha256=sha(out/'fingerprint_fixture.npz'),full_morgan_generator_used_independently=True,free_disk_gib=disk(),model_accuracy_claimed=False))
    save(HERE/'state.json',dict(experiment='R57',stage='COMPLETE_AUDITED_TECHNICAL' if passed else 'COMPLETE_TECHNICAL_GATE_FAILED',active_process=False,remote_status='COMPLETE',
        kernel_ref='jarturo/casmi26-r57-stored-fingerprint-contract',version=1,updated_utc=utc(),scientific_status=result['status']))
    p=ROOT/'experiments/research_cycle_20261104.json';c=read(p)
    c.update(active_process=False,updated_utc=utc(),next_action='R58_QUERY_ONLY_TWO_STAGE_PUBCHEM_RETRIEVAL_PILOT' if passed else 'INVESTIGATE_STORED_FINGERPRINT_CONTRACT_WITHOUT_SCORING')
    for x in c['experiments']:
        if x['id']=='R57':x.update(stage='COMPLETE_AUDITED_TECHNICAL' if passed else 'COMPLETE_TECHNICAL_GATE_FAILED',scientific_status=result['status'])
    save(p,c)
    with (ROOT/'experiments/STATUS.txt').open('a',encoding='utf8') as f:f.write('\n\n'+utc()+' R57 '+result['status']+';'+str(len(records))+'independentsourcefixtures/'+str(remote['storage_parts'])+'storageparts,fullcontainerhashesverified. Direct4096replacementstillINVALID;onlycoarse1464subsetcanbesupported. Nolabels/GPU/submission. Next '+c['next_action']+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
