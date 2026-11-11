"""Compare actual Murcko SMILES; R32 scaffold_group is an integer group label."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import pandas as pd,pyarrow as pa
from rdkit import Chem,RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
pa.set_cpu_count(1);pa.set_io_thread_count(1);RDLogger.DisableLog('rdApp.*')
start=time.monotonic();assert not (HERE/'checks/exposure.json').exists()
labels=read(R10/'upload/labels.json');training=pd.read_parquet(R32/'data/training_identities.parquet',columns=['key','smiles'])
query_scaffolds={v['scaffold'] for v in labels};matched=set();count=0
for i,smiles in enumerate(training.smiles):
    m=Chem.MolFromSmiles(smiles);assert m is not None
    scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=m) or 'ACYCLIC'
    if scaffold in query_scaffolds:matched.add(scaffold);count+=1
    if (i+1)%30000==0:log('SCAFFOLD_EXPOSURE',structures=i+1)
result=dict(status='EXPOSURE_AUDITED',utc=utc(),seconds=time.monotonic()-start,
    training_identity_overlap=len(set(training.key)&{v['key'] for v in labels}),
    query_scaffold_strings=len(query_scaffolds),exact_Murcko_scaffolds_seen=len(matched),
    queries_with_exact_Murcko_scaffold_seen=sum(v['scaffold'] in matched for v in labels),
    training_structures_matching_these_scaffolds=count,
    scope='all permitted R32 training_identities, including fit/development; no reserves',
    caveat='Exact raw Murcko SMILES match, not tautomer-harmonized exhaustive novelty. Acyclic pooled. Unmatched does not prove novelty.',
    correction='R32 scaffold_group contains integer group names; initial exact string comparison with R10 SMILES was not meaningful.')
assert result['training_identity_overlap']==0
save(HERE/'checks/exposure.json',result);log('EXPOSURE_AUDIT_COMPLETE',**result)
