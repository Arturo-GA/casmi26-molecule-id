"""Derive R61 library hooks from audited R23 CSR/cache operations, with group masks."""
from pathlib import Path
import ast,hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
CONFIG='''def configuration():
    global _lookup,_blocked,_metric_aliases,_smiles_aliases
    if _lookup is None:
        source=Path(os.environ['R61_PAYLOAD'])
        rows=pq.read_table(source/'reference_identity_lookup.parquet',use_threads=False).to_pylist()
        _lookup={r['normalized_smiles']:r['group_token'] for r in rows}
        spec=json.loads((source/'reference_mask.json').read_text())
        _blocked=set(spec['blocked_group_tokens'])
        _metric_aliases=spec['metric_alias_groups'];_smiles_aliases=spec['explicit_smiles_aliases']
        assert len(_blocked)==spec['group_count'] and spec['query_count']==312
    return _lookup,_blocked

def expected_count():
    return len(configuration()[1])
'''
BLOCK='''def blocked_smiles(values):
    lookup,blocked=configuration();memo={};seen=set();computed=0
    from metric_key import metric_key
    for s in set(map(str,values)):
        tokens=set(_smiles_aliases.get(hashlib.sha256(s.encode()).hexdigest(),[]))
        group=lookup.get(s)
        if group is not None:tokens.add(group)
        else:
            key=metric_key(s);computed+=1
            assert key,'Cannot identify reference; do not silently allow it'
            tokens.update(_metric_aliases.get(hashlib.sha256(key.encode()).hexdigest(),[]))
        found=tokens & blocked
        memo[s]=bool(found);seen.update(found)
    return np.array([memo[str(s)] for s in values],bool),len(seen),computed
'''
def main():
    target=HERE/'mask_references.py';assert not target.exists()
    source=ROOT/'experiments/r23_teacher_student_enveda/mask_references.py'
    text=source.read_text(encoding='utf-8');lines=text.splitlines(keepends=True)
    nodes={n.name:n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
    for name,replacement in sorted([('configuration',CONFIG),('blocked_smiles',BLOCK)],key=lambda x:nodes[x[0]].lineno,reverse=True):
        n=nodes[name];lines[n.lineno-1:n.end_lineno]=[replacement+'\n']
    out=''.join(lines).replace('_lookup=None;_blocked=None','_lookup=None;_blocked=None;_metric_aliases={};_smiles_aliases={}')
    out=out.replace('R23','R61').replace('r23','r61')
    out=out.replace('seen==100','seen==expected_count()').replace('mask.sum()>=100','mask.sum()>=expected_count()')
    compile(out,str(target),'exec');target.write_text(out,encoding='utf-8')
    report=dict(source=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        derived_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),changes=['identity-group closure instead of single metric key','runtime group count','R61 audit paths'])
    (HERE/'MASK_DERIVATION.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report))
if __name__=='__main__':main()
