"""Nested source regressions, query round trip and exact publication inventory."""
import sys,os,ast,base64,importlib.util,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import pyarrow as pa,pyarrow.parquet as pq

def main():
    started=time.monotonic();up=HERE/'upload';sys.path.insert(0,str(up));manifest=read(up/'launch_manifest.json')
    for name,digest in manifest['files'].items():assert sha(up/name)==digest,name
    public=read(up/'public_0479.ipynb');variables={};modules={}
    for c in public['cells']:
        if c['cell_type']!='code':continue
        for n in ast.parse(''.join(c['source'])).body:
            if isinstance(n,ast.Assign) and len(n.targets)==1:
                target=n.targets[0]
                try:value=ast.literal_eval(n.value)
                except (ValueError,TypeError):continue
                if isinstance(target,ast.Name):variables[target.id]=value
                elif isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id=='MODULES':modules[ast.literal_eval(target.slice)]=value
    frozen=json.loads(base64.b64decode(variables['FROZEN_B64']))
    import public_adapter
    patched=public_adapter.patched_runner(modules['runner.py']);tree=ast.parse(patched);patch_checks=0
    # Execute only text-transform blocks, never public pipeline/module code.
    for cell in [26,28,32]:
        blocks=[n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name)
            and n.test.left.id=='i' and len(n.test.comparators)==1 and isinstance(n.test.comparators[0],ast.Constant) and n.test.comparators[0].value==cell
            and any(isinstance(a,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='code' for t in a.targets) for a in n.body)]
        assert len(blocks)==1;source=''.join(frozen['cells'][cell]['source']);scope=dict(code=source)
        exec(compile(ast.Module(body=blocks[0].body,type_ignores=[]),'<reviewed text patch>','exec'),scope)
        ast.parse(scope['code']);assert scope['code']!=source;patch_checks+=1
        if cell==26:
            assert 'fpnet_fold1.pt' in scope['code'] and 'fpnet_fold0.pt' not in scope['code']
            assert read(up/'checkpoint_pins.json')['fold1'] in scope['code']
            assert "os.environ['CASMI_FPNET_FOLD0'] = FOLD0_PATH" in scope['code']
        if cell==32:assert 'mask_engine2' in scope['code']
    adaptertree=ast.parse((up/'public_adapter.py').read_text(encoding='utf-8'))
    b=[n for n in ast.walk(adaptertree) if isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='i'
        and len(n.test.comparators)==1 and isinstance(n.test.comparators[0],ast.Constant) and n.test.comparators[0].value==11]
    assert len(b)==1;scope=dict(s=''.join(public['cells'][11]['source']),adaptations=[],i=11)
    exec(compile(ast.Module(body=b[0].body,type_ignores=[]),'<reviewed checkpoint argument patch>','exec'),scope)
    ast.parse(scope['s']);assert scope['s'].count("BUNDLE, 'best_validation_model.pt'")==2 and "BUNDLE, 'final_model.pt'" not in scope['s'];patch_checks+=1
    # Regression: changing the expected fold asset token must be rejected, not silently ignored.
    block=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.dump(n.test)=="Compare(left=Name(id='i', ctx=Load()), ops=[Eq()], comparators=[Constant(value=26)])")
    bad=dict(code=''.join(frozen['cells'][26]['source']).replace('fpnet_fold0.pt','unexpected.pt'))
    try:exec(compile(ast.Module(body=block.body,type_ignores=[]),'<negative>','exec'),bad)
    except AssertionError:pass
    else:raise AssertionError('corrupt checkpoint substitution accepted')
    selected=read(HERE/'selection.json')['selected'];assert len(selected)==12 and all(p['fold']==1 for p in selected)
    os.environ['R29_PAYLOAD']=str(up);import mask_references
    truth=[p['smiles'] for p in selected];mask,seen,_=mask_references.blocked_smiles(truth);assert mask.all() and seen==12
    # Similar structural competitors are retained when they have a different metric identity.
    allstructures=read(HERE.parent/'r27_fragment_presence_student/inputs/structures.json');by={s['key']:s['smiles'] for s in allstructures}
    from metric_key import metric_key
    truekeys={metric_key(s) for s in truth};decoys=[by[k] for p in selected for k in p['candidate_keys'] if metric_key(by[k]) not in truekeys]
    assert decoys and not mask_references.blocked_smiles(decoys)[0].any()
    q=pq.read_table(up/'queries.parquet',use_threads=False).to_pylist();indexed={(r['molecule_id'],int(r['collision_energy_ev'][0])):r for r in q}
    r27=HERE.parent/'r27_fragment_presence_student';structures=read(r27/'inputs/structures.json');mid={s['key']:i for i,s in enumerate(structures)};v=read(r27/'inputs/views.json');wanted={}
    for p in selected:
        for r in v:
            if r['molecule']==mid[p['key']]:wanted[r['row_id']]=(p['query_id'],r['energy'])
    train=pq.ParquetFile(ROOT/'data/train.parquet');offset=0;fields=0
    for i in range(train.num_row_groups):
        n=train.metadata.row_group(i).num_rows;ids=[r for r in wanted if offset<=r<offset+n]
        if ids:
            rows=train.read_row_group(i,columns=list(q[0]),use_threads=False).take(pa.array([r-offset for r in ids],type=pa.int64())).to_pylist()
            for rid,row in zip(ids,rows):
                exported=indexed[wanted[rid]]
                for name,value in row.items():
                    if name in ['molecule_id','spectrum_id']:continue
                    assert value==exported[name],(rid,name);fields+=1
        offset+=n
    assert fields==360
    publish=HERE/'publish';publish.mkdir(exist_ok=True)
    names=[*manifest['files'],'launch_manifest.json','dataset-metadata.json']
    assert not [p.name for p in publish.iterdir() if p.name not in names]
    for name in names:shutil.copyfile(up/name,publish/name)
    assert all(p.is_file() for p in publish.iterdir()) and len(list(publish.iterdir()))==len(names)
    assert sorted(p.name for p in (HERE/'launch').iterdir())==['kernel-metadata.json','kernel.py']
    report=dict(status='PASS_BUILD_QUERY_AND_MASK_AUDIT',utc=utc(),seconds=time.monotonic()-started,hashes=len(manifest['files']),nested_patches=patch_checks,
        unexpected_checkpoint_rejected=True,raw_query_fields=fields,query_identities_removed=seen,legitimate_isomer_rows_preserved=len(decoys),publish_files=len(names),
        publication_bytes=sum(p.stat().st_size for p in publish.iterdir()),no_directories_or_answers_in_publish=True,manifest_sha256=sha(up/'launch_manifest.json'),
        kernel_sha256=sha(HERE/'launch/kernel.py'),code_sha256=sha(Path(__file__)),confirmation_read=False)
    save(HERE/'checks/build_audit.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
