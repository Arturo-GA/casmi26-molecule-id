import ast,hashlib,json,pathlib
R=pathlib.Path(__file__).parent
inventories={p.stem:json.loads(p.read_text(encoding='utf-8-sig')) for p in (R/'inventories').glob('*.json')}
out={'method':'Static inspection only; no model execution or weight deserialization','datasets':{},'manifest_checks':{}}
for ds,files in inventories.items():
    out['datasets'][ds]={'files':len(files),'bytes':sum(f['size'] for f in files)}
out['rdkit_2025_cp313_matches']=[(ds,f['name']) for ds,fs in inventories.items() for f in fs if 'rdkit-2025.3.6-cp313' in f['name']]
for ds in ['ahmedberatozer__casmi26-v4b-models','ahmedberatozer__casmi26-iceberg','ahmedberatozer__casmi26-glacier']:
    root=R/'external'/ds; man=json.loads((root/'MANIFEST.json').read_text())
    names={f['name'] for f in inventories[ds]}; absent=[];verified=[];mismatch=[];unread=[]
    for name,value in man['files'].items():
        if name not in names:absent.append(name)
        p=root/name
        if p.exists():
            expected=value if isinstance(value,str) else value['sha256']
            (verified if hashlib.sha256(p.read_bytes()).hexdigest()==expected else mismatch).append(name)
        else:unread.append(name)
    out['manifest_checks'][ds]=dict(absent_from_inventory=absent,hash_verified=verified,hash_mismatch=mismatch,not_downloaded=unread)
nb=json.loads((R/'casmi26-b416.ipynb').read_text(encoding='utf-8'))
embedded=R/'embedded';embedded.mkdir(exist_ok=True)
for cell in nb['cells']:
    if cell['cell_type']!='code':continue
    src=''.join(cell['source'])
    try:tree=ast.parse(src)
    except SyntaxError:continue
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in ['ENG_FILES','CORE','RUNNER','V17_PATCH']:
                    value=ast.literal_eval(node.value)
                    if isinstance(value,dict):
                        for name,code in value.items():(embedded/pathlib.Path(name).name).write_text(code,encoding='utf-8')
                    else:(embedded/(target.id+'.py')).write_text(value,encoding='utf-8')
out['total_input_gib']=sum(x['bytes'] for x in out['datasets'].values())/2**30
(R/'static_verification.json').write_text(json.dumps(out,indent=2))
print('Input GiB',out['total_input_gib'],'missing cp313 matches',out['rdkit_2025_cp313_matches'])
for ds,v in out['manifest_checks'].items():print(ds,'verified',len(v['hash_verified']),'mismatch',v['hash_mismatch'],'absent',v['absent_from_inventory'])
