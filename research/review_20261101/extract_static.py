"""Unpack public notebook text for inspection; never execute downloaded code."""
import ast,base64,hashlib,json,re
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=[]
for path in root.glob('*/*.ipynb'):
    notebook=json.loads(path.read_text(encoding='utf-8'));out=path.parent/'extracted';out.mkdir(exist_ok=True)
    def inspect(source,tag,depth=0):
        if depth>2:return
        try:tree=ast.parse(source)
        except SyntaxError:return
        for i,node in enumerate(ast.walk(tree)):
            if not isinstance(node,(ast.Assign,ast.AnnAssign)):continue
            v=node.value
            if not isinstance(v,ast.Constant) or not isinstance(v.value,str) or len(v.value)<500:continue
            target=ast.unparse(node.targets[0] if isinstance(node,ast.Assign) else node.target)
            label=re.sub('[^A-Za-z0-9_-]','_',target)[:75]
            text=v.value
            if 'B64' in target:
                try:text=base64.b64decode(text,validate=True).decode('utf-8')
                except (ValueError,UnicodeDecodeError):pass
            f=out/f'{tag}_{i}_{label}.txt';f.write_text(text,encoding='utf-8')
            manifest.append(dict(notebook=path.parent.name,file=str(f.relative_to(root)),target=target,sha256=hashlib.sha256(text.encode()).hexdigest(),chars=len(text)))
            inspect(text,tag+'_'+str(i),depth+1)
    for index,cell in enumerate(notebook['cells']):
        source=''.join(cell.get('source',[]));tag=f'cell_{index:02}'
        (out/(tag+'_'+cell['cell_type']+'.txt')).write_text(source,encoding='utf-8')
        if cell['cell_type']=='code':inspect(source,tag)
(root/'static_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('Notebooks',len(list(root.glob('*/*.ipynb'))),'extracted literals',len(manifest))
