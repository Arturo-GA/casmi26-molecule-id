"""Download small public source files only; never import/execute downloaded code."""
import hashlib, json
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

root = Path(__file__).resolve().parent
manifest = json.loads((root/'source_manifest/MANIFEST.json').read_text())
wanted = [
 'casmi26-v3-models/code/casmi/engine.py',
 'casmi26-v3-models/code/casmi/derive.py',
 'casmi26-v3-models/code/casmi/chem.py',
 'casmi26-v3-models/code/casmi/frag.py',
 'casmi26-v3-models/code/casmi/pool.py',
 'casmi26-v3-models/code/casmi/library.py',
 'casmi26-v4b-models/MANIFEST.json',
 'casmi26-v4b-models/code/fe_v4/v1engine.py',
 'casmi26-v4b-models/code/fe_v4/hooks_v1.py',
 'casmi26-v4b-models/code/fe_v4/derive6.py',
 'casmi26-v4b-models/code/fe_v4/fams/derivation.py',
 'casmi26-v4b-models/code/fe_v4/fams/analog_struct.py',
 'casmi26-v4b-models/code/fe_v4/fams/frag2.py',
]
pins = {v['path']:v for v in manifest['files'].values()}
api=KaggleApi();api.authenticate()
records=[]
for source in wanted:
    pin=pins[source]
    assert pin['bytes']<150000 and Path(source).suffix in ('.py','.json')
    dest=root/'public_source'/source
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        api.dataset_download_file(manifest['dataset'],source,path=str(dest.parent),quiet=True)
    digest=hashlib.sha256(dest.read_bytes()).hexdigest()
    assert digest==pin['sha256'],source
    records.append(dict(source=source,local=str(dest.relative_to(root)),sha256=digest,bytes=dest.stat().st_size))
    print(source, dest.stat().st_size, digest[:12],flush=True)
(root/'STATIC_SOURCE_PINS.json').write_text(json.dumps(dict(dataset=manifest['dataset'],executed=False,files=records),indent=2))
