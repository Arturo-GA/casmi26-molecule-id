"""Fail before expensive inference when actual R67B Engine1 weights changed."""
import hashlib,json
from pathlib import Path
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify_weights(payload):
    pins=json.loads((Path(payload)/'engine1_weight_pins.json').read_text())
    checked={}
    for old,digest in pins['models'].items():
        p=Path(old)
        if not p.exists():
            hits=[x for x in Path('/kaggle/input').rglob(p.name) if sha(x)==digest]
            assert len(hits)==1,'Missing pinned Engine1 model '+p.name;p=hits[0]
        assert sha(p)==digest,p.name
        checked[str(p)]=digest
    return checked
