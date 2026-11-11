"""Check PubChem existence (same connectivity) of candidate SMILES via tools/pubchem.py. Read-only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import pubchem as pc
for line in Path(sys.argv[1]).read_text(encoding='utf-8').splitlines():
    s = line.split(',')[0].strip()
    if not s:
        continue
    try:
        cids = pc.identity_cids(s)
    except Exception as e:
        cids = None; print('ERR', s, e); continue
    props = pc.properties(cids[:5]) if cids else []
    info = '; '.join(f"CID {p['CID']} pat {p.get('PatentCount')} lit {p.get('LiteratureCount')} {str(p.get('Title'))[:50]}" for p in props)
    print(f"{len(cids or [])} CID  {s}  {info}")
