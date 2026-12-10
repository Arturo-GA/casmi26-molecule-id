"""EXP98: one blind panel = 357 (rypar, ciead, myco, mfsa, mycoext) + 250 Enveda NP, for a single local replay
of the 0.531 stack + Iter17 cell + our layers. Train = NP-free copy (exp92) so the NP queries stay blind."""
import hashlib, json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'exp98/in607/blind'
SRC = [ROOT / 'exp03/panel/blind', ROOT / 'exp03/panel/ciead/blind', ROOT / 'exp07/myco_panel/blind',
       ROOT / 'exp83/replay/upload', ROOT / 'exp92/np_input/blind']
cols = pd.read_parquet(ROOT / 'exp92/np_input/comp/test.parquet').columns.tolist()
parts = []
for d in SRC:
    p = pd.read_parquet(d / 'casmi_blind_panel.parquet')
    assert p.columns.tolist() == cols, (d, p.columns.tolist())
    print(d.relative_to(ROOT), p.molecule_id.nunique(), len(p))
    parts.append(p)
P = pd.concat(parts, ignore_index=True)
assert P.spectrum_id.is_unique, 'spectrum ids collide'
assert P.groupby('molecule_id').ngroups == sum(x.molecule_id.nunique() for x in parts), 'molecule ids collide'
OUT.mkdir(parents=True, exist_ok=True)
f = OUT / 'casmi_blind_panel.parquet'
P.to_parquet(f, index=False)
man = dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(), spectra=len(P), molecules=int(P.molecule_id.nunique()))
(OUT / 'blind_manifest.json').write_text(json.dumps(man))
print(man)
