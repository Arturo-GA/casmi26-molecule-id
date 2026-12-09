"""Freeze all Exp38 spectral-positive hypotheses with a compatible positive view."""

from collections import Counter
import json
from pathlib import Path

from index import EXP38, HERE, digest, input_snapshot
from census import CATALOGUE, PANELS, PROTON, evidence, product, queries
import pyarrow.parquet as pq
from rdkit import RDLogger


RUN = HERE/'ice'


def main():
    RDLogger.DisableLog('rdApp.*')
    RUN.mkdir(exist_ok=True)
    parent, parts, _ = input_snapshot()
    known = set(pq.read_table(CATALOGUE,columns=['scorer_key'])['scorer_key'].to_pylist())
    panel_receipts = {}
    targets = set()
    for panel, source in PANELS.items():
        input_path = EXP38/f'{panel}_blind.jsonl'
        scans = queries(source/'blind/casmi_blind_panel.parquet')
        out = RUN/f'{panel}_groups.jsonl'
        counts = Counter()
        with out.open('w',encoding='utf-8') as dest:
            for line in input_path.read_bytes().splitlines():
                row = json.loads(line)
                mid = row['molecule_id']
                group = []
                ids = set()
                for core,acyl,old_score,_ in row['paths']:
                    if not old_score:
                        continue
                    left,right = parts['cores'][core],parts['acyls'][acyl]
                    mass = left['mass']+right['mass']
                    supported = [(s.id,evidence(s,right['mass'])) for s in scans[mid] if s.adduct=='[M+H]+'
                                 and abs(s.precursor-PROTON-mass)<=mass*1e-5]
                    views = [(key,round(score,8)) for key,score in supported if score>0]
                    if not views:
                        continue
                    made = product(left['smiles'],right['smiles'])
                    if not made or made[0] in known or abs(mass-made[2]) > 1e-6:
                        continue
                    key,smiles,exact_mass = made
                    ids.add(key)
                    targets.add(smiles)
                    group.append(dict(core=core,acyl=acyl,key=key,smiles=smiles,mass=exact_mass,views=views))
                counts.update(queries=1,positive_queries=bool(ids),identities=len(ids),paths=len(group))
                dest.write(json.dumps(dict(molecule_id=mid,group=group),separators=(',',':'),sort_keys=True)+'\n')
        panel_receipts[panel] = dict(counts,sha256=digest(out))
        print(panel,panel_receipts[panel],flush=True)
    path = RUN/'targets.json'
    path.write_text(json.dumps(sorted(targets),separators=(',',':'))+'\n',encoding='utf-8')
    manifest = dict(panels=panel_receipts,targets=len(targets),target_sha=digest(path),exp38=digest(EXP38/'freeze.json'),
                    parts_sha=parent['parts_sha'],protocol=digest(HERE/'ICE.md'),code=digest(Path(__file__)))
    (RUN/'inputs_freeze.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('Unique structures for ICE',len(targets),flush=True)


if __name__=='__main__':
    main()
