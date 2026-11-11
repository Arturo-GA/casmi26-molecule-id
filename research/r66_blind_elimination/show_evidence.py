import json,sys
from pathlib import Path
p=Path(__file__).resolve().parent
for c in json.loads((p/'BLIND_DOSSIERS.json').read_text())['cases'][int(sys.argv[1]):int(sys.argv[2])]:
 d=json.loads((p/(c['case_id']+'_evidence.json')).read_text()); print('\nCASE',c['case_id'])
 for s in d['spectra_summary']:print(s['adduct'],s['ce'],s['peaks'][:10])
 for r in d['candidates'][:int(sys.argv[3])]:print(r['candidate_id'],r['formula'],round(r['ppm'],2),round(r['frag_score'],3),r['smiles'])
