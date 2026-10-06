"""Small exploratory E5 isomer panel, parameters frozen before reading results."""
exec(open(__file__.replace('panel_check.py','check_evidence.py')).read().split('t=time.monotonic()')[0])
from collections import defaultdict
p=R/'experiments/modification_localization_expanded/results'
pairs=json.loads((p/'pair_manifest.json').read_text());spectra=json.loads((p/'spectra.json').read_text())
pools=json.loads((R/'experiments/directed_generation/results/candidates.json').read_text())
out=[]
for r in pairs:
    candidates=pools[r['panel']+':'+r['query']]
    if len(candidates)<2:continue
    s=spectra[str(r['query_row'])]
    inp=dict(mz=s['ms2_mzs'],it=s['ms2_normalized_intensities'],prec=s['precursor_mz'],adduct=r['adduct'])
    scores=[evidence.evidence(c['smiles'],[inp]) for c in candidates]
    if any(v is None for v in scores):continue
    truth=next(i for i,c in enumerate(candidates) if c['key']==r['query'])
    above=sum(v>scores[truth]+1e-10 for v in scores);tie=sum(abs(v-scores[truth])<=1e-10 for v in scores)
    out.append(dict(query=r['query'],panel=r['panel'],split=r['split'],candidates=len(candidates),top1=float(above==0)/tie,uniform_top1=1/len(candidates),scores=scores))
groups=defaultdict(list)
for r in out:groups[r['panel']+'/'+r['split']].append(r)
summary={k:dict(n=len(v),top1=float(np.mean([r['top1'] for r in v])),uniform=float(np.mean([r['uniform_top1'] for r in v]))) for k,v in groups.items()}
(pathlib.Path(__file__).parent/'panel_check.json').write_text(json.dumps(dict(summary=summary,rows=out,limitation='Same tiny E5 panel; oracle formula/analog candidate pools; not V29 validation or independent evidence'),indent=2))
print(summary)
