import csv, json, sys, os
from functools import lru_cache
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
TE = rdMolStandardize.TautomerEnumerator()
@lru_cache(None)
def keys(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return ()
    out = set()
    try: out.add(Chem.MolToInchiKey(m)[:14])
    except: pass
    try:
        t = TE.Canonicalize(m); out.add(Chem.MolToInchiKey(t)[:14])
    except: pass
    return tuple(out)
def load(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d[r['molecule_id']] = [s for s in (r['smiles'] or '').split(';') if s.strip()][:25]
    return d
def rr(lst, truth):
    seen = []
    for i, s in enumerate(lst):
        if truth & set(keys(s)): return 1.0/(i+1), i+1
    return 0.0, None
order = ['submission_before_mass_lead','submission_pre_n1c','submission_pre_n1c_dl1','submission_pre_dualsync','submission_pre_apex_extlib','submission_pre_p5tail','submission_pre_fr325','submission_pre_aprior','submission_pre_uniq','submission_pre_npx','submission_pre_npf','submission_pre_e180x','submission_before_vt','submission_before_agree','submission_pre_overlay','submission_pre_e160','submission_pre_strat','submission_pre_c2probe','replay_before_rank1','baseline_submission']
resdir, labpath = sys.argv[1], sys.argv[2]
labs = json.load(open(labpath))
truth = {}
for l in labs:
    k = set([l.get('key'), l.get('truth_metric_key')]) - {None}
    if l.get('smiles'): k |= set(keys(l['smiles']))
    truth[l['molecule_id']] = k
prev = None
rows = []
for st in order:
    p = os.path.join(resdir, st + '.csv')
    if not os.path.exists(p): continue
    sub = load(p)
    ids = [i for i in truth if i in sub]
    per = {i: rr(sub[i], truth[i]) for i in ids}
    mrr = sum(v[0] for v in per.values())/len(truth)
    top1 = sum(1 for v in per.values() if v[1]==1)
    line = f"{st:32s} n={len(ids):3d} MRR={mrr:.4f} top1={top1}"
    if prev:
        common = [i for i in ids if i in prev]
        g = sum(1 for i in common if per[i][1]==1 and prev[i][1]!=1)
        lo = sum(1 for i in common if per[i][1]!=1 and prev[i][1]==1)
        ch = sum(1 for i in common if per[i][0]!=prev[i][0])
        line += f"  vs prev: dMRR={mrr-prevmrr:+.4f} top1 +{g}/-{lo} changed_rr={ch}"
    print(line)
    prev, prevmrr = per, mrr
