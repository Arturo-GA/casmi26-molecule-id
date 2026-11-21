"""Check the V589 adapter against frozen decisions on real catalogue spectra and rank edge cases."""
import numpy as np
import torch

from shared import RESULTS, WORK, read, save, sha
from catalog_trial import candidate_sets
from confirmation import arm_scores, raw_scores, replace, transfer_action, views
from evidence import propose, queries
from run import admitted


def main():
    rng = np.random.default_rng(86017)
    cfg = read(RESULTS/"calibration.json")
    for i in range(600):
        scores = rng.normal(size=int(rng.integers(26,110)))
        base = list(range(25))
        if i%2:
            base[int(rng.integers(1,25))] = len(scores)-1
        outside = [j for j in range(25,len(scores)) if j not in base]
        theta = ("all",-2.,-1.,0.,.5,1.,2.,"off")[i%8]
        synthetic = transfer_action(base,set(range(25)),outside,scores[base+outside],theta)
        assert synthetic == admitted(propose(base,scores), theta)
    assert transfer_action(["a","b"],{"a","b"},["c"],np.array([.1,.1,1.]),0.) == [2,"c"]
    assert replace(["a","b"],[2,"c"]) == ["a","b","c"]
    repeated = list(range(25))
    repeated[22] = repeated[15]
    score = np.zeros(26)
    score[15], score[22], score[-1] = -4., -3., 2.
    assert transfer_action(repeated,set(repeated),[100],score,0.) == [22,100]
    scans = queries(WORK/"fresh_queries.parquet")
    ids = sorted(scans)[:24]
    scans = {q:scans[q] for q in ids}
    energies, masses = views(scans)
    candidates, identify = candidate_sets(masses)
    scored = raw_scores(scans,candidates,energies)
    archived = read(WORK/"fresh_evidence.json")
    sealed = read(WORK/"fresh_actions.json")
    compared = 0
    for q in ids:
        items = candidates[q]
        keys = [identify(s) for s in items]
        assert keys == archived[q]["keys"]
        base = archived[q]["base"]
        outside = [i for i in range(25,len(items)) if i not in base]
        raw = [scored[q][s] for s in items]
        for arm, name in (("inverse","r86"),("two","two")):
            values = arm_scores(raw, [raw[i] for i in base+outside], arm)
            a = transfer_action(base,set(range(25)),outside,values,cfg[arm]["chosen"]["threshold"])
            assert a == sealed[q][name], (q,arm,a,sealed[q][name])
            compared += 1
    save(RESULTS/"transfer_verification.json",dict(real_queries=len(ids), decisions=compared, synthetic_comparisons=600,
         vacancy_and_duplicate_checked=True, model=sha(WORK/"fingerprint.pt"), device=torch.cuda.get_device_name()))
    print(compared, "decisiones reales y 600 listas sintéticas reproducidas", flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    main()
