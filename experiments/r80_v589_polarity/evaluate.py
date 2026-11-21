"""Score the locked V589 output, including correct predictions that might be displaced."""
import json
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from prepare import CACHE, HERE, ROOT, save_json, sha

sys.path.insert(0, str(ROOT/"tools"))
from metric_key import metric_key


@lru_cache(maxsize=None)
def identity(smiles):
    return metric_key(smiles)


@lru_cache(maxsize=None)
def formula(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(molecule) if molecule is not None else None


def rank_info(smiles_string, target, paired):
    candidates = [s.strip() for s in smiles_string.split(";") if s.strip()]
    assert 1 <= len(candidates) <= 25
    keys = list(map(identity, candidates))
    correct = next((r for r,k in enumerate(keys, 1) if k == target), 0)
    lead_formula = formula(candidates[0])
    rivals = [r for r,s in enumerate(candidates[1:5], 2)
              if lead_formula is not None and formula(s) == lead_formula and keys[r-1] and keys[r-1] != keys[0]]
    can_promote = bool(paired and correct > 1 and any(keys[r-1] == target for r in rivals))
    rr = (1/correct) if correct else 0.
    return dict(rank=correct, rr=rr, leader_formula=lead_formula, same_formula_rivals=len(rivals),
                eligible_correction=bool(paired and rivals), can_promote=can_promote,
                max_gain=(1.-rr if can_promote else 0.))


def summarize(frame):
    rank = frame["rank"]
    return dict(n=len(frame), pairs=int(frame.pair.sum()), mrr25=float(frame.rr.mean()),
                rank1=int(rank.eq(1).sum()), rank2_5=int(rank.between(2,5).sum()),
                rank6_25=int(rank.between(6,25).sum()), absent25=int(rank.eq(0).sum()),
                with_action=int(frame.eligible_correction.sum()), promotable=int(frame.can_promote.sum()),
                possible_top1_losses=int((frame.eligible_correction & rank.eq(1)).sum()),
                max_gain=float(frame.max_gain.mean()))


def evaluate(base_path, lock_path):
    assert rdBase.rdkitVersion == "2026.03.3"
    panel = json.loads((HERE/"panel.json").read_bytes())
    build = json.loads((HERE/"build.json").read_bytes())
    lock = json.loads(lock_path.read_bytes())
    assert lock["status"] == "BASELINE_LOCKED" and lock["prediction_sha"] == sha(base_path)
    for key in ("protocol", "observed", "mask_sha"):
        assert lock[key] == build[key], key
    assert lock["source"] == build["source_sha"]
    assert lock["queries"] == panel["identities"] == 500 and lock["spectra"] == panel["spectra"]
    assert sha(CACHE/"evaluation_only.csv") == panel["truth"]
    truth = pd.read_csv(CACHE/"evaluation_only.csv")
    base = pd.read_csv(base_path, dtype=str, keep_default_na=False)
    assert set(base.molecule_id) == set(truth["query"]) and base.molecule_id.is_unique
    joined = truth.merge(base, left_on="query", right_on="molecule_id", validate="one_to_one")
    scored = pd.DataFrame([rank_info(r.smiles, r.key, r.pair) for r in joined.itertuples(index=False)])
    frame = pd.concat([truth.set_index("query").loc[joined["query"]].reset_index(), scored], axis=1)
    assert len(frame) == 500 and frame.pair.sum() == 187 and (frame.loc[~frame.pair, "max_gain"] == 0).all()
    all_results = summarize(frame)
    report = dict(phase="measured_v589_headroom", all=all_results,
                  by_source={s:summarize(f) for s,f in frame.groupby("source")},
                  new_to_R74_R78_scaffolds=summarize(frame.loc[~frame.known_prior_scaffold]),
                  threshold=0.013, test_signal=all_results["max_gain"] >= .013,
                  prediction_sha=lock["prediction_sha"], confirmation=False)
    frame.to_csv(HERE/"ranks.csv", index=False, lineterminator="\n")
    save_json(HERE/"headroom.json", report)
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else CACHE/"remote"
    evaluate(folder/"r80_blind_rankings.csv", folder/"r80_lock.json")
