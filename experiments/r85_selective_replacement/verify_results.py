"""Independently reconstruct every substitution and reconcile the published counts."""
import pandas as pd
from threadpoolctl import threadpool_limits

from common import CACHE, HERE, PREV, R80_CACHE, read, save, sha
from compare import identity, rank
from experiment import development_truth
from policy import apply_action


def verify():
    freeze = read(HERE / "decision_freeze.json")
    assert all(sha(HERE / name) == digest for name, digest in freeze["files"].items())
    model_lock = read(HERE / "model_lock.json")
    assert sha(CACHE / "confidence.joblib") == model_lock["model"]
    assert sha(CACHE / "r85_model.npz") == model_lock["net"]
    prior = pd.read_csv(CACHE / "reference_truth.csv")
    stress = pd.read_csv(CACHE / "stress_truth.csv")
    panel = pd.read_csv(R80_CACHE / "evaluation_only.csv", usecols=["scaffold"])
    assert set(stress.scaffold).isdisjoint(prior.scaffold)
    assert set(stress.scaffold).isdisjoint(panel.scaffold)
    assert set(prior.scaffold).isdisjoint(panel.scaffold)
    assert stress.scaffold.is_unique and prior.groupby("scaffold").split.nunique().eq(1).all()
    independent = read(HERE / "results.json")
    stress_result = read(HERE / "stress_results.json")
    real_proof = {}
    cohorts = [("panel", development_truth(), independent["catalog_development"]),
               ("reference", prior[prior.split.eq("test")], independent["external_test"]),
               ("stress", stress, stress_result)]
    for name, truth, result in cohorts:
        lists = read(CACHE / (name + "_lists.json"))
        path = CACHE / (name + "_actions.json")
        assert sha(path) == result.get("actions_sha", result.get("actions"))
        packet = read(path)
        assert packet["model_lock"] == sha(HERE / "model_lock.json")
        changes = entries = evictions = down = exposed = 0
        same_slot_down = 0
        for t in truth.itertuples(index=False):
            case = lists[t.query]
            base = case["keys"][:case["n"]]
            action = packet["by_query"][t.query].get("full")
            if action is None:
                continue
            k, j = action
            new = case["keys"][-1]
            assert new not in base and 1 <= k <= j <= len(base)
            assert identity(case["smiles"][-1]) == new
            punched = list(base)
            if j < len(punched):
                punched.pop(j)
            punched.insert(k, new)
            assert punched == apply_action(base, new, action)
            pinned = apply_action(base, new, (j, j))
            assert len(punched) <= 25 and punched[0] == base[0] and set(punched) == set(pinned)
            old_rank = rank(base, t.key)
            new_rank = rank(punched, t.key)
            fixed_rank = rank(pinned, t.key)
            entries += int(old_rank == 0 and new_rank > 0)
            evictions += int(old_rank > 0 and new_rank == 0)
            down += int(0 < old_rank < new_rank)
            same_slot_down += int(0 < old_rank < fixed_rank)
            exposed += int(old_rank > 0)
            changes += 1
        pub = result["all"]["full"]
        assert (changes, entries, evictions, down, exposed) == (
            pub["changes"], pub["entered"], pub["expelled"], pub["lower_inside"], pub["at_risk"])
        assert same_slot_down == 0
        real_proof[name] = dict(n=len(truth), changes=changes, entrants=entries, evictions=evictions, exposed=exposed)
    audit = pd.read_csv(HERE / "auditoria_por_molecula.csv")
    assert len(audit) == 130 and audit.consulta.is_unique
    lost = audit[audit.evento_r84.eq("expulsada")]
    assert len(lost) == 2 and lost.puesto_r85.eq(25).all()
    save(HERE / "verification.json", dict(cohorts=real_proof, stress_scaffolds=len(stress), comparable_scaffold_overlap=0,
         model=model_lock["model"], reserve_used_for_tuning=False))
    print(real_proof)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()
