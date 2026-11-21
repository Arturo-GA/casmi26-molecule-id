"""Resume the preregistered estimators on a checked R80 v1 baseline in dependency order."""
import argparse
import sys

from public_scorer import EXP, HERE, RESULTS, ROOT, R80, read, sha

sys.path.append(str(ROOT))
from experiments.r90_r91_v589_transfer import run as trial
from common import OLD_CACHE
from confirmation import BASE_PATH
from threadpoolctl import threadpool_limits


def evaluate_primary():
    from protected import evaluate
    from experiments.r81_r82_parallel.follow import record
    from experiments.r85_selective_replacement import v589
    from experiments.r86_inverse_fingerprint import confirmation
    from experiments.r89_consensus_guard import transfer
    import confirm_reserve
    import score_catalogue
    import catalogue_control

    root84=EXP/"r81_r82_parallel"
    if not (root84/"r84_results.json").exists():
        record("r84","SCORING")
        res=evaluate(BASE_PATH)
        record("r84","EVALUATED",reserve_delta=res["reserve"]["genuine"]["delta"])
    assert read(OLD_CACHE/"r84_actions.json")["base"]==sha(BASE_PATH)
    if not (trial.R85/"v589_results.json").exists():
        print("R85",flush=True)
        v589.follow()
    if not (trial.R86/"results/v589_results.json").exists():
        print("R86",flush=True)
        confirmation.follow()
    if not (EXP/"r89_consensus_guard/results/v589_results.json").exists():
        print("R89",flush=True)
        transfer.wait_and_apply()
    if not (RESULTS/"reserve_same_metrics.json").exists():
        print("R92",flush=True)
        confirm_reserve.follow()
    if not (RESULTS/"reserve_catalogue_metrics.json").exists():
        print("R93",flush=True)
        score_catalogue.follow()
    if not (RESULTS/"reserve_prior_metrics.json").exists():
        print("Control de catálogo",flush=True)
        catalogue_control.follow()
    assert (RESULTS/"reserve_prior_metrics.json").is_file()


def evaluate_other_frozen_arms():
    from compare import evaluate_arm
    from controls_compare import compare_controls
    from experiments.r81_r82_parallel.follow import record
    from experiments.r81_r82_parallel.report_run import results

    source=EXP/"r81_r82_parallel"
    builds=read(source/"build.json")
    for arm in ("r81","r82"):
        if not (source/f"{arm}_results.json").exists():
            record(arm,"SCORING",ref=builds[arm]["ref"])
            out=evaluate_arm(arm,BASE_PATH,OLD_CACHE/f"{arm}_v1")
            record(arm,"EVALUATED",ref=builds[arm]["ref"],reserve_delta=out["reserve"]["genuine"]["delta"])
    if not (source/"r83_results.json").exists():
        record("r83","SCORING")
        res=compare_controls(BASE_PATH,OLD_CACHE/"r83_v1")
        record("r83","EVALUATED",superior=res["differential_superior"])
    results()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=["primary","controls"])
    arm=parser.parse_args().arm
    lock=read(BASE_PATH.parent/"r80_lock.json")
    assert lock["prediction_sha"]==sha(BASE_PATH) and lock["recovery"]==sha(EXP/"r80_v589_polarity/recovery_v1.json")
    trial.torch.set_num_threads(2)
    trial.torch.set_float32_matmul_precision("highest")
    with threadpool_limits(limits=2):
        evaluate_primary() if arm=="primary" else evaluate_other_frozen_arms()
