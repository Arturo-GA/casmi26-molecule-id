"""Timing summary of the GPU check runs and projection to the Kaggle scoring run (sigbench_20261202, Enmienda 21).

Reads the run folders downloaded from the pod (G40, C40, G40b, G400, C400 and the cell run CELL400) and the Kaggle CPU smoke
(data/smoke_full_v1). For each run: runner wall time, engine setup (load + cache) and seconds per molecule, signal
seconds, layer report, device, work-dir mode and peak GPU memory. Projection: the Kaggle CPU engine time per molecule
(smoke) scaled by the pod's GPU/CPU ratio, and the Kaggle signal time scaled from the pod by the CPU ratio measured on
the same 40 lists; totals for 380 molecules with groups (~7400 candidates) against the cell's budget.
Report: results/runpod_gpu/summary.json
Run: .venv\\Scripts\\python.exe -B experiments\\sigbench_20261202\\runpod_gpu\\summarize_gpu.py [RUNS_DIR]
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
EXP = Path(__file__).resolve().parents[1]


def run_info(d: Path):
    if not (d / 'isolayer_audit.json').is_file():
        return None
    a = json.loads((d / 'isolayer_audit.json').read_text(encoding='utf-8'))
    s = json.loads((d / 'run_summary.json').read_text(encoding='utf-8')) if (d / 'run_summary.json').is_file() else {}
    e = a.get('engine') or {}
    done, mean = e.get('molecules_done') or 0, e.get('mean_s_per_molecule')
    setup = (e.get('seconds') - mean * done) if (mean is not None and e.get('seconds') is not None) else None
    return dict(status=a.get('status'), wall_s=s.get('wall_s'), audit_s=a.get('seconds'), returncode=s.get('returncode'),
                device=e.get('device'), work=e.get('work'), molecules_done=done, failed=e.get('molecules_failed'),
                skipped_time=e.get('molecules_skipped_time'), rows=e.get('rows'), engine_s=e.get('seconds'),
                engine_mean_s_per_mol=mean, engine_setup_s=setup, signals_s=(a.get('signals') or {}).get('seconds'),
                members=a.get('group_members'), matched=a.get('matched'), layer=a.get('layer'),
                gpu=s.get('gpu'), gpu_mem_peak_mib=s.get('gpu_mem_used_peak_mib'), cpu=s.get('cpu_model'),
                versions=s.get('versions'), python=s.get('python'))


def main():
    R = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP / 'data' / 'runpod_gpu_v1'
    runs = {t: run_info(R / t) for t in ('G40', 'C40', 'G40b', 'G400', 'C400', 'CELL400')}
    runs = {k: v for k, v in runs.items() if v}
    k = run_info(EXP / 'data' / 'smoke_full_v1')
    rep = dict(runs_dir=str(R), runs=runs, kaggle_cpu_smoke=k)
    g, c = runs.get('G40'), runs.get('C40')
    if g and c and k:
        ratio_gpu = g['engine_mean_s_per_mol'] / c['engine_mean_s_per_mol']           # pod GPU vs pod CPU
        cpu_k_over_pod = k['engine_mean_s_per_mol'] / c['engine_mean_s_per_mol']      # Kaggle CPU vs pod CPU
        sig_k_over_pod = k['signals_s'] / c['signals_s']
        per_mol_kaggle_gpu = k['engine_mean_s_per_mol'] * ratio_gpu
        big = runs.get('G400')
        if big:                                     # prefer the 400-molecule run for the per-molecule figure
            per_mol_kaggle_gpu_400 = big['engine_mean_s_per_mol'] * cpu_k_over_pod
        setup_kaggle_reuse = g['engine_setup_s'] * cpu_k_over_pod
        n, cand = 380, 7400
        sig_pod_400 = big['signals_s'] if big else None
        sig_kaggle_full = (sig_pod_400 * sig_k_over_pod * (cand / max(1, big['matched']))) if big else None
        proj = dict(ratio_gpu_over_cpu_pod=ratio_gpu, kaggle_cpu_over_pod_cpu=cpu_k_over_pod,
                    kaggle_signals_over_pod=sig_k_over_pod,
                    kaggle_gpu_s_per_mol_from_40=per_mol_kaggle_gpu,
                    kaggle_gpu_s_per_mol_from_400=per_mol_kaggle_gpu_400 if big else None,
                    kaggle_setup_s_with_reuse=setup_kaggle_reuse,
                    kaggle_signals_s_full_test=sig_kaggle_full,
                    molecules=n, candidates=cand)
        per = proj['kaggle_gpu_s_per_mol_from_400'] or per_mol_kaggle_gpu
        proj['kaggle_engine_min_full_test'] = (setup_kaggle_reuse + n * per) / 60
        proj['kaggle_total_min_full_test'] = proj['kaggle_engine_min_full_test'] + (sig_kaggle_full or 0) / 60
        proj['engine_deadline_min_at_full_budget'] = 55 - 12
        proj['min_time_left_for_all_molecules_min'] = proj['kaggle_engine_min_full_test'] + 12 + 3
        rep['projection'] = proj
    out = EXP / 'results' / 'runpod_gpu' / 'summary.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str), encoding='utf-8')
    for t, v in runs.items():
        print(t, {x: v[x] for x in ('status', 'device', 'work', 'molecules_done', 'failed', 'skipped_time', 'wall_s',
                                     'engine_setup_s', 'engine_mean_s_per_mol', 'signals_s', 'gpu_mem_peak_mib')})
    if 'projection' in rep:
        print('projection', json.dumps(rep['projection'], indent=1))
    print('->', out)


if __name__ == '__main__':
    main()
