"""Prueba local de hr_stage.py con el formato REAL del test: los 1213 espectros visibles (data/test.parquet) y
las 400 listas de 25 candidatas de una corrida completa de una base publica sobre el test visible
(submissions/public_best_20261116/run_v1/final_audits/submission.csv, mathleteutd 0.492).

Comprueba que la etapa lee el esquema del test, mide el tiempo de las huellas en forma normal para candidatas
reales de la tuberia y compara el lider de la tuberia con el orden del modelo. El test visible son moleculas de
train: NO es una medida de acierto.

usage: .cache\\casmi-gpu\\Scripts\\python.exe -I -B submissions\\hr_exactmass_0495\\test_visible.py MODEL [MODEL ...]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXP = REPO / 'experiments/exactmass_prod_20261121'


def main():
    models = sys.argv[1:]
    tmp = Path(tempfile.mkdtemp(prefix='hr_visible_'))
    (tmp / 'models').mkdir()
    for i, m in enumerate(models):
        shutil.copyfile(EXP / 'results' / f'{m}.pt', tmp / 'models' / f'hr_{i}.pt')
        shutil.copyfile(EXP / 'results' / f'{m}.json', tmp / 'models' / f'hr_{i}.json')
    sub = pd.read_csv(HERE.parent / 'public_best_20261116/run_v1/final_audits/submission.csv', dtype=str, keep_default_na=False)
    rows = [(mid, s, r, True) for mid, text in sub.itertuples(index=False) for r, s in enumerate(text.split(';'), 1)]
    ev = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'baseline_rank', 'processed'])
    ev.to_parquet(tmp / 'evidence.parquet', index=False)
    out = tmp / 'hr.parquet'
    log = subprocess.run([sys.executable, '-I', '-B', str(EXP / 'hr_stage.py'), str(tmp / 'models'), str(tmp / 'evidence.parquet'),
                          str(REPO / 'data/test.parquet'), str(out), os.environ.get('HR_DEVICE', 'cuda'), '900', '5'], capture_output=True, text=True)
    print(log.stdout.strip())
    assert log.returncode == 0, log.stderr[-2000:]
    hr = pd.read_parquet(out)
    info = json.loads(Path(str(out) + '.info.json').read_text())
    assert len(hr) == len(ev) and (hr.molecule_id.values == ev.molecule_id.values).all()
    print('molecules without HR:', int((~hr.hr_ok).groupby(hr.molecule_id).all().sum()), '| candidates without score:', int((~np.isfinite(hr.hr_score)).sum()))
    assert hr.hr_ok.mean() > 0.99
    hr['baseline_rank'] = ev.baseline_rank.values
    hr['hr_rank'] = hr.groupby('molecule_id', sort=False).hr_score.rank(ascending=False, method='first').astype(int)
    lead = hr[hr.baseline_rank == 1]
    res = dict(info=info, molecules=int(hr.molecule_id.nunique()), leader_is_hr_top1=int((lead.hr_rank == 1).sum()),
               leader_in_hr_top3=int((lead.hr_rank <= 3).sum()), leader_hr_rank_median=float(lead.hr_rank.median()))
    print(json.dumps(res, indent=1))
    (EXP / 'results' / f"visible_stage_{'+'.join(models)}.json").write_text(json.dumps(res, indent=1), encoding='utf-8')
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
