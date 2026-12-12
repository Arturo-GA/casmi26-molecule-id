"""EXP102: actually run the P-2 repair cell against broken inputs, then run cell 40's four asserts.

P-2 is code we intend to ship inside a kernel that costs a GPU slot and a submission slot. Shipping
it unexecuted would repeat exactly the mistake that burned three kernel versions earlier today. So
this builds a fake /kaggle tree, breaks submission.csv in every way cell 40 checks for, runs P-2's
real source (extracted from celda_reparacion.py, not a paraphrase), and then runs cell 40's own
asserts against the result.

Cases: missing analog file, empty analog file, rows out of order, a missing id, a blank candidate
list, duplicate candidates, and 30 candidates instead of 25.
"""
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from celda_reparacion import CELDA  # noqa: E402

IDS = [f'mol{i:03d}' for i in range(12)]


def escenario(tmp, caso):
    work = tmp / 'kaggle/working'
    comp = tmp / 'kaggle/input/comp'
    for d in (work, comp):
        d.mkdir(parents=True, exist_ok=True)
    with (comp / 'sample_submission.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['molecule_id', 'smiles'])
        for m in IDS:
            w.writerow([m, 'CCO'])

    if caso != 'analog ausente':
        (work / 'analog_cands.json').write_text('{}' if caso == 'analog vacio'
                                                else json.dumps({'mol000': ['CCO']}),
                                                encoding='utf-8')
    rows = [(m, ';'.join(f'C{i}' for i in range(3))) for m in IDS]
    if caso == 'orden alterado':
        rows = rows[::-1]
    elif caso == 'id ausente':
        rows = rows[:-1]
    elif caso == 'lista vacia':
        rows[3] = (rows[3][0], '')
    elif caso == 'duplicados':
        rows[4] = (rows[4][0], 'CCO;CCO;CCO;CCN')
    elif caso == 'mas de 25':
        rows[5] = (rows[5][0], ';'.join(f'X{i}' for i in range(30)))
    with (work / 'submission.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['molecule_id', 'smiles'])
        w.writerows(rows)
    return work, comp


def asserts_celda40(work, comp):
    """Cell 40's four checks, transcribed from the notebook."""
    an = work / 'analog_cands.json'
    assert an.is_file(), 'L6: analog channel did not finish'
    assert len(json.loads(an.read_text())) > 0, 'L8: analog channel returned no candidates'
    with (work / 'submission.csv').open(encoding='utf8', newline='') as p, \
            (comp / 'sample_submission.csv').open(encoding='utf8', newline='') as s:
        pred = list(csv.DictReader(p))
        sample = {r['molecule_id'] for r in csv.DictReader(s)}
    assert len(pred) == len(sample) and {r['molecule_id'] for r in pred} == sample, 'L13'
    assert all(len(r['smiles'].split(';')) <= 25 for r in pred), 'L14'
    return pred


CASOS = ['todo bien', 'analog ausente', 'analog vacio', 'orden alterado', 'id ausente',
         'lista vacia', 'duplicados', 'mas de 25']
base = Path(tempfile.mkdtemp(prefix='p2_'))
ok = 0
try:
    for caso in CASOS:
        tmp = base / caso.replace(' ', '_')
        work, comp = escenario(tmp, caso)
        # Did the broken input really break? Confirm before claiming the repair fixed anything.
        try:
            asserts_celda40(work, comp)
            rompia = False
        except AssertionError as e:
            rompia = str(e).split(':')[0]
        src = CELDA.replace("_p2_Path('/kaggle/working')", f'_p2_Path(r"{work}")')
        g = {'COMP': str(comp), '__name__': '__p2__'}
        out = []
        _print = print

        def cap(*a, **k):
            out.append(' '.join(str(x) for x in a))
        g['print'] = cap
        exec(compile(src, 'P-2', 'exec'), g)
        try:
            pred = asserts_celda40(work, comp)
            veredicto = f'PASA ({len(pred)} filas)'
            ok += 1
        except AssertionError as e:
            veredicto = f'FALLA todavia: {e}'
        _print(f'{caso:16s} | antes {"rompia " + rompia if rompia else "ya pasaba":14s} '
               f'| despues {veredicto}')
        for l in out:
            _print(f'                   {l}')
finally:
    shutil.rmtree(base, ignore_errors=True)
print(f'\n{ok} de {len(CASOS)} escenarios pasan los cuatro asserts despues de P-2')
