"""Validate a CASMI26 submission CSV before spending one of the day's submissions.

This replaces a row-count heuristic that was simply wrong: in this code competition a kernel's output
covers the 400 molecules of sample_submission.csv, and Kaggle recomputes the scored file on the hidden
test at submission time. A 400-row file is therefore CORRECT, and a ">= 500 rows" rule would have
blocked every submission.

What is actually checked:
  1. exactly the same molecule_id set as sample_submission.csv, with no duplicates;
  2. no null, empty or whitespace-only cell;
  3. between 1 and 25 SMILES per row, separated by ';', none of them empty;
  4. every SMILES parses under RDKit (a list with an unparseable entry scores that slot as a miss).
Exit code 0 means safe to submit; anything else means do not submit.
"""
import sys
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
SAMPLE = Path(r'C:\casmi_data\competitions\enveda-CASMI26-molecule-id-mass-spectra\sample_submission.csv')


def main(path):
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    s = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)
    bad = []
    if list(t.columns[:2]) != ['molecule_id', 'smiles']:
        bad.append(f'columns are {list(t.columns[:2])}, expected molecule_id,smiles')
    want, got = set(s.molecule_id), set(t.molecule_id)
    if want != got:
        bad.append(f'molecule_id set differs: missing {len(want-got)}, unexpected {len(got-want)}')
    if t.molecule_id.duplicated().any():
        bad.append(f'{int(t.molecule_id.duplicated().sum())} duplicated molecule_id')
    nempty = nover = nunparse = 0
    for m, x in t.iloc[:, :2].values:
        if not str(x).strip():
            nempty += 1
            continue
        parts = [p for p in str(x).split(';') if p.strip()]
        if not parts:
            nempty += 1
        if len(parts) > 25:
            nover += 1
        for p in parts:
            if Chem.MolFromSmiles(p) is None:
                nunparse += 1
    if nempty:
        bad.append(f'{nempty} rows with no usable SMILES')
    if nover:
        bad.append(f'{nover} rows with more than 25 SMILES')
    # A commit run of this pipeline writes a PLACEHOLDER: only the 12 "visible smoke" molecules get
    # full lists and the other 388 carry a single candidate, so the file averages 1.72 candidates.
    # The format allows 1..25, which is why the earlier version of this check passed it - and a file
    # like that is worthless as a submission. Demand real lists.
    counts = t.iloc[:, 1].astype(str).str.split(';').map(lambda a: len([p for p in a if p.strip()]))
    full = int((counts >= 20).sum())
    print(f'candidates per row: mean {counts.mean():.2f} | rows with >=20: {full} of {len(counts)}')
    # CORRECTED 2026-12-13: this used to be a BLOCKER, and it was wrong - it would have blocked A's
    # own 0,532. Measured: A (finals/casmi26-0532-iter17-frnet-exp19tail), B', C and the MT8 run all
    # commit a file with mean 1.72 and exactly 12 full rows, and NO 400-row file with full lists
    # exists anywhere on this machine, yet A scored 0,532. Kaggle re-runs the kernel on the hidden
    # test at submission time, exactly as this docstring said, so the committed file's contents do
    # not decide the score. It stays as a loud warning, because a mean of 1.72 WOULD be fatal in a
    # competition that scored the uploaded file.
    if counts.mean() < 10 or full < .9 * len(counts):
        print(f'  WARNING: lists are not full (mean {counts.mean():.2f}, {full} rows with >=20). '
              f'Normal for a commit run of this pipeline - A 0,532 commits the same shape - but '
              f'confirm the competition re-runs the kernel before relying on it.')
    # Added 2026-12-13: two checks this was missing. A duplicate InChIKey14 inside one list wastes a
    # slot of the 25 silently, because the metric collapses stereo and tautomers; and a file identical
    # to one already submitted measures nothing, which is the worst way to spend a slot of the day.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'exp101'))
    import p7
    ndup = 0
    for m, x in t.iloc[:, :2].values:
        ks = [p7.mk(p) for p in str(x).split(';') if p.strip()]
        if len(set(ks)) != len(ks):
            ndup += 1
    print(f'rows with a repeated InChIKey14 inside the list: {ndup}')
    if ndup:
        bad.append(f'{ndup} rows repeat an InChIKey14 inside their own list')
    if len(sys.argv) > 2:
        ref = Path(sys.argv[2])
        r = pd.read_csv(ref, dtype=str, keep_default_na=False)
        a = dict(r.iloc[:, :2].values)
        b = dict(t.iloc[:, :2].values)
        com = set(a) & set(b)
        dif = [m for m in com if a[m] != b[m]]
        cab = [m for m in com if a[m].split(';')[:1] != b[m].split(';')[:1]]
        print(f'vs {ref.name}: {len(com)} shared ids | lists differing {len(dif)} | '
              f'heads differing {len(cab)}')
        if not dif:
            bad.append(f'identical to {ref.name}: submitting it would measure nothing new')
    print(f'rows {len(t)} (sample has {len(s)}) | unparseable SMILES {nunparse}')
    if nunparse:
        print('  note: unparseable entries only waste their own slot, they do not invalidate the file')
    if bad:
        print('NOT SAFE TO SUBMIT:')
        for b in bad:
            print('  -', b)
        return 2
    print('OK: safe to submit')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
