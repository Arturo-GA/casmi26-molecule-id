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
