"""Check the corrected inputs against the released FLARE loader and archive."""

import json

import numpy as np

from prepare import HERE, PANELS, UP, compound, digest, load_tokens
from worker import original


def main():
    scope = original(UP / 'utils/data.py', ['Subformula_Loader'], dict(np=np, PRECURSOR_INTENSITY=1.1))
    loader = scope['Subformula_Loader']('SpecFormula', None)
    assigned = dict(formula=['C2H6O', 'CH4', 'C2H6O', 'CH4'],
                    mz=[48.0, 16.0, 47.0, 16.01], ms2_inten=[0.4, 0.7, 0.2, 0.1])
    loaded = loader.load_mist_data({'output_tbl': assigned}, 'C2H6O', 46.0)
    expected = [[formula, float(intensity)] for formula, intensity in zip(
        loaded['formulas'], loaded['formula_intensities'], strict=True)]
    assert expected == [['CH4', .7], ['CH4', .1], ['C2H6O', .2], ['C2H6O', 1.1]]
    assert load_tokens(assigned, 'C2H6O', 46.0) == expected
    assert load_tokens(dict(formula=['CH4'], mz=[17.0], ms2_inten=[.4]), 'C2H6O', 47.0) == [
        ['CH4', .4], ['C2H6O', 1.1]]
    assert compound('CC.OO') is None

    archived = json.loads((HERE / 'input_freeze.json').read_bytes())
    updated = json.loads((HERE / 'corrected/input_freeze.json').read_bytes())
    for panel in PANELS:
        old_path = HERE / f'{panel}_inputs.json'
        new_path = HERE / 'corrected' / f'{panel}_inputs.json'
        assert digest(old_path) == archived['panels'][panel]['inputs_sha']
        assert digest(new_path) == updated['panels'][panel]['inputs_sha']
        old, new = (json.loads(path.read_bytes()) for path in (old_path, new_path))
        assert old.keys() == new.keys()
        assert all(old[mid]['candidates'] == new[mid]['candidates'] for mid in old)
        assert all(old[mid]['isdb'] == new[mid]['isdb'] for mid in old)
        changed = sum(old[mid]['views'] != new[mid]['views'] for mid in old)
        assert changed == updated['panels'][panel]['views_with_duplicate_tokens']
        print(panel, f'{len(new)} queries, {changed} corrected peak sequences', flush=True)


if __name__ == '__main__':
    main()
