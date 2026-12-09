"""Audit CASMI optical inputs and measure an optimistic LC-DAD catalog bound."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from zipfile import ZipFile

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASMI = Path.home() / 'Documents/Codex/Proyectos/casmi26-molecule-id/data'
SOURCES = {
    'public_train': CASMI / 'train.parquet', 'public_test': CASMI / 'test.parquet',
    'rypar': ROOT / 'exp03/panel/blind/casmi_blind_panel.parquet',
    'ciead': ROOT / 'exp03/panel/ciead/blind/casmi_blind_panel.parquet',
    'myco': ROOT / 'exp07/myco_panel/blind/casmi_blind_panel.parquet',
}
BAND = re.compile(r'^(\d{3})(?:\s*broad)?(?:\s*\((\d+(?:\.\d+)?)\))?$', flags=re.I)


def peaks(value):
    if isinstance(value, (int, float)):
        return (int(value),) if 190 <= value <= 800 and int(value) == value else ()
    accepted = set()
    for part in value.split(','):
        parsed = BAND.fullmatch(part.strip())
        if parsed and 190 <= int(parsed[1]) <= 800 and (not parsed[2] or 10 <= float(parsed[2]) <= 100):
            accepted.add(int(parsed[1]))
    return tuple(sorted(accepted))


def compatible(query, reference):
    j = 0
    for band in query:
        while j < len(reference) and reference[j] < band - 10:
            j += 1
        if j == len(reference) or reference[j] > band + 10:
            return False
        j += 1
    return True


def main():
    library = HERE / 'nielsen.zip'
    assert hashlib.md5(library.read_bytes(), usedforsecurity=False).hexdigest() == 'e14ebb4e16186570ee03aa17b4eb5968'
    wheel = HERE / 'xlrd-2.0.2-py2.py3-none-any.whl'
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == 'ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9'
    sys.path.insert(0, str(wheel))
    import xlrd

    with ZipFile(library) as archive:
        sheet = xlrd.open_workbook(file_contents=archive.read('Supplementary information table1.xls')).sheet_by_index(0)
        observations = [sheet.row_values(i) for i in range(6, sheet.nrows)
                        if isinstance(sheet.cell_value(i, 2), float) and sheet.cell_value(i, 0).strip()]
    assert len(observations) == 719 and 'UV absorption' in sheet.cell_value(5, 6)
    rows = [((name.strip().casefold(), formula), mass, peaks(uv)) for name, formula, mass, _, _, _, uv in observations]
    cohorts = {}
    for name, path in SOURCES.items():
        table = pq.ParquetFile(path)
        fields = table.schema_arrow.names
        optical = [c for c in fields if re.search(r'uv|pda|dad|absorb|wavelength', c, flags=re.I)]
        ids = pq.read_table(path, columns=['molecule_id'])['molecule_id'].unique() if 'molecule_id' in fields else None
        cohorts[name] = dict(rows=table.metadata.num_rows, molecules=len(ids) if ids is not None else None,
                             optical_columns=optical)
    rng = random.Random(20261208)
    by_count = defaultdict(list)
    for i, (_, _, uv) in enumerate(rows):
        by_count[len(uv)].append(i)
    shuffled = {}
    for members in by_count.values():
        selected = list(members)
        rng.shuffle(selected)
        shuffled.update({i: rows[j][2] for i, j in zip(members, selected, strict=True)})

    counts = Counter(rows=len(rows), distinct_reported_identities=len({key for key, _, _ in rows}),
                     rows_with_peaks=sum(bool(uv) for _, _, uv in rows))
    for i, (own, mass, uv) in enumerate(rows):
        alternatives = defaultdict(list)
        for key, measured_mass, candidate_uv in rows:
            if abs(measured_mass - mass) <= mass * 1e-5:
                alternatives[key].append(candidate_uv)
        if len(alternatives) < 2:
            continue
        counts['mass_ambiguous_rows'] += 1
        if not uv or any(not any(group) for group in alternatives.values()):
            counts['missing_optical_data'] += 1
            continue
        counts['fully_comparable_rows'] += 1
        for arm, query_uv in (('measured', uv), ('permuted', shuffled[i])):
            finalists = [key for key, group in alternatives.items()
                         if any(compatible(query_uv, candidate_uv) for candidate_uv in group)]
            if len(finalists) == 1:
                counts[f'{arm}_unique'] += 1
                counts[f'{arm}_exact'] += finalists[0] == own
    result = {'casmi_available_inputs': cohorts, 'historical_reference_ceiling': counts,
              'wavelength_unit': 'nm', 'wavelength_tolerance': 10, 'mass_tolerance_ppm': 10,
              'seed': 20261208, 'source_md5': 'e14ebb4e16186570ee03aa17b4eb5968'}
    (HERE / 'results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
