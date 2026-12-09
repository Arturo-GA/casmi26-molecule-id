"""Census of standards on eligible TOF platforms before any panel is emitted."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = HERE / "source"
sys.path.insert(0, str(ROOT / "exp03/panel"))
from build import TRAIN, file_hash, reference_census, structure, train_census

PROTON = 1.007276466621
NAMES = {
    "Andrograpanin": 11666871,
    "Andrographiside": 44593583,
    "14-Deoxyandrographolide": 11624161,
    "Andrographolide": 5318517,
    "14-epi-Andrographolide": 11869597,
    "14-Deoxy-17-hydroxyandrographolide": 11631693,
}
PREVIOUS = ("exp03/panel", "exp03/panel/ciead", "exp07/myco_panel", "exp18/mfsa_panel", "exp29")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8")


def profile(peaks):
    unique = {}
    for mz, inten in peaks:
        if isfinite(mz) and isfinite(inten) and mz > 0 and inten > 0:
            unique[mz] = max(inten, unique.get(mz, 0))
    return sorted(unique.items())


def wine():
    legacy = read(SOURCE / "WINE-DB-QTOF-legacy.json")
    normalized = {m["metadata"]["SPECTRUMID"]: m for m in read(SOURCE / "WINE-DB-QTOF.json")}
    filters = defaultdict(Counter)
    all_identities, passing = defaultdict(list), defaultdict(list)
    for row in legacy:
        accession = row["SpectrumID"]
        adduct = {"M-H": "[M-H]-", "M+H": "[M+H]+"}.get(row["Adduct"])
        c = filters[row["Ion_Mode"]]
        c["export_legacy"] += 1
        if accession in normalized:
            c["present_in_normalized_export"] += 1
        if not adduct:
            continue
        c["canonical_adduct"] += 1
        if row['Library_Class'] != '1' or row['Compound_Source'] not in {'Commercial', 'Isolated'} or row['ms_level'] != '2':
            c['without_standard_ms2'] += 1
            continue
        smiles = row['Smiles']
        raw, key, formula, mass = structure(smiles)
        if not key or not all(raw[:14] == row[column][:14] for column in ('InChIKey_smiles', 'InChIKey_inchi')):
            c['unconfirmed_connectivity'] += 1
            continue
        all_identities[adduct].append((key, ('WineDB QTOF', dict(smiles=smiles, formula=formula), None, raw[:14])))
        c['confirmed_connectivity'] += 1
        normal = normalized.get(accession)
        m = normal['metadata'] if normal else None
        if m is None:
            c['absent_from_normalized_export'] += 1
        elif raw[:14] != m['INCHIAUX'][:14] or adduct != m['ADDUCT'] or row['Ion_Mode'] != m['IONMODE']:
            c['cross_export_assignment_changed'] += 1
            continue
        recorded = float(row['Precursor_MZ'])
        theoretical = mass + (PROTON if adduct == '[M+H]+' else -PROTON)
        ppm = (recorded-theoretical)/theoretical*1e6
        if not isfinite(ppm) or abs(ppm) > 10 or (m and float(m['PEPMASS_EXPERIMENTAL']) != recorded):
            c['precursor_disagreement'] += 1
            continue
        peaks = profile(json.loads(row['peaks_json']))
        if len([x for x, y in peaks if x < recorded-1]) < 5:
            c['fewer_than_five_fragments'] += 1
            continue
        c['usable_scans'] += 1
        if m is not None:
            c['usable_scans_across_both_exports'] += 1
        rec = dict(accession=accession, smiles=smiles, adduct=adduct, name=row['Compound_Name'],
                   formula=formula, mass=mass, ppm=ppm, precursor_mz=recorded, peaks=peaks,
                   standard_type=row['Compound_Source'], sample_file=row['source_file'],
                   create_time=row['create_time'], pathway=(normal or {}).get('npclassifier', {}).get('pathway', []),
                   in_normalized_export=m is not None)
        passing[key].append(('WineDB QTOF', rec, None, raw[:14]))
    del normalized
    return passing, all_identities, filters


def acantha():
    cids = {d['CID']: d for d in read(SOURCE / 'acantha_pubchem.json')['PropertyTable']['Properties']}
    rows = defaultdict(list)
    for name, cid in NAMES.items():
        path = SOURCE / f'{name}.mgf'
        blocks = re.findall(r'BEGIN IONS\s+(.*?)END IONS', path.read_text(), re.S)
        assert len(blocks) == 1
        attrs = dict(re.findall(r'^([^=\n]+)=(.*)$', blocks[0], re.M))
        prop = cids[cid]
        smiles = prop['SMILES']
        raw, key, formula, mass = structure(smiles)
        assert raw == prop['InChIKey']
        assert rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(smiles)) == prop['MolecularFormula']
        attrs = {item: attrs[item] for item in ('CHARGE','ADDUCT','MSLEVEL','PEPMASS','PEAK_COUNT','SCANS')}
        row = dict(name=name, cid=cid, smiles=smiles, formula=formula, mass=mass, **attrs)
        rows[key].append(('timsTOF HT Acanthaceae', row, None, raw[:14]))
    return rows


def mfam():
    archive = ROOT / 'exp66/massbank_2026_11.zip'
    counts, dates, instruments = Counter(), Counter(), Counter()
    rows = defaultdict(list)
    with ZipFile(archive) as files:
        for path in files.namelist():
            if '/mFam/' not in path or not path.endswith('.txt'):
                continue
            source = files.read(path).decode('utf-8-sig')
            metadata = dict(line.split(': ', 1) for line in source.splitlines() if ': ' in line)
            counts['archive_records'] += 1
            instrument = metadata['AC$INSTRUMENT']
            if 'TOF' not in metadata['AC$INSTRUMENT_TYPE'].upper() or 'ION_MODE NEGATIVE' not in source:
                continue
            counts['tof_negative'] += 1
            dates[metadata['DATE'][:4]] += 1
            instruments[instrument] += 1
            if not any(f'COMMENT: CONFIDENCE {item}\n' in source for item in ('Pure standard', 'Pure analytical standard')):
                continue
            if 'MS$FOCUSED_ION: PRECURSOR_TYPE [M-H]-\n' not in source or 'MS_TYPE MS2' not in source:
                continue
            counts['tof_pure_ms2_deprotonated'] += 1
            smiles = metadata['CH$SMILES']
            raw, key, formula, mass = structure(smiles)
            if not key or not re.search(rf'^CH\$LINK: INCHIKEY {raw[:14]}', source, re.M):
                counts['unconfirmed_connectivity'] += 1
                continue
            precursor = float(re.search(r'^MS\$FOCUSED_ION: PRECURSOR_M/Z ([0-9.]+)', source, re.M)[1])
            ppm = (precursor - mass + PROTON) / (mass - PROTON) * 1e6
            fragments = [(float(a), float(b)) for a,b in re.findall(r'^  ([0-9.]+)\s+([0-9.eE+-]+)\s+\d+',source,re.M)]
            peaks = profile(fragments)
            if abs(ppm) > 10 or len([x for x,y in peaks if x<precursor-1]) < 5:
                counts['failed_precursor_or_fragments'] += 1
                continue
            counts['qc_scans'] += 1
            record = dict(smiles=smiles, formula=formula, name=metadata['RECORD_TITLE'].split(';')[0],
                          accession=metadata['ACCESSION'], instrument=instrument,
                          compound_class=metadata.get('CH$COMPOUND_CLASS'),
                          date=metadata['DATE'], adduct='[M-H]-', ppm=ppm, precursor_mz=precursor,
                          peaks=peaks)
            rows[key].append(('mFam MassBank', record, None, raw[:14]))
    return rows, dict(counts=counts, dates=dates, instruments=instruments, file=str(archive), sha256=file_hash(archive, 'sha256'),
                      qc_by_instrument=Counter(rec['instrument'] for group in rows.values() for _,rec,_,_ in group),
                      unique_keys_by_instrument=Counter(instrument for group in rows.values()
                                                       for instrument in {rec['instrument'] for _,rec,_,_ in group}))


def other_exports():
    names = ('LEAFBOT', 'LEAFBOT-legacy', 'TUEBINGEN-NATURAL-PRODUCT-COLLECTION', 'ZENOTOF-STEROID-LIBRARY', 'WINE-DB-ORBITRAP')
    out = {}
    for name in names:
        path = SOURCE / f'{name}.json'
        items = read(path)
        counts = Counter()
        for item in items:
            m = item.get('metadata', item)
            instrument = m.get('INSTRUMENT', m.get('Instrument'))
            mode = m.get('IONMODE', m.get('Ion_Mode'))
            counts[(instrument, mode, m.get('FRAGMENTATION_METHOD'))] += 1
        out[name] = dict(records=len(items), sha256=file_hash(path, 'sha256'),
                         by_device_and_mode=[dict(instrument=i, mode=p, fragmentation_method=f, count=n)
                                             for (i,p,f),n in counts.items()])
    return out


def main():
    RDLogger.DisableLog('rdApp.*')
    wine_rows, all_ids, filters = wine()
    acantha_rows = acantha()
    mfam_rows, mfam_scope = mfam()
    has_neg = {key for key, group in wine_rows.items() if any(r['adduct']=='[M-H]-' for _, r, _, _ in group)}
    confirmed_neg = defaultdict(list)
    for key, row in all_ids['[M-H]-']:
        confirmed_neg[key].append(row)
    rows = defaultdict(list)
    for table in (confirmed_neg, acantha_rows, mfam_rows):
        for key, group in table.items():
            rows[key].extend(group)
    formulas = defaultdict(set)
    for key, group in rows.items():
        for _, r, _, _ in group:
            formulas[r['formula']].add(key)
    print('WineDB exposure denominator', len(has_neg), 'for', filters, 'and mFam', mfam_scope['counts'], flush=True)
    train, train_info = train_census(formulas, rows)
    print('WineDB train exposures', len(train & has_neg), 'of', len(has_neg), flush=True)
    remaining = {f: ks - train for f, ks in formulas.items() if ks - train}
    lib, lib_hashes = reference_census(remaining) if remaining else ({}, {})
    previous = {entry['truth_metric_key'] for name in PREVIOUS
                for entry in read(ROOT / name / 'labels.json')}
    clean = has_neg - train - lib.keys() - previous
    mfam_clean = mfam_rows.keys() - train - lib.keys() - previous
    out = dict(wine=dict(
        filters=filters, valid_metadata_identities={a: len({k for k, _ in keys}) for a,keys in all_ids.items()},
        train_exposed_before_spectral_QC=len(train & confirmed_neg.keys()),
        references_before_spectral_QC=len(lib.keys() & (confirmed_neg.keys() - train)),
        qc_negative_identities=len(has_neg), positive_and_negative=sum(
            any(r['adduct']=='[M+H]+' for _, r, _, _ in wine_rows[k]) for k in has_neg),
        qc_negative_identities_across_both_exports=sum(
            any(r['adduct']=='[M-H]-' and r['in_normalized_export'] for _,r,_,_ in wine_rows[k]) for k in has_neg),
        train_exposed=len(train & has_neg), libraries_among_train_absent=Counter(
            src for k in has_neg - train for src in lib.get(k, {})),
        previous_panels=len(previous & has_neg), clean_identities=len(clean)),
        acantha=[dict(metric_key=k, in_train=k in train, library=lib.get(k), **rec)
                 for k, scans in acantha_rows.items() for _, rec, _, _ in scans],
        mfam=dict(**mfam_scope, qc_keys=len(mfam_rows), train_exposed=len(train & mfam_rows.keys()),
                  libraries_among_train_absent=Counter(src for k in mfam_rows.keys() - train for src in lib.get(k, {})),
                  previous_panels=len(previous & mfam_rows.keys()), clean_identities=len(mfam_clean)),
        mfam_clean={k:[r for _,r,_,_ in mfam_rows[k]] for k in sorted(mfam_clean)},
        wine_clean={k: [rec for _, rec, _, _ in wine_rows[k]] for k in sorted(clean)},
        wine_exposure={k: dict(in_train=k in train, library=lib.get(k), in_previous=k in previous,
                               name=wine_rows[k][0][1]['name']) for k in sorted(has_neg)},
        export_checks=other_exports(), train_sha256=file_hash(TRAIN, 'sha256'), train_census=train_info, reference_files=lib_hashes,
        source_receipt_sha256=sha256((HERE/'receipts.json').read_bytes()).hexdigest())
    write(HERE/'overlap.json', out)
    print(out['wine'], flush=True)
    print(out['mfam'], flush=True)
    print([(r['name'], r['ADDUCT'], r['in_train'], r['library']) for r in out['acantha']], flush=True)


if __name__ == '__main__':
    main()
