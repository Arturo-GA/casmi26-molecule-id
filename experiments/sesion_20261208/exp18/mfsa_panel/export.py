"""Freeze the measured spectra of three isolated MFSA validation standards."""
import base64
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from secrets import token_hex
import sys
from xml.etree import ElementTree as ET
from zlib import decompress

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors

from fetch import HERE, IDS, RAW, ROOT, SUPPORT, crc

sys.path.insert(0, str(ROOT / 'research_wide'))
from standards_feasibility import authoritative_structures, xlsx_rows
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key, plain_key


ADDUCTS = {'positive': ('[M+H]+', 1.007276466621), 'negative': ('[M-H]-', -1.007276466621)}
BLIND = HERE / 'blind'
SCHEMA = pq.read_schema(ROOT / 'exp03/panel/blind/casmi_blind_panel.parquet')
DEPOSIT = 'https://doi.org/10.5281/zenodo.15503081'
ARTICLE = 'https://doi.org/10.1126/sciadv.adw4693'
ISOLATION_2024 = 'https://doi.org/10.1007/s11418-024-01826-x'


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def save(path, data):
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'Frozen artifact would change: {path.name}')
    else:
        path.write_bytes(raw)


def named(node, name):
    return (child for child in node.iter() if child.tag.rsplit('}', 1)[-1] == name)


def params(node):
    return {child.get('accession'): child for child in named(node, 'cvParam')}


def values(node):
    data = {}
    for a in named(node, 'binaryDataArray'):
        attr = params(a)
        name = 'mz' if 'MS:1000514' in attr else 'intensity' if 'MS:1000515' in attr else None
        if name is None:
            continue
        if 'MS:1000523' in attr:
            dtype = '<f8'
        elif 'MS:1000521' in attr:
            dtype = '<f4'
        else:
            raise ValueError('Unsupported mzML binary precision')
        raw = base64.b64decode(next(named(a, 'binary')).text or '', validate=True)
        if 'MS:1000574' in attr:
            raw = decompress(raw)
        elif 'MS:1000576' not in attr:
            raise ValueError('Unknown mzML binary encoding')
        data[name] = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    if set(data) != {'mz', 'intensity'} or any(len(a) != int(node.get('defaultArrayLength')) for a in data.values()):
        raise ValueError('Inconsistent centroid vectors')
    peaks, intensity = data['mz'], data['intensity']
    use = np.isfinite(peaks) & np.isfinite(intensity) & (peaks > 0) & (intensity > 0)
    peaks, intensity = peaks[use], intensity[use]
    order = np.argsort(peaks, kind='stable')
    return peaks[order], intensity[order]


def scans(path, neutral_mass):
    selected = []
    for _, node in ET.iterparse(path, events=('end',)):
        if node.tag.rsplit('}', 1)[-1] != 'spectrum':
            continue
        cv = params(node)
        if cv['MS:1000511'].get('value') != '2' or 'MS:1000744' not in cv:
            node.clear()
            continue
        polarity = 'positive' if 'MS:1000130' in cv else 'negative' if 'MS:1000129' in cv else None
        if not polarity:
            node.clear()
            continue
        adduct, offset = ADDUCTS[polarity]
        precursor = float(cv['MS:1000744'].get('value'))
        expected = neutral_mass + offset
        error = (precursor / expected - 1) * 1e6
        declared_bpi = float(cv['MS:1000505'].get('value'))
        charge = int(cv['MS:1000041'].get('value')) if 'MS:1000041' in cv else None
        if abs(error) <= 10 and declared_bpi >= 1000 and abs(charge or 0) == 1:
            if 'MS:1000127' not in cv or 'MS:1000422' not in cv:
                raise ValueError('Unexpected centroiding or activation method')
            isolation_target = float(cv['MS:1000827'].get('value'))
            if abs(precursor - isolation_target) > .05:
                raise ValueError('Selected precursor differs from isolation target')
            mz, intensity = values(node)
            if len(mz) >= 3 and np.count_nonzero(mz < precursor - 1.5) >= 3:
                maximum = intensity.max()
                collision = float(cv['MS:1000045'].get('value'))
                selected.append((dict(adduct=adduct, ionization_mode=polarity, precursor_mz=precursor,
                         instrument_type='Thermo Scientific Q Exactive Orbitrap',
                         collision_energy_orig=f'HCD NCE {collision:g}', collision_energy_ev=None,
                         collision_energy_orig_units='NCE', base_peak_intensity=float(maximum),
                         ms2_mzs=mz.tolist(), ms2_normalized_intensities=(intensity/maximum).tolist()),
                         dict(native_id=node.get('id'), rt_minutes=float(cv['MS:1000016'].get('value')),
                              ppm=error, isolation_target=isolation_target, charge_encoding=charge,
                              original_ce=float(collision), original_ce_unit=cv['MS:1000045'].get('unitName'),
                              vector_peaks=len(mz), below_precursor=int(np.count_nonzero(mz < precursor - 1.5)))))
        node.clear()
    return selected


def export():
    authored, authored_source = authoritative_structures()
    table = SUPPORT / 'daphnanes metadata.xlsx'
    meta = {row['A']: row for row in xlsx_rows(table) if row.get('A') in IDS}
    evidence = {row['sample_id']: row for row in json.loads((SUPPORT / 'mfsa_feasibility.json').read_bytes())['rows']}
    checks = {row['sample_id']: row for row in json.loads((SUPPORT / 'mfsa_selected_ms2.json').read_bytes())}
    index = json.loads(next(SUPPORT.glob('zip_index_15503081_daphnane*.json')).read_bytes())
    members = {Path(m['name']).name.split('_', 1)[0]: m for m in index['members']
               if m['name'].lower().endswith('.mzml') and Path(m['name']).name.split('_', 1)[0] in IDS}
    labels, spectra, source_audit = [], [], []
    existing_labels = HERE / 'labels.json'
    prior = {r['source_sample_id']: r['molecule_id'] for r in json.loads(existing_labels.read_bytes())} if existing_labels.exists() else {}
    for sample in sorted(IDS):
        structure = authored[sample]
        assert evidence[sample]['outside_catalogues_and_reference_indices']
        assert not evidence[sample]['author_mass_disagrees_metadata']
        assert structure['name'].casefold() == meta[sample]['B'].strip().casefold()
        mol = Chem.MolFromSmiles(structure['smiles'])
        neutral_mass = Descriptors.ExactMolWt(mol)
        mid = prior.get(sample) or 'BT_' + token_hex(10)
        path = RAW / f'{sample}.mzML'
        assert crc(path) == checks[sample]['archive_crc32'] == members[sample]['crc']
        candidates = scans(path, neutral_mass)
        counted = Counter(r['adduct'] for r, _ in candidates)
        assert counted['[M+H]+'] > 0
        assert all(counted[adduct] <= checks[sample]['adducts'][adduct]['scans_ge_3_peaks_bpi_ge_1000']
                   for adduct, _ in ADDUCTS.values())
        scans_audit = []
        for i, (row, details) in enumerate(candidates, 1):
            spectrum_id = f'{mid}_S{i:03d}'
            spectra.append(dict(molecule_id=mid, spectrum_id=spectrum_id, **row))
            scans_audit.append(dict(spectrum_id=spectrum_id, adduct=row['adduct'], **details))
        gold = metric_key(structure['smiles'])
        labels.append(dict(molecule_id=mid, source_sample_id=sample, key=gold, truth_metric_key=gold,
                           query_raw_key=plain_key(structure['smiles']), smiles=structure['smiles'],
                           name=structure['name'], formula=structure['formula'], source='MFSA',
                           nmr_evidence='MFSA isolated standard, primary compound-specific NMR review pending'
                           if sample == 'DA14' else 'Primary isolation publication includes compound-specific NMR data',
                           records=scans_audit))
        source_audit.append(dict(sample_id=sample, member=members[sample]['name'], archive_crc32=crc(path),
            member_sha256=digest(path), raw_exact_mass=meta[sample]['E'], data_formula=meta[sample]['D'],
            structure_formula=structure['formula'], structure_mass=neutral_mass,
            count_per_adduct=counted, original_screen=checks[sample]['adducts']))
    assert len({r['truth_metric_key'] for r in labels}) == len(IDS)
    spectra.sort(key=lambda r: (r['molecule_id'], r['spectrum_id']))
    labels.sort(key=lambda r: r['molecule_id'])
    assert all(set(row) == set(SCHEMA.names) for row in spectra)
    BLIND.mkdir(exist_ok=True)
    artifact = BLIND / 'casmi_blind_panel.parquet'
    out = pa.Table.from_pylist(spectra, schema=SCHEMA)
    if artifact.exists():
        assert pq.read_table(artifact).equals(out)
    else:
        pq.write_table(out, artifact, compression='zstd')
    manifest = dict(sha256=digest(artifact), molecules=len(labels), spectra=len(spectra),
                    by_adduct=Counter(r['adduct'] for r in spectra))
    save(BLIND / 'blind_manifest.json', manifest)
    print(json.dumps(manifest), flush=True)
    save(existing_labels, labels)
    save(HERE / 'manifest.json', dict(blind=manifest, labels_sha256=digest(existing_labels),
        deposit=DEPOSIT, paper=ARTICLE, isolation_2024=ISOLATION_2024,
        code_sha256=digest(Path(__file__)), selection='Three preselected standards outside the fixed spectral and catalog windows. Nonrandom.',
        catalogue=authored_source, metadata_sha256=digest(table),
        reference_adduct_policy='Single-charge protonated and deprotonated centroided experimental HCD MS2 only.',
        original_zenodo_archive=index['source'], raw_vectors=source_audit))


if __name__ == '__main__':
    export()
