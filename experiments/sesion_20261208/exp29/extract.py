"""Acquire and chromatographically verify the expanded MFSA standards by public ZIP member."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZipFile

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / 'research_wide/standards_sources'
EXCLUDED = ROOT / 'exp18/mfsa_panel/labels.json'
sys.path[:0] = [str(ROOT / 'exp18/mfsa_panel'), str(ROOT / 'research_wide'), str(ROOT / 'exp09/runtime')]
from export import ADDUCTS, params, values
from standards_feasibility import authoritative_structures, name_key, resolve_by_coconut, xlsx_rows
from verify_standard_ms2 import SelectiveRange
from metric_key import metric_key, plain_key
from xml.etree import ElementTree as ET


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))+'\n').encode('utf-8')
    if path.is_file():
        if path.read_bytes() != payload:
            raise ValueError(f'Frozen data changed: {path}')
        return
    temp = path.with_suffix('.tmp')
    temp.write_bytes(payload)
    temp.replace(path)


def selected_universe():
    survey = read(SOURCE/'mfsa_feasibility.json')
    metadata = {r['A']: r for table in ('daphnanes metadata.xlsx', 'limonoids metadata.xlsx')
                for r in xlsx_rows(SOURCE/table) if r.get('A','').startswith(('DA','LM'))}
    old_keys = {r['truth_metric_key'] for r in read(EXCLUDED)}
    authored, receipt = authoritative_structures()
    resolved = [r for r in survey['rows'] if r['any_unique_structure']]
    fallback_rows = [dict(name=metadata[r['sample_id']]['B'],formula=metadata[r['sample_id']]['D'])
                     for r in resolved if not r['authors_sample_id_and_name_unique']]
    fallback = resolve_by_coconut(fallback_rows) if fallback_rows else {}
    records = []
    for row in resolved:
        sid = row['sample_id']
        meta = metadata[sid]
        published = float(meta['E'])
        if row['authors_sample_id_and_name_unique']:
            smiles = [authored[sid]['smiles']]
            label_source = 'author_id_name_mass'
        else:
            smiles = sorted(fallback[(name_key(meta['B']), meta['D'])])
            label_source = 'COCONUT_name_formula_mass'
        passing = {}
        for representation in smiles:
            mol = Chem.MolFromSmiles(representation)
            if mol is None:
                continue
            mass = Descriptors.ExactMolWt(mol)
            if abs(mass / published - 1.) <= 10e-6 and metric_key(representation):
                passing[representation] = mass
        identities = {metric_key(s) for s in passing}
        if len(identities) != 1:
            raise ValueError(f'Cannot reproduce connectivity join for {sid}')
        key = identities.pop()
        chosen = min(passing)
        reasons = []
        if key in old_keys:
            reasons.append('previous_mfsa_identity')
        if not row['no_indexed_structure_exposure']:
            reasons.append('indexed_identity_exposure')
        try:
            rt = float(meta['F'])
        except (ValueError, TypeError, KeyError):
            rt = None
            reasons.append('published_rt_unavailable')
        records.append(dict(sample_id=sid, label_source=label_source, name=meta['B'], category=meta['C'].strip(),
                            formula=meta['D'], published_mass=published, neutral_mass=passing[chosen],
                            retention_minutes=rt, smiles=chosen, truth_metric_key=key, query_raw_key=plain_key(chosen),
                            exclusion=reasons, previous_census=row))
    assert len(records)==55 and len({r['truth_metric_key'] for r in records})==51
    return dict(protocol_sha256=digest(HERE/'protocol.json'), previous_census_sha256=digest(SOURCE/'mfsa_feasibility.json'),
                prior_panel_labels_sha256=digest(EXCLUDED), author_structures=receipt,
                records=sorted(records,key=lambda r:r['sample_id']))


def traces(path, row):
    rt, mass = row['retention_minutes'], row['neutral_mass']
    by_mode = defaultdict(list)
    observed_nce = set()
    for _, node in ET.iterparse(path, events=('end',)):
        if node.tag.rsplit('}',1)[-1]!='spectrum':
            continue
        cv = params(node)
        if 'MS:1000045' in cv:
            observed_nce.add((cv['MS:1000045'].get('unitName'), cv['MS:1000045'].get('value')))
        if cv['MS:1000511'].get('value')=='1':
            mode = 'positive' if 'MS:1000130' in cv else 'negative' if 'MS:1000129' in cv else None
            time = float(cv['MS:1000016'].get('value'))
            if mode and abs(time-rt)<=.30:
                target = mass+ADDUCTS[mode][1]
                x,y = values(node)
                xic = float(y[np.abs(x-target)<=target*1e-5].sum())
                by_mode[mode].append((time,xic))
        node.clear()
    apex = {mode:max(trace,key=lambda item:(item[1],-abs(item[0]-rt))) for mode,trace in by_mode.items()}
    return apex, {m:len(t) for m,t in by_mode.items()}, sorted(observed_nce,key=str)


def measured_fragments(path, mass):
    good, rejected = [], Counter()
    for _, node in ET.iterparse(path, events=('end',)):
        if node.tag.rsplit('}', 1)[-1] != 'spectrum':
            continue
        cv = params(node)
        mode = 'positive' if 'MS:1000130' in cv else 'negative' if 'MS:1000129' in cv else None
        if cv['MS:1000511'].get('value') != '2' or 'MS:1000744' not in cv or mode is None:
            node.clear()
            continue
        adduct, shift = ADDUCTS[mode]
        precursor = float(cv['MS:1000744'].get('value'))
        ppm = (precursor / (mass + shift) - 1) * 1e6
        if abs(ppm) > 10:
            node.clear()
            continue
        bpi = float(cv['MS:1000505'].get('value')) if 'MS:1000505' in cv else 0.
        charge = int(cv['MS:1000041'].get('value')) if 'MS:1000041' in cv else 0
        target = float(cv['MS:1000827'].get('value')) if 'MS:1000827' in cv else np.nan
        if abs(charge) != 1 or bpi < 1000:
            rejected['charge_or_low_base_peak'] += 1
        elif 'MS:1000127' not in cv or 'MS:1000422' not in cv:
            rejected['not_centroided_HCD'] += 1
        elif not np.isfinite(target) or abs(target - precursor) > .05:
            rejected['isolation_target_mismatch'] += 1
        else:
            mz, intensity = values(node)
            n_below = int(np.count_nonzero(mz < precursor - 1.5))
            if n_below < 3:
                rejected['fewer_than_three_useful_peaks'] += 1
            else:
                energy = cv.get('MS:1000045')
                ce = energy.get('value') if energy is not None else None
                unit = energy.get('unitName') if energy is not None else None
                base_peak = float(intensity.max())
                good.append((dict(adduct=adduct, ionization_mode=mode, precursor_mz=precursor,
                                  instrument_type='Thermo Scientific Q Exactive Orbitrap',
                                  collision_energy_orig=' '.join(s for s in ('HCD', ce, unit) if s),
                                  collision_energy_ev=None, collision_energy_orig_units=unit,
                                  base_peak_intensity=base_peak, ms2_mzs=mz.tolist(),
                                  ms2_normalized_intensities=(intensity / base_peak).tolist()),
                             dict(native_id=node.get('id'), rt_minutes=float(cv['MS:1000016'].get('value')),
                                  ppm=ppm, isolation_target=target, charge_encoding=charge,
                                  original_ce=ce, original_ce_unit=unit, vector_peaks=len(mz), below_precursor=n_below)))
        node.clear()
    return good, rejected


def process(row, index):
    sid = row['sample_id']
    receipt = HERE/'members'/f'{sid}.json'
    if receipt.is_file():
        obj = read(receipt)
        if obj['protocol_sha256']!=digest(HERE/'protocol.json') or obj['extractor_sha256']!=digest(Path(__file__)):
            raise ValueError(f'Unverified member receipt {sid}')
        return obj
    remote,member = index[sid]
    for attempt in range(3):
        try:
            with TemporaryDirectory(dir=HERE) as temporary:
                p=Path(temporary)/'voucher.mzML'
                with SelectiveRange(remote['links']['self'],remote['size']) as stream,ZipFile(stream) as archive:
                    info=archive.getinfo(member['name'])
                    assert f'{info.CRC:08x}'==member['crc']
                    with archive.open(info) as src,p.open('wb') as out:
                        copyfileobj(src,out,length=4*1024*1024)
                sha = digest(p)
                apex,n_ms1,energies=traces(p,row)
                measured,rejected=measured_fragments(p,row['neutral_mass'])
                keep=[]
                for scan,details in measured:
                    axis=apex.get(scan['ionization_mode'])
                    rt=details['rt_minutes']; anchor=row['retention_minutes']
                    if axis is None or axis[1]<=0 or abs(axis[0]-anchor)>.08 or abs(rt-axis[0])>.12 or abs(rt-anchor)>.12:
                        continue
                    keep.append((scan,details))
                result=dict(sample_id=sid, protocol_sha256=digest(HERE/'protocol.json'),
                            extractor_sha256=digest(Path(__file__)), member=member['name'],
                            member_sha256=sha, member_crc32=member['crc'], compressed_bytes=info.compress_size,
                            xic_apex=apex,xic_scan_counts=n_ms1, mzml_ce_vocabulary=energies,
                            rejected_precursor_matched=rejected,
                            prechromatography=Counter(s['adduct'] for s,_ in measured),
                            kept_by_adduct=Counter(s['adduct'] for s,_ in keep), scans=keep)
            write(receipt,result)
            print(sid,result['prechromatography'],result['kept_by_adduct'],flush=True)
            return result
        except OSError:
            if attempt==2:
                raise
            sleep(attempt+1)


def main():
    universe=HERE/'selection_freeze.json'
    if not universe.is_file():
        write(universe,selected_universe())
    info=read(universe)
    if info['protocol_sha256']!=digest(HERE/'protocol.json'):
        raise ValueError('Changed chromatographic selection protocol')
    ready=[r for r in info['records'] if not r['exclusion']]
    index={}
    for path in SOURCE.glob('zip_index_15503081_*.json'):
        data=read(path)
        for member in data['members']:
            p=Path(member['name'])
            if p.suffix.casefold()=='.mzml':
                index[p.name.split('_',1)[0]]=(data['source'],member)
    print(len(ready),'vouchers',len({r['truth_metric_key'] for r in ready}),'identities',flush=True)
    if '--freeze-only' in sys.argv:
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(lambda row:process(row,index),ready):
            pass


if __name__=='__main__':
    main()
