"""Seal the single positive timsTOF standard separately from the negative census."""

import argparse
from collections import Counter
import json
import re
from secrets import token_hex
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from audit import HERE, ROOT, SOURCE, TRAIN, file_hash, profile, read, structure, write

sys.path.insert(0, str(ROOT/'exp18/mfsa_panel'))
sys.path.insert(0, str(ROOT/'exp29'))
from copy_audit import PREVIOUS, REF, TOL_PRECURSOR, audit, vector
from fetch_gnps_window import bands, header, ranged_rows

OUT = HERE/'acantha_positive'
BLIND = OUT/'blind'
CUSTODY = OUT/'custody'
PUBLIC = 'https://www.kaggle.com/api/v1/datasets/download/taeyangg4/casmi26-extlib-gnps-full/'


def public_asset(name):
    probe = OUT/f'{name}.probe'
    value = subprocess.run(['curl.exe','-fsSL','--range','0-255','--max-filesize','2048','--max-time','35',
                            '--output',str(probe),'--dump-header','-',
                            '--write-out','\n%{url_effective}',PUBLIC+name],
                           check=True,capture_output=True,text=True)
    heads, url = value.stdout.rsplit('\n',1)
    ranges = re.findall(r'^content-range: bytes 0-255/(\d+)\s*$',heads,re.M|re.I)
    if not ranges or not url.startswith('https://'):
        raise ValueError('Public asset returned no byte range')
    return url,int(ranges[-1])


def gnps_subset(precursor):
    file = OUT/'gnps_window.parquet'
    manifest = OUT/'gnps_window_manifest.json'
    frozen = read(ROOT/'exp29/gnps_window_manifest.json')
    required = frozen['input_file_sha256']
    metadata = REF/'ext_meta.parquet'
    if file_hash(metadata, 'sha256') != required['ext_meta.parquet']:
        raise ValueError('Reference metadata differs from the frozen replay')
    if file.exists() and manifest.exists():
        receipt = read(manifest)
        if receipt['precursor_mz'] == precursor and receipt['sha256'] == file_hash(file, 'sha256'):
            return file
    receipt_bytes = subprocess.run(['curl.exe','-fsSL','--max-filesize','16384','--max-time','25',PUBLIC+'SHA256SUMS'],
                                   check=True,capture_output=True,text=True).stdout
    hashes = dict((fields[1].lstrip('*'), fields[0]) for line in receipt_bytes.splitlines()
                  if len(fields := line.split()) == 2)
    if any(hashes.get(name) != digest for name,digest in required.items()):
        raise ValueError('Public GNPS files differ from the reference manifest')
    meta = pq.read_table(metadata, columns=['precursor_mz','source_id'])
    selected = np.flatnonzero(abs(meta['precursor_mz'].to_numpy()-precursor)<=TOL_PRECURSOR)
    windows = bands(selected,35)
    print(f'GNPS {len(selected)} rows in {len(windows)} byte ranges per array', flush=True)
    profiles, transferred = {}, {}
    for file_name, col in (('ext_mz.npy','mz'),('ext_in.npy','intensity')):
        remote = public_asset(file_name)
        rows = list(ranged_rows(remote,header(*remote,len(meta)),windows))
        assert np.array_equal(np.concatenate([ids for ids, _, _ in rows]),selected)
        profiles[col] = pa.array(np.concatenate([values for _, values, _ in rows]).tolist())
        transferred[file_name] = sum(count for _,_,count in rows)
    subset = meta.take(selected)
    for col, values in profiles.items():
        subset = subset.append_column(col,values)
    pq.write_table(subset,file,compression='zstd')
    write(manifest,dict(source=frozen['source'],sha256=file_hash(file,'sha256'), precursor_mz=precursor,
                        row_count=len(selected), transfer_bytes=transferred, remote_file_hashes=hashes))
    return file


def previous_panels(smiles, key):
    paths = {**{label: file.parents[1] for label,file in PREVIOUS.items()},
             'mfsa_expanded':ROOT/'exp29', 'lichen':ROOT/'exp03/panel/lichen_esters'}
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    query = fp.GetFingerprint(Chem.MolFromSmiles(smiles))
    overlap = {}
    for panel, path in paths.items():
        labels = read(path/'labels.json')
        sims = []
        for row in labels:
            s = row.get('smiles') or row.get('truth_smiles')
            if s:
                sims.append(DataStructs.TanimotoSimilarity(query,fp.GetFingerprint(Chem.MolFromSmiles(s))))
        overlap[panel] = dict(identities=len(labels), exact_connectivity=sum(r['truth_metric_key']==key for r in labels),
                              closest_morgan2=max(sims,default=None))
    return overlap


def build(complete_gnps):
    CUSTODY.mkdir(parents=True,exist_ok=True)
    census = HERE/'overlap.json'
    result = read(census)
    rec, = [row for row in result['acantha'] if row['ADDUCT']=='[M+H]+' and not row['in_train'] and not row['library']]
    raw = SOURCE/f"{rec['name']}.mgf"
    md = read(HERE/'receipts.json')['acantha_standards'][raw.name]
    if file_hash(raw,'sha256') != md['sha256']:
        raise ValueError('Original MGF differs from the deposited bytes')
    p = raw.read_text()
    mz, = re.findall(r'^PEPMASS=(.*)$',p,re.M)
    peaks = profile([(float(x),float(y)) for x,y in re.findall(r'^([0-9.]+)\s+([0-9.eE+-]+)$',p,re.M)])
    precursor = float(mz)
    assert len(peaks)==int(rec['PEAK_COUNT'])
    assert sum(x<precursor-1 for x,_ in peaks)>=5
    bpi = max(y for _, y in peaks)
    id_file = CUSTODY/'id_registry.json'
    if not id_file.exists():
        write(id_file, {'molecule_id':'BT_'+token_hex(10)})
    mid = read(id_file)['molecule_id']
    sid = f'{mid}_S001'
    query = [(precursor,mid,sid,*vector([x for x,_ in peaks],[y for _,y in peaks]))]
    overlap = previous_panels(rec['smiles'],rec['metric_key'])
    if any(scope['exact_connectivity'] for scope in overlap.values()):
        raise ValueError('Identity already appears in another panel')
    raw_key, key, _, mass = structure(rec['smiles'])
    assert key == rec['metric_key']
    local_audit = OUT/'copy_audit_local.json'
    if local_audit.exists():
        frozen = read(local_audit)
        assert frozen['source_sha256'] == md['sha256']
        checks = frozen['profiles']
    else:
        targets = {'train':(TRAIN,('precursor_mz','ms2_mzs','ms2_normalized_intensities','inchikey')),
                   'massbank':(REF/'spectra.parquet',('precursor_mz','mzs','intensities','spectrum_id')),
                   'delta':(REF/'external_reference_spectra/external_delta.parquet',
                            ('precursor_mz','ms2_mzs','ms2_normalized_intensities','record_id'))}
        prior = {**PREVIOUS,'mfsa_expanded':ROOT/'exp29/blind/casmi_blind_panel.parquet',
                 'lichen':ROOT/'exp03/panel/lichen_esters/blind/casmi_blind_panel.parquet'}
        columns = ('precursor_mz','ms2_mzs','ms2_normalized_intensities','spectrum_id')
        targets.update({label:(file,columns) for label,file in prior.items()})
        checks = {}
        for name,(file,fields) in targets.items():
            checks[name]=audit(file,fields,query)
            print(name,len(checks[name]['matches']),checks[name].get('window_rows',0),flush=True)
        write(local_audit,dict(source_sha256=md['sha256'],profiles=checks))
    if complete_gnps:
        file = gnps_subset(precursor)
        checks['gnps_full_precursor_window'] = audit(file,('precursor_mz','mz','intensity','source_id'),query)
    if any(value['matches'] for value in checks.values()):
        raise ValueError('Spectrum is a possible profile copy')
    full_audit = OUT/'copy_audit.json'
    write(full_audit,dict(precursor_window_da=TOL_PRECURSOR,profiles=checks))
    if not complete_gnps:
        return
    BLIND.mkdir(exist_ok=True)
    scan = dict(molecule_id=mid,spectrum_id=sid,ms2_mzs=[x for x,_ in peaks],
                ms2_normalized_intensities=[y/bpi for _,y in peaks],base_peak_intensity=bpi,
                adduct=rec['ADDUCT'],ionization_mode='positive',instrument_type='Bruker timsTOF HT (QTOF)',
                precursor_mz=precursor,collision_energy_orig=None,
                collision_energy_ev=None,collision_energy_orig_units=None)
    template = ROOT/'exp03/panel/blind/casmi_blind_panel.parquet'
    schema = pq.read_schema(template)
    assert set(scan)==set(schema.names)
    table = pa.Table.from_pylist([scan],schema=schema)
    path = BLIND/'casmi_blind_panel.parquet'
    if path.exists():
        assert pq.read_table(path).equals(table)
    else:
        pq.write_table(table,path,compression='zstd')
    panel = dict(sha256=file_hash(path,'sha256'),molecules=1,spectra=1,by_adduct=Counter([rec['ADDUCT']]))
    write(BLIND/'blind_manifest.json',panel)
    labels = CUSTODY/'labels.json'
    write(labels,[dict(molecule_id=mid,truth_metric_key=key,query_raw_key=raw_key,smiles=rec['smiles'],
                       name=rec['name'],pubchem_cid=rec['cid'],label_source='DOI:10.1021/acs.jnatprod.6c00498 Table 1; DOI:10.5281/zenodo.20772997',
                       records=[dict(spectrum_id=sid,adduct=rec['ADDUCT'],original_scan=int(rec['SCANS']))])])
    write(CUSTODY/'manifest.json',dict(blind=panel, purpose='Offline single positive mode instrument fixture',
          train_identity_exposed=rec['in_train'], reference_identity_exposed=rec['library'],
          previous_panel_similarity=overlap, original_source=md, original_mgf_name=raw.name,
          precursor_ppm=(precursor-mass-1.007276466621)/(mass+1.007276466621)*1e6,
          source_identity_audit_sha256=file_hash(census,'sha256'), labels_sha256=file_hash(labels,'sha256'),
          profile_copy_audit_sha256=file_hash(full_audit,'sha256'), schema_source_sha256=file_hash(template,'sha256')))
    print(panel,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--public-gnps',action='store_true')
    build(parser.parse_args().public_gnps)
