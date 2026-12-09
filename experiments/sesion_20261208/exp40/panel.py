"""Seal unused commercial standards after spectral duplicate audits."""

from collections import Counter
from secrets import token_hex
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from measured import ADDUCTS, HERE, ROOT, digest, read, write

PROVISIONAL=HERE/'provisional'
AUDIT=HERE/'copies'


def export(final):
    pending=HERE/'copy_audit_pending.json'
    identities=read(pending)
    ledger=HERE/'anonymous_ids.json'
    if not ledger.exists():
        write(ledger,{key:'BT_'+token_hex(10) for key in sorted(identities)})
    ids=read(ledger)
    if set(ids)!=set(identities) or len(set(ids.values()))!=len(ids):
        raise ValueError('Changed census or repeated query ID')
    parent=HERE if final else PROVISIONAL
    audit_hash=None
    exclude=set()
    if final:
        receipt=AUDIT/'copy_audit.json'
        result=read(receipt)
        if result['panel_sha256']!=digest(PROVISIONAL/'blind/casmi_blind_panel.parquet') or not result['gnps_profiles_audited']:
            raise ValueError('Copy audit incomplete or refers to different profile bytes')
        exclude=set(result['suspect_query_ids'])
        audit_hash=digest(receipt)
    folder=parent/'blind'
    folder.mkdir(parents=True,exist_ok=True)
    labels,scans=[],[]
    source=ROOT/'exp03/panel/blind/casmi_blind_panel.parquet'
    schema=pq.read_schema(source).remove_metadata()
    for key,rows in sorted(identities.items()):
        mid=ids[key]
        if mid in exclude:
            continue
        seen=set()
        details=[]
        first=min(rows,key=lambda r:r['source_id'])
        for row in sorted(rows,key=lambda r:r['source_id']):
            adduct=row['adduct']
            if adduct in seen:
                continue
            seen.add(adduct)
            polarity=ADDUCTS[adduct][0]
            peak=max(row['intensity'])
            sid=f'{mid}_S{len(seen):03d}'
            scans.append(dict(molecule_id=mid,spectrum_id=sid,ms2_mzs=row['mz'],
                 ms2_normalized_intensities=[x/peak for x in row['intensity']],base_peak_intensity=peak,
                 adduct=adduct,ionization_mode=polarity,instrument_type=row['instrument'],precursor_mz=row['precursor'],
                 collision_energy_orig=row['energy'],collision_energy_ev=None,collision_energy_orig_units=None))
            details.append(dict(spectrum_id=sid,source_id=row['source_id'],adduct=adduct,ionization_mode=polarity))
        labels.append(dict(molecule_id=mid,key=key,truth_metric_key=key,query_raw_key=first['raw_key'],
                      smiles=first['smiles'],name=first['name'],source=first['track'],origin=first['origin'],records=details))
    target=folder/'casmi_blind_panel.parquet'
    table=pa.Table.from_pylist(scans,schema=schema)
    if target.exists() and not pq.read_table(target).equals(table):
        raise ValueError('Previously frozen queries changed')
    if not target.exists():
        pq.write_table(table,target,compression='zstd')
    blank=dict(sha256=digest(target),molecules=len(labels),spectra=len(scans),by_adduct=Counter(r['adduct'] for r in scans))
    write(folder/'blind_manifest.json',blank)
    write(parent/'labels.json',labels)
    write(parent/'panel_manifest.json',dict(blind=blank,protocol_sha256=digest(HERE/'protocol.json'),
          pre_copy_rows_sha256=digest(pending),copy_audit_sha256=audit_hash,excluded=sorted(exclude),labels_sha256=digest(parent/'labels.json'),
          spectrum_selection='First lexical source accession per adduct, as in Exp03.',
          attribution='Tomas Rypar et al., 2025, DOI 10.5281/zenodo.16762591, CC BY 4.0'))
    print(blank,flush=True)


if __name__=='__main__':
    export('--final' in sys.argv)
