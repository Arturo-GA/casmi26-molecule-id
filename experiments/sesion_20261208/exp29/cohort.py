"""Export the provisional anonymous cohort or freeze the cohort after copy screening."""

import argparse
from collections import Counter, defaultdict
import json
from secrets import token_hex

import pyarrow as pa
import pyarrow.parquet as pq

from extract import HERE, ROOT, digest, read, write
from identity import chemotypes


def export(audited):
    selection = HERE/'selection_freeze.json'
    universe=read(selection)
    identity_path=HERE/'identity_audit.json'
    audit=read(identity_path)
    if digest(selection)!=audit['selection_sha256']:
        raise ValueError('Census refers to another frozen universe')
    groups=defaultdict(list)
    dropped=Counter()
    for row in universe['records']:
        if row['exclusion']:
            dropped.update(row['exclusion'])
            continue
        receipt=read(HERE/'members'/f"{row['sample_id']}.json")
        if receipt['protocol_sha256']!=universe['protocol_sha256'] or receipt['extractor_sha256']!=digest(HERE/'extract.py'):
            raise ValueError('Mismatched acquisition audit')
        if any(audit['identity'][row['truth_metric_key']].values()):
            dropped['current_confirmed_identity_exposure']+=1
            continue
        if receipt['kept_by_adduct'].get('[M+H]+',0)<1:
            dropped['no_QA_passing_protonated_scan']+=1
            continue
        groups[row['truth_metric_key']].append((row,receipt))
    exclude=set()
    copy_hash=None
    if audited:
        copies=HERE/'copy_audit.json'
        coverage=read(copies)
        provisional=HERE/'provisional/blind/casmi_blind_panel.parquet'
        if coverage['panel_sha256']!=digest(provisional):
            raise ValueError('Spectral-copy audit refers to another provisional panel')
        exclude=set(coverage['suspect_query_ids'])
        copy_hash=digest(copies)
    labels,spectra,choices=[],[],[]
    id_registry=HERE/'qa_ids.json'
    if not id_registry.is_file():
        write(id_registry,{key:'BT_'+token_hex(10) for key in sorted(groups)})
    ids=read(id_registry)
    if set(ids)!=set(groups) or len(set(ids.values()))!=len(ids):
        raise ValueError('Anonymous ID registry no longer matches the pre-copy cohort')
    for key, group in sorted(groups.items()):
        def order(pair):
            row,receipt = pair
            anchors=receipt['xic_apex']
            offsets=[abs(apex[0]-row['retention_minutes']) for mode,apex in anchors.items()
                     if receipt['kept_by_adduct'].get('[M+H]+' if mode=='positive' else '[M-H]-')]
            return (-receipt['kept_by_adduct'].get('[M+H]+',0),-receipt['kept_by_adduct'].get('[M-H]-',0),max(offsets),row['sample_id'])
        r, evidence=min(group,key=order)
        mid=ids[key]
        if mid in exclude:
            dropped['possible_profile_copy']+=1
            continue
        records=[]
        for i,(scan,detail) in enumerate(evidence['scans'],1):
            sid=f'{mid}_S{i:03d}'
            spectra.append(dict(molecule_id=mid,spectrum_id=sid,**scan))
            records.append(dict(spectrum_id=sid,adduct=scan['adduct'],**detail))
        labels.append(dict(molecule_id=mid,source_sample_id=r['sample_id'],truth_metric_key=key,
                           query_raw_key=r['query_raw_key'],smiles=r['smiles'],name=r['name'],formula=r['formula'],
                           category=r['category'],label_source=r['label_source'],records=records))
        choices.append(dict(molecule_id=mid,selected_voucher=r['sample_id'],all_eligible_vouchers=sorted(x[0]['sample_id'] for x in group),
                            selected_receipt_sha256=digest(HERE/'members'/f"{r['sample_id']}.json")))
    parent=HERE if audited else HERE/'provisional'
    blind=parent/'blind'
    blind.mkdir(parents=True,exist_ok=True)
    schema=pq.read_schema(ROOT/'exp03/panel/blind/casmi_blind_panel.parquet')
    table=pa.Table.from_pylist(spectra,schema=schema)
    path=blind/'casmi_blind_panel.parquet'
    if path.exists():
        if not pq.read_table(path).equals(table):
            raise ValueError('Selected spectrum rows changed')
    else:
        pq.write_table(table,path,compression='zstd')
    manifest=dict(sha256=digest(path),molecules=len(labels),spectra=len(spectra),
                  by_adduct=Counter(s['adduct'] for s in spectra))
    write(blind/'blind_manifest.json',manifest)
    write(parent/'labels.json',labels)
    write(parent/'cohort_manifest.json',dict(blind=manifest,protocol_sha256=universe['protocol_sha256'],
          selection_sha256=digest(selection),identity_sha256=digest(identity_path),profile_copy_audit_sha256=copy_hash,
          labels_sha256=digest(parent/'labels.json'),choices=choices,excluded=dropped,chemotype=chemotypes(labels)))
    print(json.dumps(manifest),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audited',action='store_true')
    export(p.parse_args().audited)
