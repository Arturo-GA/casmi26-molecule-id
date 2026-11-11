"""Corrected custodian: exclude every R13 supervised query; separate novelty levels."""
from survey import *
def main():
    assert not (HERE/'upload/panel_manifest.json').exists();survey=read(HERE/'survey.json');pool=read(HERE/'sealed/external_reservoir.json');assert sha(HERE/'sealed/external_reservoir.json')==survey['reservoir_sha256']
    old10={r['scaffold'] for r in read(R10/'upload/labels.json')};groups=collections.defaultdict(list)
    for k,v in pool.items():groups[v[0]['properties']['scaffold']].append(k)
    strict=sorted([s for s,ks in groups.items() if pool[ks[0]][0]['properties']['scaffold_new']],key=lambda s:h('strict:'+s));assert len(strict)>=168
    selected=[];used=set();used_scaf=set()
    for s in strict[:128]:
        k=min(groups[s],key=lambda k:h('identity:'+k));selected.append(('r21_confirmation',k));used.add(k);used_scaf.add(s)
    known=sorted([s for s in groups if s in old10],key=lambda s:h('known:'+s))
    known_keys=[min(groups[s],key=lambda k:h('identity:'+k)) for s in known];first_known=set(known_keys)
    known_keys.extend(sorted([k for s in known for k in groups[s] if k not in first_known],key=lambda k:h('known_identity:'+k)));assert len(known_keys)>=128
    for k in known_keys[:128]:
        s=pool[k][0]['properties']['scaffold'];selected.append(('r21_confirmation',k));used.add(k);used_scaf.add(s)
    remaining=[k for k,v in pool.items() if k not in used and v[0]['properties']['scaffold'] not in old10|used_scaf]
    remaining.sort(key=lambda k:(not pool[k][0]['properties']['scaffold_new'],h('r22:'+k)));assert len(remaining)>=224
    first=[];seen=set()
    for k in remaining:
        s=pool[k][0]['properties']['scaffold']
        if s not in seen:first.append(k);seen.add(s)
    chosen=set(first);first.extend(k for k in remaining if k not in chosen)
    selected.extend(('r22_identity_test',k) for k in first[:224])
    rows=[];labels=[]
    for split,k in selected:
        values=sorted(pool[k],key=lambda v:(-v['provenance']['clean_peaks'],h(v['record']['spectrum_id'])));records=[];seen=set()
        for v in values:
            rec=v['record'];sig=hashlib.sha256(json.dumps({x:rec[x] for x in ['ms2_mzs','ms2_normalized_intensities','adduct','precursor_mz','collision_energy_ev']},sort_keys=True).encode()).hexdigest()
            if sig not in seen:records.append(v);seen.add(sig)
            if len(records)==12:break
        mid='Q21_'+h('opaque:'+k)[:20]
        for v in records:rows.append(dict(molecule_id=mid,**v['record']))
        labels.append(dict(molecule_id=mid,split=split,**values[0]['properties'],source='external_GNPS',records=[v['provenance'] for v in records]))
    labels.sort(key=lambda r:r['molecule_id']);order={r['molecule_id']:i for i,r in enumerate(labels)};rows.sort(key=lambda r:(order[r['molecule_id']],r['spectrum_id']))
    up=HERE/'upload';up.mkdir(exist_ok=True);schema=pq.ParquetFile(ROOT/'data/test.parquet').schema_arrow.remove_metadata();pq.write_table(pa.Table.from_pylist(rows,schema=schema),up/'queries.parquet');(up/'sample.csv').write_text('molecule_id,smiles\n'+''.join(r['molecule_id']+',C\n' for r in labels),encoding='utf-8')
    for split in ('r21_confirmation','r22_identity_test'):save(up/(split+'_labels.json'),[r for r in labels if r['split']==split])
    strict_test=[dict(r,split='r22_strict_test') for r in labels if r['split']=='r22_identity_test' and r['scaffold_new']];save(up/'r22_strict_test_labels.json',strict_test)
    save(HERE/'sealed/all_labels.json',labels)
    assert len({r['key'] for r in labels})==480
    assert not {r['scaffold'] for r in labels if r['split']=='r21_confirmation'}&{r['scaffold'] for r in labels if r['split']=='r22_identity_test'}
    report=dict(status='FROZEN_V2_BEFORE_ANY_PREDICTION',counts={'r21_confirmation':256,'r22_identity_test':224,'r22_strict_test_subset':len(strict_test)},unique_queries=480,spectra=len(rows),r21_strict_scaffolds=128,r22_strict_scaffolds=len({r['scaffold'] for r in strict_test}),all_identity_new_including_R13=True,panels_scaffold_disjoint=True,r22_scaffold_disjoint_old10=True,source_sha256=survey['source_sha256'],reservoir_sha256=survey['reservoir_sha256'],protocol_sha256=sha(HERE/'PROTOCOL.txt'),selection_code_sha256=sha(Path(__file__)),files={p.name:sha(p) for p in up.iterdir() if p.is_file()},exclusion_pins=survey['exclusion_pins'])
    save(up/'panel_manifest.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('files','exclusion_pins')},indent=2))
if __name__=='__main__':main()
