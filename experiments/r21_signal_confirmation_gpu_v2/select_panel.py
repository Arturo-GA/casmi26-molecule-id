"""Custodian: reserve separate blind panels; print aggregates only."""
from survey import *
def main():
    assert not (HERE/'upload/panel_manifest.json').exists()
    summary=read(HERE/'survey.json');pool=read(HERE/'sealed/external_reservoir.json');assert sha(HERE/'sealed/external_reservoir.json')==summary['reservoir_sha256']
    groups=collections.defaultdict(list)
    for key,values in pool.items():
        p=values[0]['properties']
        if p['scaffold_new']:groups[p['scaffold']].append(key)
    grouporder=sorted(groups,key=lambda s:h('split_scaffold:'+s));assert len(grouporder)>=384
    selected=[];used=set();scafs=set();formulas=set()
    for split,ss in [('r21_confirmation',grouporder[:256]),('r22_strict_test',grouporder[256:384])]:
        for scaf in ss:
            key=min(groups[scaf],key=lambda k:(pool[k][0]['properties']['formula'] in formulas,h('identity:'+k)))
            selected.append((split,key));used.add(key);scafs.add(scaf);formulas.add(pool[key][0]['properties']['formula'])
    old10={r['scaffold'] for r in read(R10/'upload/labels.json')}
    remaining=[key for key,v in pool.items() if key not in used and v[0]['properties']['scaffold'] not in scafs|old10]
    remaining.sort(key=lambda k:h('diagnostic:'+k))
    for key in remaining[:256]:selected.append(('r22_identity_test',key))
    rows=[];labels=[]
    for split,key in selected:
        values=sorted(pool[key],key=lambda v:(-v['provenance']['clean_peaks'],h(v['record']['spectrum_id'])));seen=set();records=[]
        for v in values:
            rec=v['record'];sig=hashlib.sha256(json.dumps({k:rec[k] for k in ['ms2_mzs','ms2_normalized_intensities','adduct','precursor_mz','collision_energy_ev']},sort_keys=True).encode()).hexdigest()
            if sig not in seen:records.append(v);seen.add(sig)
            if len(records)==12:break
        mid='Q21_'+h('opaque:'+key)[:20]
        for v in records:rows.append(dict(molecule_id=mid,**v['record']))
        labels.append(dict(molecule_id=mid,split=split,**values[0]['properties'],source='external_GNPS',records=[v['provenance'] for v in records]))
    labels.sort(key=lambda r:r['molecule_id']);order={r['molecule_id']:i for i,r in enumerate(labels)};rows.sort(key=lambda r:(order[r['molecule_id']],r['spectrum_id']))
    up=HERE/'upload';up.mkdir(exist_ok=True);schema=pq.ParquetFile(ROOT/'data/test.parquet').schema_arrow.remove_metadata()
    pq.write_table(pa.Table.from_pylist(rows,schema=schema),up/'queries.parquet')
    (up/'sample.csv').write_text('molecule_id,smiles\n'+''.join(r['molecule_id']+',C\n' for r in labels),encoding='utf-8')
    for split in ('r21_confirmation','r22_strict_test','r22_identity_test'):save(up/(split+'_labels.json'),[r for r in labels if r['split']==split])
    save(HERE/'sealed/all_labels.json',labels)
    assert len(set(r['key'] for r in labels))==len(labels)
    for a,b in [('r21_confirmation','r22_strict_test'),('r21_confirmation','r22_identity_test'),('r22_strict_test','r22_identity_test')]:
        assert not {r['scaffold'] for r in labels if r['split']==a}&{r['scaffold'] for r in labels if r['split']==b}
    counts=dict(collections.Counter(r['split'] for r in labels));formnew={s:sum(r['formula_new'] for r in labels if r['split']==s) for s in counts}
    manifest=dict(status='FROZEN_BEFORE_PREDICTIONS',counts=counts,spectra=len(rows),new_formula_counts=formnew,source_sha256=summary['source_sha256'],reservoir_sha256=summary['reservoir_sha256'],all_identity_new=True,all_strict_scaffold_new=True,panels_scaffold_disjoint=True,precursor_error_or_retrieval_filter=False,protocol_sha256=sha(HERE/'PROTOCOL.txt'),files={p.name:sha(p) for p in up.iterdir() if p.is_file()},selection_code_sha256=sha(Path(__file__)),exclusion_pins=summary['exclusion_pins'])
    save(up/'panel_manifest.json',manifest);print(json.dumps({k:v for k,v in manifest.items() if k not in ('files','exclusion_pins')},indent=2))
if __name__=='__main__':main()
