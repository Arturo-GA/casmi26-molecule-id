"""Select12 observed-development identities without outcomes; export query-only payload."""
import sys,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
R27=HERE.parent/'r27_fragment_presence_student';R28=HERE.parent/'r28_isomer_contrastive';R23=HERE.parent/'r23_teacher_student_enveda'
sys.path.append(str(R23/'upload'));from metric_key import metric_key,plain_key
COLS=['molecule_id','spectrum_id','ms2_mzs','ms2_normalized_intensities','base_peak_intensity','adduct','ionization_mode','instrument_type','precursor_mz','collision_energy_orig','collision_energy_ev','collision_energy_orig_units']

def main():
    start=time.monotonic();assert read(R28/'checks/development_audit.json')['status']=='PASS_COMPLETE_DEVELOPMENT_AUDIT'
    assert read(R28/'results/development_results.json')['status']=='PASS_COMPONENT_DEVELOPMENT'
    up=HERE/'upload';up.mkdir(parents=True,exist_ok=True);panel=read(R27/'inputs/development.json');selected=[]
    for st in ['close','shared_scaffold','same_formula']:selected.extend(sorted([p for p in panel if p['stratum']==st],key=lambda q:h(q['key']))[:4])
    selected.sort(key=lambda q:h(q['key']));assert len(selected)==12
    for i,p in enumerate(selected):p['query_id']=f'R29Q{i:02d}'
    save(HERE/'selection.json',dict(utc=utc(),protocol_sha256=sha(HERE/'PROTOCOL.txt'),source_panel_sha256=sha(R27/'inputs/development.json'),selected=selected,answers_not_uploaded=True))
    structures=read(R27/'inputs/structures.json');keys={s['key']:i for i,s in enumerate(structures)};views=read(R27/'inputs/views.json');wanted={}
    for p in selected:
        rows=[v for v in views if v['molecule']==keys[p['key']]];assert len(rows)==3 and {v['energy'] for v in rows}=={20,40,60}
        for v in rows:wanted[v['row_id']]=dict(query_id=p['query_id'],energy=v['energy'])
    infile=pq.ParquetFile(ROOT/'data/train.parquet');offset=0;parts=[];found={}
    for group in range(infile.num_row_groups):
        n=infile.metadata.row_group(group).num_rows;take=sorted(k for k in wanted if offset<=k<offset+n)
        if take:
            table=infile.read_row_group(group,columns=COLS,use_threads=False).take(pa.array([k-offset for k in take],type=pa.int64()));rows=table.to_pylist()
            for i,(row,global_row) in enumerate(zip(rows,take)):
                item=wanted[global_row];assert list(row['collision_energy_ev'])==[float(item['energy'])]
                row['molecule_id']=item['query_id'];row['spectrum_id']=f"{item['query_id']}_CE{item['energy']}";found[global_row]=row
            parts.extend(rows)
        offset+=n
    assert len(parts)==36 and len(found)==36
    table=pa.Table.from_pylist(parts);table=table.select(COLS);pq.write_table(table,up/'queries.parquet')
    import csv
    with (up/'sample.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['molecule_id','smiles']);w.writerows((p['query_id'],'') for p in selected)
    source=pq.read_table(R27/'sources/structures.parquet',use_threads=False).to_pylist();groups={str(p['identity_group']) for p in selected}
    aliases=[r for r in source if str(r['identity_group']) in groups];blocked=set();audit=[]
    for p in selected:
        own=[r for r in aliases if str(r['identity_group'])==str(p['identity_group'])];canonical={metric_key(r['smiles']) for r in own}|{metric_key(p['smiles'])}
        assert None not in canonical
        # Public grouping is accepted only after chemical metric equivalence checks.
        assert len(canonical)==1,(p['query_id'],'identity group not metrically equivalent')
        blocked |= canonical | {r['scorer_key'] for r in own} | {r['inchikey14'] for r in own} | {plain_key(r['smiles']) for r in own}
        audit.append(dict(query_id=p['query_id'],alias_rows=len(own),canonical_key_count=len(canonical),group_verified=True))
    assert None not in blocked
    save(up/'reference_mask.json',dict(n_queries=12,metric_key_sha256=sorted(hashlib.sha256(k.encode()).hexdigest() for k in blocked),aliases_by_group_verified=True))
    for name in ['public_0479.ipynb','rdkit_bootstrap.py','metric_key.py','official_metric_lookup.parquet']:shutil.copyfile(R23/'upload'/name,up/name)
    for rec in read(R28/'training_result.json')['models']:
        if rec['kind']=='full':
            assert sha(R28/rec['path'])==rec['sha256'];shutil.copyfile(R28/rec['path'],up/f"r28_full_{rec['seed']}.pt")
    # Transported chemistry keeps the original R27 hash/tie conventions.
    for name in ['chemistry.py','model.py','common.py']:shutil.copyfile(R27/name,up/('student_'+name))
    shutil.copyfile(ROOT/'experiments/r21_connected_evidence/graph_fragments.py',up/'graph_fragments.py')
    report=dict(status='PREPARED_QUERY_ONLY',utc=utc(),seconds=time.monotonic()-start,queries=12,spectra=36,query_columns=COLS,
        selected_rows=sorted(wanted),aliases=audit,blocked_key_hashes=len(blocked),selection_sha256=sha(HERE/'selection.json'),
        source_train_sha256=read(R27/'prepared_manifest.json')['source_train_sha256'] if 'source_train_sha256' in read(R27/'prepared_manifest.json') else sha(ROOT/'data/train.parquet'),
        files={p.name:sha(p) for p in up.iterdir() if p.is_file()},confirmation_queries_read=False,answers_exported=False)
    save(HERE/'preparation.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ['files','selected_rows','aliases','query_columns']},indent=2),flush=True)

if __name__=='__main__':main()
