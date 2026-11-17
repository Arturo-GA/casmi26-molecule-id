"""Audit only INDEX geometry and publish a bounded future range plan; no arrays."""
import hashlib,json,math,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;CPU0=time.process_time()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
index=json.loads((HERE/'data/INDEX.json').read_text());spec=index['collections']['pubchem']
manifest=json.loads((HERE/'data/MANIFEST_FP_V1.json').read_text())
assert sha(HERE/'data/INDEX.json')==manifest['files']['INDEX.json']['sha256']
for file,record in index['containers'].items():
    assert record==manifest['files'][file],'Inconsistent container declarations'
ranges=[];occupied={}
def append(column,record,global_row=None):
    assert record['order']=='C' and len(record['shape'])==1
    dtype=np.dtype(record['dtype']);assert not dtype.hasobject
    length=math.prod(record['shape'])*dtype.itemsize;start=record['offset'];end=start+length
    assert 0<=start<=end<=index['containers'][record['file']]['bytes']
    row={'column':column,'container':record['file'],'byte_start':start,'byte_end_exclusive':end,
         'bytes':length,'dtype':dtype.str,'shape':record['shape'],'source_row_start':global_row}
    ranges.append(row);occupied.setdefault(record['file'],[]).append((start,end,column))
append('formula_dictionary',spec['formula_dictionary'])
row=0
for part in spec['parts']:
    assert part['start']==row and part['rows']>0
    for name,dtype in (('formula_ids','<u4'),('status','|u1')):
        r=part['arrays'][name];assert r['dtype']==dtype and r['shape']==[part['rows']]
        append(name,r,row)
    row+=part['rows']
assert row==spec['rows']==105875489
for file,rs in occupied.items():
    ordered=sorted(rs)
    assert all(a[1]<=b[0] for a,b in zip(ordered,ordered[1:])), 'Overlapping annotation ranges'
    for part in spec['parts']:
        for name in ('word_mask','word_off','words'):
            r=part['arrays'][name]
            if r['file']!=file:continue
            start=r['offset'];end=start+math.prod(r['shape'])*np.dtype(r['dtype']).itemsize
            assert all(end<=a or start>=b for a,b,_ in ordered), 'Annotation overlaps fingerprint payload'
totals={column:sum(r['bytes'] for r in ranges if r['column']==column) for column in ('formula_dictionary','formula_ids','status')}
out={'status':'METADATA_GEOMETRY_PASS_NO_ARRAYS_READ','rows':row,'parts':len(spec['parts']),
     'raw_uncompressed_annotations':True,'requires_fingerprint_words':False,'ranges':ranges,
     'column_bytes':totals,'dict_plus_ids_bytes':totals['formula_dictionary']+totals['formula_ids'],
     'dict_ids_status_bytes':sum(totals.values()),'containers':index['containers'],
     'no_inverse_index_needed_for_full_id_column_scan':True,
     'semantic_definition_row_alignment_verified':False,
     'source_declarations':'FILE_DESCRIPTIONS calls these lossless base-tier formula/status annotations. FORMULA_COUNTS defines raw RDKit formulas separately, without an explicit builder link to the packed dictionary/IDs.',
     'not_an_authorization':'Do not fetch these ranges under the current30MiB protocol; future budget/protocol required.',
     'source_sha256':{n:sha(HERE/'data'/n) for n in ('INDEX.json','MANIFEST_FP_V1.json','FILE_DESCRIPTIONS.json','FORMULA_COUNTS.json','fingerprint_index.py')},
     'code_sha256':sha(Path(__file__)),'cpu_seconds':time.process_time()-CPU0,'target_rows_read':0}
(HERE/'FORMULA_RANGE_PLAN.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:out[k] for k in ('status','rows','parts','column_bytes','dict_plus_ids_bytes','dict_ids_status_bytes','cpu_seconds')}))
