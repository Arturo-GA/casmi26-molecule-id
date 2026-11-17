"""Public metadata only. Never reads target identities, models or spectra."""
import ast, hashlib, json, sys, time
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/pubchem_membership_20261116'))
import check_membership as limits
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
CPU0,WALL0=time.process_time(),time.monotonic()
def save(name,value):(HERE/name).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def source_strings(text):
    yield text
    try:tree=ast.parse(text)
    except SyntaxError:return
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and '\n' in node.value:
            yield node.value
def main():
    lim=limits.resource_limits()
    nbpath=ROOT/'submissions/public_best_20261116/selected_source/casmi26-0-492-test-set-network-rerank.ipynb'
    nb=json.loads(nbpath.read_text(encoding='utf-8'));snippets=[]
    for cell_index,cell in enumerate(nb['cells']):
        src=cell.get('source',[]);src=''.join(src) if isinstance(src,list) else src
        for block_index,block in enumerate(source_strings(src)):
            lines=block.splitlines()
            for i,line in enumerate(lines):
                if len(line)>1000:continue
                if any(token in line for token in ('pc_mass.npy','pc_off.npy','pc_smiles.npy','sha256_head_tail')):
                    snippets.append({'cell':cell_index,'block':block_index,'line_1based':i+1,
                        'excerpt':'\n'.join(lines[max(0,i-7):min(len(lines),i+9)])})
    save('SOURCE_EXCERPTS.json',{'path':str(nbpath.relative_to(ROOT)),'sha256':limits.digest(nbpath),'snippets':snippets})
    api=KaggleApi();api.authenticate();ref='dmitriigluzdov/casmi26-pubchem-popularity-prior'
    with api.build_kaggle_client() as client:
        q=ApiGetDatasetRequest();q.owner_slug='dmitriigluzdov';q.dataset_slug='casmi26-pubchem-popularity-prior'
        meta=client.datasets.dataset_api_client.get_dataset(q)
        assert meta.current_version_number==13,'Current version changed; do not substitute'
        files=[];token=None
        while True:
            response=api.dataset_list_files(ref,page_token=token,page_size=100)
            files.extend({'name':f.name,'bytes':f.total_bytes} for f in response.files or [])
            token=response.next_page_token
            if not token:break
        record={'dataset':ref,'version':13,'id':meta.id,'license':meta.license_name,
                'description':getattr(meta,'description',None),'files':files,'checked_utc':limits.utc(),
                'protocol_sha256':limits.digest(HERE/'PROTOCOL.txt'),'code_sha256':limits.digest(Path(__file__)),
                'resources':{'cpu_seconds':time.process_time()-CPU0,'wall_seconds':time.monotonic()-WALL0,
                             **limits.memory(),**lim}}
        save('INVENTORY.json',record)
    print(json.dumps({'version':13,'file_count':len(files),'source_snippets':len(snippets),
          'small_build_or_manifest_files':[f for f in files if f['bytes']<2_000_000 and
              any(k in f['name'].lower() for k in ('manifest','readme','build','tier','aligned'))],
          'index_files':[f for f in files if any(k in f['name'].lower() for k in ('pc_mass.npy','pc_off.npy','pc_smiles.npy','pc_ik14.npy','formula'))],
          'resources':record['resources']}),flush=True)
if __name__=='__main__':main()
