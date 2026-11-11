"""Label-free R0..R5 retrieval. No answer files are imported or read."""
from common import *
CFG=read(HERE/'technical_config.json');RC=CFG['retrieval'];POLICIES=('R0','R1','R2','R3','R4','R5')
def tie(mid,smi):return h('20102:'+mid+':'+smi)
def retrieve(cat,masses,order,neutrals,mid):
    def window(values,ppm):
        result=set()
        for v in values:
            a=np.searchsorted(masses,v*(1-ppm*1e-6),side='left');b=np.searchsorted(masses,v*(1+ppm*1e-6),side='right')
            result.update(map(int,order[a:b]))
        return result
    center=float(np.median(neutrals));original=window([center],10)
    records={};allsets={};water=RC['water_mass']
    for name,ppm,wet in [('R0',10,False),('R1',10,False),('R2',25,False),('R3',50,False),('R4',25,True),('R5',50,True)]:
        normal=original if name=='R0' else window(neutrals,ppm)|original
        hydrated=window([x+water for x in neutrals],ppm) if wet else set()
        pool=normal|hydrated
        def errors(i):
            m=cat[i]['mass'];direct=min(abs(m-x)/x*1e6 for x in neutrals);loss=min(abs(m-x-water)/(x+water)*1e6 for x in neutrals)
            return direct,loss
        def priority(i):
            a,b=errors(i)
            return (0 if i in original else 1 if i in normal else 2,abs(cat[i]['mass']-center)/center*1e6 if i in original else a/ppm if i in normal else b/ppm,tie(mid,cat[i]['smiles']))
        kept=sorted(pool,key=priority)[:RC['max_candidates']]
        # Hash shuffle is invariant to input catalogue/query order.
        kept.sort(key=lambda i:tie(mid,cat[i]['smiles']))
        allsets[name]=set(kept);rows=[]
        for i in kept:
            a,b=errors(i);rows.append(dict(index=i,smiles=cat[i]['smiles'],direct_ppm=a,water_ppm=b,mass_error_ppm=min(a,b) if wet else abs(cat[i]['mass']-center)/center*1e6 if name=='R0' else a,origin='original' if i in original else 'direct' if i in normal else 'water',tie=tie(mid,cat[i]['smiles'])))
        records[name]=dict(candidates=rows,uncapped_count=len(pool),truncated=max(0,len(pool)-len(kept)))
    assert all(allsets['R0']<=allsets[n] for n in POLICIES)
    return dict(neutral_masses=neutrals,policies=records)
def main():
    start=time.monotonic();assert not (HERE/'retrieval.json').exists()
    cat=read(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json');order=np.argsort([m['mass'] for m in cat],kind='stable');masses=np.array([cat[i]['mass'] for i in order])
    frame=pq.read_table(HERE/'inputs/queries.parquet',use_threads=False).to_pylist();groups=collections.defaultdict(list)
    for row in frame:groups[row['molecule_id']].append(float(row['precursor_mz'])-AD[row['adduct']])
    result={mid:retrieve(cat,masses,order,groups[mid],mid) for mid in read(HERE/'inputs/query_ids.json')}
    # Actual permutation check, all policies on five anonymous queries.
    perm=np.random.default_rng(20102).permutation(len(cat));shuf=[cat[i] for i in perm];order2=np.argsort([m['mass'] for m in shuf],kind='stable');m2=np.array([shuf[i]['mass'] for i in order2])
    for mid in list(result)[:5]:
        check=retrieve(shuf,m2,order2,list(reversed(groups[mid])),mid)
        for n in POLICIES:assert [r['smiles'] for r in check['policies'][n]['candidates']]==[r['smiles'] for r in result[mid]['policies'][n]['candidates']]
    save(HERE/'retrieval.json',result)
    audit=dict(status='PASS',labels_read=False,queries=len(result),catalogue=len(cat),catalogue_sha256=sha(ROOT/'experiments/r6_multiview_transfer_gpu/upload/molecules.json'),seconds=time.monotonic()-start,permutation_checks=30,
        config_sha256=sha(HERE/'technical_config.json'),policies={n:dict(mean_pool=float(np.mean([len(r['policies'][n]['candidates']) for r in result.values()])),empty=sum(not r['policies'][n]['candidates'] for r in result.values()),truncated_queries=sum(r['policies'][n]['truncated']>0 for r in result.values())) for n in POLICIES})
    save(HERE/'retrieval_audit.json',audit);print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
