"""Build and score a technical single-spectrum replay before reading its held-out label."""

from collections import Counter
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BLIND = ROOT/'exp72/acantha_positive/blind/casmi_blind_panel.parquet'
CATALOGUE = ROOT/'research_wide/catalogue_inputs'
PUBCHEM_TOOLS = ROOT/'exp62/native_mfsa'
COMPACT = ROOT/'exp19/catalogue_cache/bank_full'
REPO = Path('C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id')
MANIFEST = BLIND.with_name('blind_manifest.json')


def read(path):
    return json.loads(path.read_bytes())


def hash_file(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def save(name,value):
    path = HERE/name
    data = (json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf8')
    if path.is_file():
        if path.read_bytes()!=data:
            raise ValueError(f'Frozen object changed: {name}')
        return
    staging = path.with_suffix('.tmp')
    staging.write_bytes(data)
    staging.replace(path)


def input_panel():
    data = pd.read_parquet(BLIND)
    receipt = read(MANIFEST)
    if (receipt['sha256']!=hash_file(BLIND) or receipt['molecules']!=1 or receipt['spectra']!=1
            or len(data)!=1 or data.adduct.iat[0]!='[M+H]+'):
        raise ValueError('Expected exactly the frozen protonated spectrum')
    return data,receipt


def fetch_catalogue():
    sys.path[:0] = [str(PUBCHEM_TOOLS),str(ROOT/'baseline')]
    import pubchem_window as transport
    from blind_pc_fetch import search, verified_masses
    from score_fpnet import chem

    data,stamp = input_panel()
    target = float(chem.neutral_mass(data.precursor_mz,data.adduct)[0])
    if not np.isfinite(target) or target<=0:
        raise ValueError('The neutral precursor could not be measured')
    mount = read(transport.MOUNT)
    by_file = {Path(row['path']).name:row for row in mount
               if '/casmi26-pubchem-popularity-prior/casmi26-pubchem-tier/' in row['path']}
    masses = verified_masses(CATALOGUE/'casmi26-pubchem-tier/pc_mass.npy',by_file['pc_mass.npy'])
    lo,hi = search(masses,target)
    transport.HERE = HERE
    receipts = []
    records = []
    if hi>lo:
        off, store = 'pc_off.npy','pc_smiles.npy'
        n,dtype,prefix = transport.source(off,by_file[off],receipts)
        if n!=len(masses)+1 or dtype!=np.dtype('<i8'):
            raise ValueError('Frozen PubChem mass and offsets differ')
        raw = transport.interval(off,prefix+lo*8,prefix+(hi+1)*8,by_file[off]['bytes'],receipts)
        offsets = np.frombuffer(raw,dtype=dtype)
        count,dtype,prefix = transport.source(store,by_file[store],receipts)
        if (len(offsets)!=hi-lo+1 or np.any(np.diff(offsets)<0) or dtype!=np.dtype('uint8')
                or offsets[0]<0 or offsets[-1]>count):
            raise ValueError('Frozen PubChem offsets are invalid')
        content = transport.interval(store,prefix+int(offsets[0]),prefix+int(offsets[-1]),by_file[store]['bytes'],receipts)
        relative = offsets-offsets[0]
        for i,(a,b) in enumerate(zip(relative[:-1],relative[1:],strict=True),lo):
            records.append(('core',i,float(masses[i]),content[a:b].decode('ascii')))
    aux_files = {}
    for tier in ('delta','growth'):
        path = CATALOGUE/f'{tier}_pubchem_tier.csv'
        ref, = [row for row in mount if row['path'].endswith('/'+path.name)]
        observed = hash_file(path)
        if not ref['full'] or observed!=ref['sha256']:
            raise ValueError(f'Frozen supplementary source changed: {tier}')
        aux_files[tier] = observed
        frame = pd.read_csv(path,usecols=['mass','smiles'])
        values = frame.mass.to_numpy()
        if not np.all(values[1:]>=values[:-1]):
            raise ValueError(f'Unordered supplementary mass array: {tier}')
        start,stop = search(values,target)
        records.extend((tier,i,float(values[i]),frame.smiles.iat[i]) for i in range(start,stop))
    pool_path = CATALOGUE/'casmi26-v2-pool/pool_meta.parquet'
    prior = read(ROOT/'exp29/local_control/full1_freeze.json')
    if hash_file(pool_path)!=prior['sources']['pool']['sha256']:
        raise ValueError('Main pool differs from Exp29')
    pool = pd.read_parquet(pool_path,columns=['mass','smiles'])
    delta = (pool.mass-target).abs()
    rows = pool.loc[delta.le(target*1e-5)]
    ppm = 10
    if not len(rows):
        ppm = 30
        rows = pool.loc[delta.le(target*3e-5)]
    records.extend(('main_pool',i,float(mass),s) for i,mass,s in rows.itertuples())
    destination = HERE/'catalogue.parquet'
    frame = pd.DataFrame(records,columns=['source','source_row','catalogue_mass','smiles'])
    frame.to_parquet(destination,index=False)
    save('catalogue_freeze.json',dict(panel=stamp,neutral_mass=target,pool_ppm=ppm,
                                     source_counts=frame.groupby('source').size().to_dict(),core_spans=[lo,hi],
                                     source_receipts=receipts,auxiliary_sha256=aux_files,
                                     pool_sha256=prior['sources']['pool']['sha256'],mounted=hash_file(transport.MOUNT),
                                     catalogue=hash_file(destination),protocol=hash_file(HERE/'PROTOCOL.md')))
    print('Exact candidate windows',frame.groupby('source').size().to_dict(),flush=True)


def fp_logits(bank,fpnet,data):
    single,merged = fpnet.view_items(data)
    return .5*(bank.logits(single).mean(axis=0)+bank.logits(merged).mean(axis=0))


def predict_full1():
    os.environ.setdefault('NUMBA_CACHE_DIR',str(HERE/'numba_cache'))
    sys.path[:0] = [str(PUBCHEM_TOOLS),str(ROOT/'baseline')]
    import torch
    import score_fpnet as fpnet
    import blind_pc_rank as fixed

    torch.set_num_threads(2)
    cert = read(HERE/'catalogue_freeze.json')
    path = HERE/'catalogue.parquet'
    data,stamp = input_panel()
    if hash_file(path)!=cert['catalogue'] or cert['panel']!=stamp or hash_file(HERE/'PROTOCOL.md')!=cert['protocol']:
        raise ValueError('Frozen Exp77 catalogue inputs changed')
    baseline = read(ROOT/'exp29/local_control/full1_freeze.json')['sources']
    for name,p in (('bits',fpnet.BITS),('model',fpnet.CHECKPOINT)):
        if hash_file(p)!=baseline[name]['sha256']:
            raise ValueError(f'Full1 {name} differs from the Exp29 input')
    frame = pd.read_parquet(path,columns=['source','source_row','smiles'])
    catalog = list(frame.loc[frame.source.ne('main_pool')].itertuples(index=False,name=None))
    pool = list(frame.loc[frame.source.eq('main_pool')].itertuples(index=False,name=None))
    model = fpnet.load_bank()
    logits = fp_logits(model,fpnet,data)
    if not np.isfinite(logits).all():
        raise ValueError('Full1 did not produce a finite embedding')
    fixed.initialize()
    mid,arrays = fixed.rank_window((data.molecule_id.iat[0],logits,catalog,pool))
    if not arrays['all_pubchem_and_main_pool']['cutoff_count']:
        raise ValueError('The mixed catalogue has no unambiguous top candidate')
    save('full1_blind.json',dict(molecule_id=mid,by_source=arrays))
    np.save(HERE/'full1_logits.npy',logits,allow_pickle=False)
    save('full1_freeze.json',dict(catalogue=hash_file(HERE/'catalogue_freeze.json'),
                                lists=hash_file(HERE/'full1_blind.json'),logits=hash_file(HERE/'full1_logits.npy'),
                                ranker=hash_file(PUBCHEM_TOOLS/'blind_pc_rank.py'),source=baseline))
    print('Full1 candidate counts', {k:v['scored_connectivities'] for k,v in arrays.items()},flush=True)


def matched_donor(data):
    path = ROOT/'exp07/myco_panel/blind/casmi_blind_panel.parquet'
    receipt = read(path.with_name('blind_manifest.json'))
    if hash_file(path)!=receipt['sha256']:
        raise ValueError('Donor parquet changed')
    scans = pd.read_parquet(path)
    mass = data.precursor_mz.iat[0]
    eligible = scans.loc[scans.adduct.eq(data.adduct.iat[0]) & (scans.precursor_mz-mass).abs().gt(.03)].copy()
    if eligible.empty:
        return None,None
    eligible['gap'] = (eligible.precursor_mz-mass).abs()
    source = eligible.sort_values(['gap','spectrum_id'],kind='stable').iloc[0]
    converted = data.copy(deep=True)
    for col in ('ms2_mzs','ms2_normalized_intensities'):
        converted.at[converted.index[0],col] = source[col]
    return converted,dict(input_sha256=receipt['sha256'],spectrum_id=source.spectrum_id,target_precursor=float(mass),
                          donor_precursor=float(source.precursor_mz),adduct=source.adduct,absolute_difference=float(source.gap))


def predict_compact():
    os.environ.setdefault('NUMBA_CACHE_DIR',str(HERE/'numba_cache'))
    sys.path[:0] = [str(ROOT/'exp19/competition_candidate'),str(ROOT/'exp09/runtime')]
    from build import runtime_modules
    from packed_overlay import load_bank

    data,stamp = input_panel()
    main = HERE/'full1_blind.json'
    compact_receipt = read(COMPACT/'bank.json')
    if (hash_file(main)!=read(HERE/'full1_freeze.json')['lists'] or hash_file(COMPACT/'bank.json')
            !=read(ROOT/'exp19/competition_candidate/compact/full_cli_parity.json')['bank']):
        raise ValueError('Expected verified Full1 lists and Exp19 compact bank')
    runtime = {'__name__':'exp77_exp19_runtime','__file__':str(HERE/'compact.py')}
    body = runtime_modules()['runtime.py']
    exec(compile(body,runtime['__file__'],'exec'),runtime)
    idx = ROOT/'exp01/data'
    for name,sha in compact_receipt['source_catalogue'].items():
        if hash_file(idx/'ice'/name)!=sha:
            raise ValueError('Frozen parent catalogue changed')
    isdb_manifest = read(ROOT/'exp01/competition_candidate/isdb_manifest.json')
    for name,sha in isdb_manifest['index_sha256'].items():
        if not name.endswith('/complete.json') and hash_file(idx/name)!=sha:
            raise ValueError('Frozen ISDB index changed')
    parent = runtime['metadata'](idx/'ice')
    bank,valid,attempted = load_bank(COMPACT,parent,runtime,True)
    lotus = {mode:runtime['lotus'](idx,mode) for mode in ('pos','neg')}
    item = read(main)
    mid = item['molecule_id']
    selected = item['by_source']['all_pubchem_and_main_pool']
    smiles = [r[1][3] for r in selected['ordered'][:selected['cutoff_count']]]
    before = pd.DataFrame([[mid,';'.join(smiles)]],columns=['molecule_id','smiles'])
    donor,donor_receipt = matched_donor(data)
    output = dict(donor_receipt=donor_receipt,representation=smiles)
    for arm,views in (('actual',data),('donor',donor)):
        if views is None:
            output[arm] = dict(status='no_donor',candidate_list=smiles)
            continue
        queries = runtime['prepared_queries'](views,REPO)
        mass,modes = queries[mid]
        rows = parent.window(mass) if 'pos' in modes else np.array([],dtype=np.int64)
        rows = rows[parent.offset[rows+1]>parent.offset[rows]]
        status = dict(window_rows=len(rows),profiles=int(valid[rows].sum()),mass=float(mass),candidate_list=smiles)
        if not len(rows) or not valid[rows].all() or not attempted[rows].all():
            output[arm] = status | {'status':'abstained_ineligible_or_incomplete'}
            continue
        raw = runtime['rank_source'](queries,{'pos':bank})
        if len(raw)!=len(rows):
            raise ValueError('Compact prediction truncated the original window')
        fresh = runtime['by_identity'](raw)
        isdb = runtime['by_identity'](runtime['rank_source'](queries,lotus))
        ice_top = runtime['leaders'](fresh).get(mid)
        lotus_top = runtime['leaders'](isdb).get(mid)
        heads = {mid:lotus_top['smiles']} if ice_top and lotus_top and ice_top['metric_key']==lotus_top['metric_key'] else {}
        shared = runtime['consensus'](isdb,fresh)
        shared['key'] = shared.smiles.map(runtime['canonical'])
        ordered = shared.sort_values(['rank','key'])
        tails = [list(zip(g.key,g.smiles,strict=True)) for _,g in ordered.groupby('rank')]
        final,changes = runtime['promote'](before,heads,{mid:tails})
        output[arm] = status | dict(status='complete',ice_top=ice_top['metric_key'] if ice_top else None,
                                    isdb_top=lotus_top['metric_key'] if lotus_top else None,
                                    agreement=mid in heads,tail_evidence=[[key for key,_ in g] for g in tails],
                                    changes=changes.get(mid),candidate_list=final.smiles.iat[0].split(';'))
        fresh.to_parquet(HERE/f'{arm}_ice.parquet',index=False)
        isdb.to_parquet(HERE/f'{arm}_isdb.parquet',index=False)
    save('compact_blind.json',output)
    products = ['compact_blind.json','full1_blind.json','full1_freeze.json','catalogue_freeze.json','catalogue.parquet']
    products.extend(p.name for p in HERE.glob('*.parquet') if p.stem.endswith(('_ice','_isdb')))
    save('blind_freeze.json',dict(query=stamp['sha256'],bank=hash_file(COMPACT/'bank.json'),isdb=hash_file(ROOT/'exp01/competition_candidate/isdb_manifest.json'),
                                 assets={name:hash_file(HERE/name) for name in products},code=hash_file(Path(__file__)),
                                 rule=hash_file(HERE/'PROTOCOL.md')))
    print('Frozen Full1 + complete H+ analysis',[(m,output[m]['status']) for m in ('actual','donor')],flush=True)


def predict_atlas():
    os.environ.setdefault('NUMBA_CACHE_DIR',str(HERE/'numba_cache'))
    sys.path.insert(0,str(ROOT/'exp61'))
    import rank_atlas as atlas
    from prepare import PROTON, formula, key

    data,_ = input_panel()
    compact = read(HERE/'compact_blind.json')
    seal = read(HERE/'blind_freeze.json')
    if any(hash_file(HERE/name)!=value for name,value in seal['assets'].items()):
        raise ValueError('Frozen Exp77 predictions changed')
    initial = compact['actual']['candidate_list']
    formulas = [formula(s) for s in initial[:3]]
    majorities = [f for f,n in Counter(f for f,_ in formulas if f).items() if n>=2]
    neutral = float(data.precursor_mz.iat[0])-PROTON
    outcome = dict(status='no_unanimous_formula_gate',first_three=[f for f,_ in formulas],candidate_list=initial)
    if len(majorities)==1:
        f = majorities[0]
        mass = next(m for name,m in formulas if name==f)
        if abs(neutral-mass)<=max(.003,mass*15e-6):
            outcome.update(status='no_complete_local_atlas',formula=f)
            stem = f'{f}_pos.receipt.json'
            for folder in ('cache','extension','confirmation'):
                receipt = ROOT/'exp61/atlas'/folder/stem
                if not receipt.is_file() or read(receipt)['state']!='complete':
                    continue
                record = read(receipt)
                spectra = receipt.parent/record['rows']
                if hash_file(spectra)!=record['files'][record['rows']]:
                    raise ValueError('Cached Atlas formula changed')
                import torch
                torch.set_num_threads(2)
                fpnet = atlas.fingerprints.fpnet
                score = atlas.fingerprints.fingerprint_scorer(np.load(fpnet.BITS))
                donor,recorded = matched_donor(data)
                classifier = fpnet.load_bank()
                bank = atlas.profiles(record | {'rows':str(spectra.resolve())})
                outcome.update(status='complete',atlas_sha256=hash_file(receipt),donor_receipt=recorded)
                keys = [key(s) for s in initial]
                for arm,views in (('actual',data),('donor',donor)):
                    if views is None:
                        outcome[arm] = dict(candidate_list=initial,status='no_donor')
                        continue
                    observed = atlas.scores(bank,views,neutral+PROTON-1.5)
                    ranked = atlas.decide(observed,score,fp_logits(classifier,fpnet,views),dict(base=keys,smiles=initial))
                    pick = ranked['consensus']
                    outcome[arm] = dict(candidate_list=initial[:24]+[observed[pick][1]] if pick else initial,
                                        consensus=pick,prediction=ranked)
                break
    save('atlas_blind.json',outcome)
    save('final_blind_freeze.json',dict(prior=hash_file(HERE/'blind_freeze.json'),atlas=hash_file(HERE/'atlas_blind.json'),
                                      code=hash_file(Path(__file__)),rule=hash_file(HERE/'PROTOCOL.md')))
    print('Atlas decision',outcome['status'],flush=True)


if __name__=='__main__':
    {'catalogue':fetch_catalogue,'full1':predict_full1,'compact':predict_compact,'atlas':predict_atlas}[sys.argv[1]]()
