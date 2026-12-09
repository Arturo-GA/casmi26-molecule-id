"""Verify RRC2, freeze blind inputs, score one query at a time and evaluate."""

from collections import Counter
from pathlib import Path
import os
import sys
from time import monotonic

import numpy as np
import pandas as pd
import torch
from filelock import FileLock


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = ROOT/'research_wide/leaders_1208/above_0531/rrc2'
EXP64 = ROOT/'exp64'
EXP19 = ROOT/'exp19/run/blind'
MFSA = ROOT/'exp29'
EXP77 = ROOT/'exp77'
ROWS = HERE/'per_query'
MODES = ('actual','donor')
BATCH = 20
cache_folder = HERE/'numba_cache'
cache_folder.mkdir(exist_ok=True)
os.environ.setdefault('NUMBA_CACHE_DIR',str(cache_folder))
sys.path[:0] = [str(ASSETS),str(EXP64)]
from compare_layers import PANELS, csv_keys, digest, key, rank, read, seal, summarize
import rrc_feat as features
import rrc_model as upstream


def load_model():
    root = read(ASSETS/'rrc_config.json')
    files = dict((name,h) for h,name in (l.split() for l in (ASSETS/'MANIFEST.sha256').read_text().splitlines() if l))
    if any(digest(ASSETS/name)!=h for name,h in files.items()):
        raise ValueError('An original RRC2 asset changed')
    if root['scope']!='S1' or root['layout']!=[features.FA,features.FE,features.FP,features.FG]:
        raise ValueError('Unexpected RRC2 layout')
    if not features.warmup():
        raise RuntimeError('The original Numba fragment enumerator is required')
    nets = []
    for checkpoint in root['ckpts']:
        net = upstream.RRC(h=root['hid'])
        net.load_state_dict(torch.load(ASSETS/checkpoint,map_location='cpu',weights_only=True))
        nets.append(net.eval())
    return nets,root,files


@torch.inference_mode()
def rrc_scores(nets,molecules,spectra):
    matrix = np.zeros((len(nets),len(molecules)),dtype=np.float64)
    for spectrum in spectra:
        for i in range(0,len(molecules),BATCH):
            pairs = [features.pair_features(m,spectrum) for m in molecules[i:i+BATCH]]
            batch = upstream.collate(pairs)
            for seed,net in enumerate(nets):
                matrix[seed,i:i+len(pairs)] += net(batch).numpy()
    matrix /= len(spectra)
    mean,std = matrix.mean(axis=1,keepdims=True),matrix.std(axis=1,keepdims=True)
    return ((matrix-mean)/np.maximum(std,1e-12)).mean(axis=0)


def selftest(nets,cfg,files):
    cases = read(ASSETS/cfg['selftest'])['cases']
    errors = []
    for c in cases:
        spectra = [features.prep_spectrum(**s) for s in c['spectra']]
        observed = rrc_scores(nets,[features.Mol(s) for s in c['smiles']],spectra)
        error = float(np.max(np.abs(observed-np.asarray(c['scores']))))
        if error>2e-5:
            raise ValueError(f'Original RRC2 self-test failed: {c["molecule_id"]} {error}')
        errors.append(dict(case=c['molecule_id'],n=len(c['scores']),max_absolute_error=error))
    seal(HERE/'selftest.json',dict(assets=files,cases=errors,device='cpu',aggregation='mean_views_z_by_seed_mean_seeds'))
    print('Original RRC2 self-test',sum(x['n'] for x in errors),'scores; max error',max(x['max_absolute_error'] for x in errors),flush=True)


def external_paths():
    out = {p:ROOT/q/'blind/casmi_blind_panel.parquet' for p,(q,_) in PANELS.items()}
    out['mfsa'] = MFSA/'blind/casmi_blind_panel.parquet'
    out['exp77'] = ROOT/'exp72/acantha_positive/blind/casmi_blind_panel.parquet'
    return out


def pin(path,sources,expected=None):
    observed = digest(path)
    if expected is not None and observed!=expected:
        raise ValueError(f'Exp79 input changed: {path}')
    sources[path.relative_to(ROOT).as_posix()] = observed
    return path


def mapped_rank(path,sources,expected):
    frame = pd.read_parquet(pin(path,sources,expected))
    return {mid:part.to_dict('records') for mid,part in frame.groupby('molecule_id')}


def actual_scans(path,sources):
    source = read(path.with_name('blind_manifest.json'))
    return pd.read_parquet(pin(path,sources,source['sha256'])).to_dict('records')


def views_by_id(rows):
    return {r['spectrum_id']:r for r in rows}


def donors(rows,external=None):
    choices = rows if external is None else external
    output = {}
    for target in rows:
        possible = [v for v in choices if v['molecule_id']!=target['molecule_id'] and v['adduct']==target['adduct']]
        if possible:
            best = min(possible,key=lambda r:(abs(r['precursor_mz']-target['precursor_mz']),r['spectrum_id']))
            output[target['spectrum_id']] = best['spectrum_id']
    return output


def candidate_case(native,smiles,fresh,protected):
    ice = {r['metric_key']:int(r['rank_high']) for r in fresh if r['score']>0 and r['rank_high']<=25}
    extras = {r['metric_key']:r['smiles'] for r in fresh if r['metric_key'] in ice and r['metric_key'] not in native}
    extra_keys = [k for k in extras if k not in smiles]
    if any(k not in smiles for k in native):
        raise ValueError('Missing an original candidate representation')
    return dict(base=native,universe=[[k,smiles[k]] for k in native]+[[k,extras[k]] for k in extra_keys],
                ice=ice,protected=protected)


def prepare(cfg):
    sources = {}
    paths = external_paths()
    spectra = {panel:actual_scans(path,sources) for panel,path in paths.items()}
    inputs = read(EXP64/'freeze.json')
    exp64 = read(pin(EXP64/'blind.json',sources,inputs['blind']))
    exp19 = read(EXP19/'prediction_freeze.json')
    cases, donor_ids = {},{}
    for panel,(_,replay) in PANELS.items():
        folder = ROOT/replay
        prior = read(folder/'replay_audit.json')
        base_file = pin(folder/'replay_ranked.csv',sources,prior['final_sha'])
        evidence = pd.read_parquet(pin(folder/'frozen_candidate_evidence.parquet',sources,
                                      inputs['inputs'][(folder/'frozen_candidate_evidence.parquet').relative_to(ROOT).as_posix()]),
                                   columns=['molecule_id','smiles','metric_key','library_max'])
        lib = evidence.groupby('molecule_id').library_max.max().fillna(0.).to_dict()
        mapped = dict(zip(evidence.smiles,evidence.metric_key))
        original = csv_keys(base_file,mapped)
        rows = pd.read_csv(base_file,keep_default_na=False,dtype=str).set_index('molecule_id').smiles.to_dict()
        pinned = exp19['panels'][panel]['files']
        isdb = mapped_rank(EXP19/panel/'isdb_ranked.parquet',sources,pinned['isdb_ranked.parquet'])
        fresh = mapped_rank(EXP19/panel/'fresh_ranked.parquet',sources,pinned['fresh_ranked.parquet'])
        cases[panel] = {}
        for mid,item in exp64[panel].items():
            final = item['actual']['frnet_ice_tail']
            if original[mid]!=item['baseline']:
                raise ValueError(f'Exp64 original key order differs in {panel}')
            native = dict(reversed(list(zip(original[mid],rows[mid].split(';'),strict=True))))
            smi = {r['metric_key']:r['smiles'] for r in isdb.get(mid,[]) if r['metric_key'] in final}
            smi.update(native)
            cases[panel][mid] = candidate_case(final,{k:v for k,v in smi.items() if k in final},fresh.get(mid,[]),
                                                bool(lib.get(mid,0.)>=cfg['lib_tau'] or item['protected'] or final[0]!=original[mid][0]))
        donor_ids[panel] = donors(spectra[panel])
    full = read(MFSA/'local_control/full1_freeze.json')
    mfsa_path = pin(MFSA/'local_control/full1_pool_top25.csv',sources,full['artifacts']['full1_pool_top25.csv'])
    mfsa = pd.read_csv(mfsa_path,dtype=str,keep_default_na=False).set_index('molecule_id').smiles
    freeze = read(MFSA/'exp19_full/freeze.json')
    if freeze['panel']!=digest(paths['mfsa']):
        raise ValueError('MFSA fresh window comes from a different panel')
    mfsa_fresh = mapped_rank(MFSA/'exp19_full/fresh.parquet',sources,freeze['artifacts']['fresh.parquet'])
    cases['mfsa'] = {}
    for mid,value in mfsa.items():
        by_key = {key(s):s for s in value.split(';') if s}
        cases['mfsa'][mid] = candidate_case(list(by_key),by_key,mfsa_fresh.get(mid,[]),False)
    donor_ids['mfsa'] = donors(spectra['mfsa'])
    proof = read(EXP77/'blind_freeze.json')
    r = read(pin(EXP77/'full1_blind.json',sources,proof['assets']['full1_blind.json']))
    fresh = mapped_rank(EXP77/'actual_ice.parquet',sources,proof['assets']['actual_ice.parquet'])
    mid = r['molecule_id']
    ordered = r['by_source']['all_pubchem_and_main_pool']['ordered']
    native = [k for k,_ in ordered[:25]]
    info = read(pin(EXP77/'compact_blind.json',sources,proof['assets']['compact_blind.json']))['donor_receipt']
    if info['input_sha256']!=digest(paths['myco']):
        raise ValueError('Exp77 donor did not originate in the frozen Myco fixture')
    donor_ids['exp77'] = {spectra['exp77'][0]['spectrum_id']:info['spectrum_id']}
    for n in (100,250):
        by_key = {k:v[-1] for k,v in ordered[:n]}
        event = candidate_case(native,{k:by_key[k] for k in native},fresh[mid],False)
        event['universe'] = list(by_key.items())
        cases[f'exp77_top{n}'] = {mid:event}
    if [len(cases[p]) for p in (*PANELS,'mfsa')]!=[43,200,51,40]:
        raise ValueError('Frozen replay counts differ')
    seal(HERE/'schedule.json',dict(sources=sources,cases=cases,donors=donor_ids,protocol=digest(HERE/'PROTOCOL.md'),
                                  selftest=digest(HERE/'selftest.json')))
    print('Scheduled cases', {p:len(c) for p,c in cases.items()},flush=True)


def unique(proposals):
    if not proposals:
        return None
    best = max(proposals.values())
    tied = [k for k,v in proposals.items() if abs(v-best)<=1e-12]
    return tied[0] if len(tied)==1 else None


def decisions(case,scores):
    before = case['base']
    if not before or len(scores)!=len(case['universe']):
        return dict(head=before,tail=before,ranks={},state='incomplete')
    values = dict(zip([k for k,_ in case['universe']],map(float,scores),strict=True))
    if not np.isfinite(list(values.values())).all():
        return dict(head=before,tail=before,ranks={},state='incomplete')
    ranks = pd.Series(values).rank(ascending=False,method='max').astype(int).to_dict()
    head = unique({k:values[k] for k in before}) if not case['protected'] else None
    if head not in before[1:3]:
        head = None
    tails = {k:1/(10+i)+1/(10+ranks[k]) for k,i in case['ice'].items()
             if k not in before and i<=5 and k in ranks and ranks[k]<=5 and values[k]>values[before[-1]]}
    tail = unique(tails)
    return dict(head=[head]+[k for k in before if k!=head] if head else before,
                tail=before[:24]+[tail] if tail else before,ranks=ranks,state='complete')


def spectrum(row,peaks):
    ce = np.asarray(row['collision_energy_ev'],dtype=float).reshape(-1)
    usable = ce[np.isfinite(ce)]
    return features.prep_spectrum(peaks['ms2_mzs'],peaks['ms2_normalized_intensities'],row['precursor_mz'],
                                  row['adduct'],row['instrument_type'],float(usable.mean()) if len(usable) else None)


def handle_case(nets,cache,case,views,by_donor,selected):
    paired = []
    for row in views:
        observed = spectrum(row,row)
        if observed is None:
            continue
        donor = by_donor.get(selected.get(row['spectrum_id']))
        substituted = spectrum(row,donor) if donor is not None else None
        if substituted is None:
            return {'actual':decisions(case,[]),'donor':decisions(case,[]),'ice_only':case['base'],'views':0,'reason':'no_paired_scan'}
        paired.append((observed,substituted))
    molecules = [cache.get(s) for _,s in case['universe']]
    if not paired or not molecules or any(m is None for m in molecules):
        return {'actual':decisions(case,[]),'donor':decisions(case,[]),'ice_only':case['base'],'views':len(paired),
                'reason':'no_paired_scan_or_unreadable_candidate','invalid_candidates':sum(m is None for m in molecules)}
    base = case['base']
    ice = unique({k:-i for k,i in case['ice'].items() if k not in base and i<=5}) if base else None
    out = {mode:decisions(case,rrc_scores(nets,molecules,[r[i] for r in paired])) for i,mode in enumerate(MODES)}
    return dict(out,ice_only=base[:24]+[ice] if ice else base,views=len(paired),reason='complete')


def score_all(nets,limit=None):
    schedule = HERE/'schedule.json'
    config = read(schedule)
    if digest(HERE/'PROTOCOL.md')!=config['protocol'] or any(digest(ROOT/p)!=h for p,h in config['sources'].items()):
        raise ValueError('An Exp79 blind input changed following its seal')
    ROWS.mkdir(exist_ok=True)
    cache = features.MolCache(cap=2500)
    spectra = {p:pd.read_parquet(s).to_dict('records') for p,s in external_paths().items()}
    files = {}
    work = 0
    stamp = {'schedule':digest(schedule),'code':digest(Path(__file__)),'selftest':digest(HERE/'selftest.json')}
    for panel,group in config['cases'].items():
        alias = 'exp77' if panel.startswith('exp77') else panel
        donor_lookup = views_by_id(spectra['myco'] if alias=='exp77' else spectra[alias])
        for mid,case in group.items():
            target = ROWS/f'{panel}_{mid}.json'
            if target.is_file():
                saved = read(target)
                if saved['input']!=stamp:
                    raise ValueError(f'Resumable receipt differs: {target}')
            else:
                if limit is not None and work>=limit:
                    return
                start = monotonic()
                views = [row for row in spectra[alias] if row['molecule_id']==mid]
                out = handle_case(nets,cache,case,views,donor_lookup,config['donors'][alias])
                seal(target,dict(input=stamp,panel=panel,molecule_id=mid,results=out))
                work+=1
                print(panel,mid,out['reason'],len(case['universe']),f'{monotonic()-start:.2f}s',flush=True)
            files[target.name] = digest(target)
    seal(HERE/'prediction_freeze.json',dict(inputs=stamp,predictions=files))


def evaluate():
    proof = read(HERE/'prediction_freeze.json')
    config = read(HERE/'schedule.json')
    if (digest(HERE/'schedule.json')!=proof['inputs']['schedule'] or digest(Path(__file__))!=proof['inputs']['code']
            or any(digest(ROWS/f)!=h for f,h in proof['predictions'].items())):
        raise ValueError('Frozen Exp79 decisions changed before evaluating')
    truth = {p:{r['molecule_id']:r for r in read(ROOT/q/'labels.json')} for p,(q,_) in PANELS.items()}
    truth['mfsa'] = {r['molecule_id']:r for r in read(MFSA/'labels.json')}
    custody = ROOT/'exp72/acantha_positive/custody/labels.json'
    if digest(custody)!=read(custody.with_name('manifest.json'))['labels_sha256']:
        raise ValueError('Exp77 label custody changed')
    truth['exp77_top100'] = truth['exp77_top250'] = {r['molecule_id']:r for r in read(custody)}
    outcomes, paired = {},[]
    for panel,cases in config['cases'].items():
        panel_rows = []
        for mid,case in cases.items():
            label = truth[panel][mid]
            exact = label['truth_metric_key']
            item = read(ROWS/f'{panel}_{mid}.json')['results']
            row = dict(panel=panel,molecule_id=mid,name=label['name'],base=rank(case['base'],exact),coverage=item['reason'])
            for mode in MODES:
                record = item[mode]
                row[mode+'_forward'] = record['ranks'].get(exact,0)
                for direction in ('head','tail'):
                    row[f'{mode}_{direction}'] = rank(record[direction],exact)
                    row[f'{mode}_{direction}_changed'] = record[direction]!=case['base']
            row['ice_only'] = rank(item['ice_only'],exact)
            row['ice_only_changed'] = item['ice_only']!=case['base']
            panel_rows.append(row)
        frame = pd.DataFrame(panel_rows)
        paired.extend(panel_rows)
        comparisons = {}
        for mode in ('actual_head','donor_head','actual_tail','donor_tail','ice_only'):
            comparison = pd.DataFrame(dict(original_rank=frame.base,final_rank=frame[mode],insertions=frame[mode+'_changed']))
            stats = summarize(comparison)
            stats['first_gained'] = int((comparison.original_rank.ne(1)&comparison.final_rank.eq(1)).sum())
            stats['first_lost'] = int((comparison.original_rank.eq(1)&comparison.final_rank.ne(1)).sum())
            comparisons[mode] = stats
        outcomes[panel] = dict(coverage=frame.coverage.value_counts().to_dict(),comparisons=comparisons,
                               forward={mode:{'ranks':frame[mode+'_forward'].tolist(),'mrr25':float((1/frame[mode+'_forward'].where(frame[mode+'_forward'].between(1,25),np.inf)).mean())} for mode in MODES})
        print(panel,{k:round(v['delta_mrr'],6) for k,v in comparisons.items()},flush=True)
    pd.DataFrame(paired).to_csv(HERE/'paired.csv',index=False)
    seal(HERE/'results.json',dict(freeze=digest(HERE/'prediction_freeze.json'),panels=outcomes))


def run(mode):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with FileLock(str(HERE/'run.lock'),timeout=0):
        nets,cfg,files = load_model()
        selftest(nets,cfg,files)
        if mode=='selftest':
            return
        if not (HERE/'schedule.json').is_file():
            prepare(cfg)
        score_all(nets,limit=2 if mode=='smoke' else None)
        if mode=='all':
            evaluate()


if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in {'selftest','smoke','all'}:
        raise SystemExit('Use one of: selftest, smoke, all')
    run(sys.argv[1])
