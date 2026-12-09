"""Post-hoc assessment of one Atlas recovery on frozen MFSA intermediate lists."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'exp61'))
import rank_atlas as atlas
from prepare import ADDUCT, PROTON, key, read, sha


def run():
    target_name = 'daphnepedunin H'
    control = ROOT / 'exp29/local_control'
    exp19 = ROOT / 'exp29/exp19_full'
    atlas_dir = ROOT / 'exp61'
    labels_path = ROOT / 'exp29/labels.json'
    manifest = ROOT / 'exp29/cohort_manifest.json'
    assert sha(labels_path) == read(manifest)['labels_sha256']
    label, = [label for label in read(labels_path) if label['name'] == target_name]
    mid, truth = label['molecule_id'], label['truth_metric_key']
    cohort = atlas_dir / 'cohort.json'
    original = read(cohort)['mfsa'][mid]
    seal = read(atlas_dir / 'extended_freeze.json')
    assert sha(cohort) == seal['cohort'] and sha(atlas_dir / 'rank_atlas.py') == seal['code']
    name = 'mfsa_' + mid + '.json'
    frozen_atlas = atlas_dir / 'extended' / name
    assert sha(frozen_atlas) == seal['files'][name]
    full1_rank = control / 'full1_pool_ranked.parquet'
    fresh_rank = exp19 / 'fresh.parquet'
    assert sha(full1_rank) == read(control / 'full1_freeze.json')['artifacts'][full1_rank.name]
    assert sha(fresh_rank) == read(exp19 / 'freeze.json')['artifacts'][fresh_rank.name]
    full1 = pd.read_parquet(full1_rank, filters=[('query_raw_key', '==', mid)]).sort_values('rank')
    fresh = pd.read_parquet(fresh_rank, filters=[('molecule_id', '==', mid)])
    fresh = fresh[fresh.rank_high <= 25].sort_values(['rank_high', 'metric_key']).drop_duplicates('metric_key')
    assert full1.source_smiles.map(key).tolist() == full1.metric_key.tolist()
    assert fresh.smiles.map(key).tolist() == fresh.metric_key.tolist()
    panel = ROOT / 'exp29/blind/casmi_blind_panel.parquet'
    assert sha(panel) == read(manifest)['blind']['sha256']
    views = pd.read_parquet(panel)
    logits, logit_receipt = atlas.fingerprints.load_logits('mfsa', panel, views)
    fp = atlas.fingerprints.fingerprint_scorer(np.load(atlas.fingerprints.fpnet.BITS))
    receipt_path = atlas.CACHE / f"{original['formula']}_{original['sign']}.receipt.json"
    receipt = read(receipt_path)
    assert receipt['state'] == 'complete' and sha(atlas.CACHE / receipt['rows']) == receipt['files'][receipt['rows']]
    profiles = atlas.profiles(receipt)
    cutoff = original['neutral_mass'] + (PROTON if original['sign'] == 'pos' else -PROTON) - 1.5
    scores = {}
    for channel, mid_channel in (('real', mid), ('donor', original['donor'])):
        measured = views[views.molecule_id.eq(mid_channel) & views.adduct.eq(ADDUCT[original['sign']])]
        scores[channel] = atlas.scores(profiles, measured, cutoff), logits.get(mid_channel)
    rows = {
        'published_full1_plus_exp19': (original['smiles'], original['base']),
        'full1_main_pool_top25': (full1.source_smiles.iloc[:25].tolist(), full1.metric_key.iloc[:25].tolist()),
        'exp19_fresh_ice_top25_by_worst_tie': (fresh.smiles.tolist(), fresh.metric_key.tolist()),
        'full1_all_main_pool_during_fingerprint_ranking': (full1.source_smiles.tolist(), full1.metric_key.tolist()),
    }
    pc_path = HERE / 'pubchem_window.csv'
    pc_audit_path = HERE / 'pubchem_window_receipt.json'
    pc_report = None
    if pc_path.exists() and pc_audit_path.exists():
        pc_audit = read(pc_audit_path)
        assert pc_audit['rows_smiles_sha256'] == sha(pc_path) and pc_audit['query'] == mid
        pc = pd.read_csv(pc_path, dtype={'official_key': str}).dropna(subset=['official_key']).copy()
        assert pc.smiles.map(key).eq(pc.official_key).all()
        pc['fz'] = pc.smiles.map(lambda smi: fp(smi, logits[mid]))
        pc = pc.dropna(subset=['fz']).sort_values(['fz', 'row'], ascending=[False, True])
        pc = pc.drop_duplicates('official_key')
        pc['rank_high'] = pc.fz.rank(ascending=False, method='max').astype(int)
        top = pc[pc.rank_high <= 25]
        rows['public_core_pubchem_window_full1_fz_surrogate'] = top.smiles.tolist(), top.official_key.tolist()
        target = pc[pc.official_key.eq(truth)]
        pc_report = {
            'truth_worst_tie_rank': int(target.rank_high.iloc[0]) if len(target) else None,
            'scored_connectivities': len(pc), 'row_data_sha256': sha(pc_path),
            'scope': 'Full1 f.z over original PubChem window, no fold0 or popularity; not the native PubChem stage',
        }
    results = {}
    for label_type, (smiles, keys) in rows.items():
        decisions = {}
        for channel, (spec, embedding) in scores.items():
            outcome = atlas.decide(spec, fp, embedding, dict(smiles=smiles, base=keys))
            if label_type == 'published_full1_plus_exp19':
                assert outcome == read(frozen_atlas)[channel]
            chosen = outcome['consensus']
            counterfactual = keys[:24] + [chosen] if chosen else keys[:25]
            decisions[channel] = {
                'chosen': chosen, 'atlas_alone': outcome['atlas'], 'atlas_rank': outcome['ranks'].get(truth),
                'fingerprint_rank': outcome['fp_ranks'].get(truth),
                'output_rank': counterfactual.index(truth) + 1 if truth in counterfactual else None,
                'rank25_removed': keys[24] if len(keys) > 24 and chosen else None,
            }
        results[label_type] = {'input_count': len(keys), 'truth_in_input': truth in keys, 'decisions': decisions}
    census_path = control / 'candidate_census.csv'
    census = pd.read_csv(census_path, keep_default_na=False).set_index('molecule_id').loc[mid].to_dict()
    output = {'scope': 'post-hoc, frozen local intermediates; native .531 rank unmeasured', 'id': mid, 'truth': truth,
              'results': results, 'catalogue_census': census, 'pc_full1_surrogate': pc_report, 'logit_receipt': logit_receipt,
              'artifacts': {p.relative_to(ROOT).as_posix(): sha(p) for p in
                            (panel, full1_rank, fresh_rank, frozen_atlas, census_path, receipt_path)}}
    atlas.save(HERE / 'counterfactual.json', output)
    print(results, flush=True)


if __name__ == '__main__':
    run()
