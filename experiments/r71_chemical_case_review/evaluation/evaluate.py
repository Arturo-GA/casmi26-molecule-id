"""Evaluate the single frozen, model-assisted R71 review against its R69 panel."""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from metric_key import metric_key, plain_key

PANEL = ROOT / 'experiments/r69_fresh_mass_confirmation/panel'
PACKET_MANIFEST_SHA = '9947a1807e5a67956c36f743fc2667a9601b72bc854b9e0a78c83ae3b6c68934'
R69_MANIFEST_SHA = '90af75dde237d51e6efc4f8a0cfe79d13dc1a86e20e658b8de1b4aeb5d2fde08'
CASE_IDS = tuple(f'A{i:02d}' for i in range(1, 41))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_json(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, 'Hash mismatch for ' + path.name)
    return json.loads(data.decode('utf-8-sig'))


def scoped_file(name, directory):
    path = (PROJECT / name).resolve()
    require(path.is_relative_to(directory.resolve()), 'File outside approved scope')
    return path


def write_new(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


@lru_cache(maxsize=12000)
def structure(smiles):
    require(isinstance(smiles, str) and smiles, 'Empty SMILES')
    molecule = Chem.MolFromSmiles(smiles)
    key = metric_key(smiles)
    require(molecule is not None and key, 'Invalid choice or packet structure')
    return {'smiles': smiles, 'official_key': key, 'plain_nonstereo_key': plain_key(smiles),
            'formula': rdMolDescriptors.CalcMolFormula(molecule),
            'full_inchikey': Chem.MolToInchiKey(molecule)}


def resolve_choice(choice, candidates):
    if isinstance(choice, str):
        choice = {'candidate_id': choice} if choice in candidates else {'smiles': choice}
    require(isinstance(choice, dict), 'Choice must be a structure or a packet candidate')
    cid, explicit = choice.get('candidate_id'), choice.get('smiles')
    require(cid or explicit, 'Choice has neither candidate ID nor SMILES')
    if cid:
        require(cid in candidates, 'Unknown case-local candidate ID')
        molecule = structure(candidates[cid]['smiles'])
        if explicit:
            require(structure(explicit)['official_key'] == molecule['official_key'], 'Candidate ID and explicit structure disagree')
    else:
        molecule = structure(explicit)
    return {**molecule, 'candidate_id_as_chosen': cid, 'choice_record': choice}


def verify_freeze(path, authorized_hash):
    require(rdBase.rdkitVersion == '2026.03.3', 'Unexpected canonicalization version')
    require(path.resolve() == (PROJECT / 'FREEZE.json').resolve(), 'Wrong review freeze path')
    freeze = checked_json(path, authorized_hash)
    evaluator_sha = digest(Path(__file__).read_bytes())
    require(freeze.get('evaluator_sha256') == evaluator_sha, 'Evaluator changed since freeze')
    require(freeze.get('labels_opened') is False, 'Freeze must predate label opening')
    require(freeze.get('packet_manifest_sha256') == PACKET_MANIFEST_SHA, 'Wrong packet manifest')
    manifest = checked_json(PROJECT / 'BLIND_PACKET_MANIFEST.json', PACKET_MANIFEST_SHA)
    files = freeze.get('choice_files', {})
    require(isinstance(files, dict) and len(files) == 3, 'Exactly three frozen choice files required')
    records, option_data = {}, {}
    seen_paths = set()
    for relative, sha in files.items():
        source = scoped_file(relative, PROJECT / 'reviews')
        require(source not in seen_paths, 'Two paths identify the same choice file')
        seen_paths.add(source)
        document = checked_json(source, sha)
        rows = document.get('records', document.get('cases')) if isinstance(document, dict) else document
        require(isinstance(rows, list) and rows, 'Missing frozen review entries')
        for row in rows:
            case = row['case_id']
            require(case in CASE_IDS and case not in records, 'Duplicate or unknown case')
            for filename in (f'packets/{case}.json', f'packets/{case}_spectra_full.json'):
                require(digest((PROJECT / filename).read_bytes()) == manifest['files'][filename], 'Changed packet '+filename)
            packet_name = f'packets/{case}.json'
            packet = checked_json(PROJECT / packet_name, manifest['files'][packet_name])
            require(packet['case_id'] == case, 'Packet case mismatch')
            candidates = {item['candidate_id']: item for item in packet['candidates']}
            baseline = packet['baseline_top25_candidate_ids']
            require(len(candidates) == len(packet['candidates']), 'Duplicate packet IDs')
            require(len(baseline) == len(set(baseline)) == 25 and set(baseline) <= set(candidates), 'Invalid original Top25')
            options = {structure(item['smiles'])['official_key']: key for key, item in candidates.items()}
            require(len(options) == len(candidates), 'Duplicate official identities in packet')
            raw_choices = row.get('top3')
            require(isinstance(raw_choices, list) and len(raw_choices) <= 3, 'Require zero to three ordered structures')
            choices = [resolve_choice(item, candidates) for item in raw_choices]
            require(len({item['official_key'] for item in choices}) == len(choices), 'Duplicate official structure inside Top3')
            records[case] = {'source_file': relative, 'review': row, 'choices': choices}
            option_data[case] = (candidates, options, baseline)
    require(tuple(sorted(records)) == CASE_IDS, 'Frozen reviews do not cover all40 queries once')
    return manifest, records, option_data


def cached_names():
    """Use molecular structures in existing public PubChem responses to validate names."""
    paths = list((PROJECT / 'external_sources').glob('*.json'))
    paths += [PROJECT / 'reviews/analyst_b_external/request_log.json',
              PROJECT / 'reviews/analyst_c_external_validations.json']
    result = {}
    for path in paths:
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        for item in data if isinstance(data, list) else [data]:
            if not isinstance(item, dict):
                continue
            url = item.get('url', '')
            parsed = urlsplit(url)
            marker = '/compound/name/'
            if parsed.hostname != 'pubchem.ncbi.nlm.nih.gov' or marker not in parsed.path:
                continue
            name = unquote(parsed.path.split(marker, 1)[1].split('/', 1)[0])
            properties = item.get('properties') or (item.get('response') or {}).get('PropertyTable', {}).get('Properties', [])
            for prop in properties:
                smiles = prop.get('SMILES') or prop.get('IsomericSMILES') or prop.get('ConnectivitySMILES') or prop.get('CanonicalSMILES')
                if not smiles or not prop.get('CID'):
                    continue
                mol = structure(smiles)
                entry = {'name': name, 'pubchem_cid': prop['CID'], 'url': url, 'source_structure': smiles,
                         'source_full_inchikey': mol['full_inchikey'], 'local_source': str(path.relative_to(PROJECT))}
                result.setdefault(mol['official_key'], []).append(entry)
    return result


def rank_band(rank):
    if rank is None:
        return 'outside_baseline_top25'
    if rank == 1:
        return 'baseline_rank1'
    return 'baseline_rank2_3' if rank <= 3 else 'baseline_rank4_25'


def score_case(case, truth, review, option_data, names):
    candidates, options, baseline = option_data
    real = structure(truth['smiles'])
    key = real['official_key']
    require(key == truth['key'], 'R69 answer key disagrees with official canonicalization')
    truth_id = options.get(key)
    rank = baseline.index(truth_id) + 1 if truth_id in baseline else None
    choices = []
    for index, choice in enumerate(review['choices'], 1):
        matching_id = options.get(choice['official_key'])
        choices.append({**choice, 'rank': index, 'matching_packet_candidate_id': matching_id,
                        'packet_roles': candidates[matching_id]['observed_roles'] if matching_id else [],
                        'official_metric_match': choice['official_key'] == key,
                        'same_nonstereo_connectivity_before_tautomer_normalization': choice['plain_nonstereo_key'] == real['plain_nonstereo_key'],
                        'same_formula': choice['formula'] == real['formula'], 'exact_full_inchikey_match': choice['full_inchikey'] == real['full_inchikey']})
    review_rank = next((c['rank'] for c in choices if c['official_metric_match']), None)
    matched_names = [{**v, 'same_full_inchikey_as_reference': v['source_full_inchikey'] == real['full_inchikey']} for v in names.get(key, [])]
    matched_names.sort(key=lambda v: (not v['same_full_inchikey_as_reference'], v['name'], v['pubchem_cid']))
    official_name = next((truth[x] for x in ('compound_name', 'name') if truth.get(x)), None)
    derived_name = matched_names[0]['name'] if matched_names else None
    base_top3 = rank is not None and rank <= 3
    review_top3 = review_rank is not None
    return {'case_id': case, 'stratum': 'withdrawn' if truth['structure_withdrawn'] else 'intact_control',
            'baseline_error_band': rank_band(rank), 'scoring_phase': 'post_freeze_reveal_of_pre_reveal_choices',
            'true_smiles': real['smiles'], 'true_metric_key': key, 'true_formula': real['formula'],
            'true_name': official_name or derived_name, 'name_origin': 'R69_reference' if official_name else ('PubChem_metric_match' if derived_name else None),
            'name_evidence': matched_names, 'true_candidate_id_in_packet': truth_id,
            'truth_in_full_packet': truth_id is not None, 'truth_roles_in_packet': candidates[truth_id]['observed_roles'] if truth_id else [],
            'baseline_rank25': rank, 'truth_in_baseline_top25': rank is not None,
            'baseline_top1': rank == 1, 'baseline_top3': base_top3,
            'review_top1': review_rank == 1, 'review_top3': review_top3, 'review_rank3': review_rank,
            'gained_top1': review_rank == 1 and rank != 1, 'lost_top1': rank == 1 and review_rank != 1,
            'gained_top3': review_top3 and not base_top3, 'lost_top3': base_top3 and not review_top3,
            'external_structure_recovered_outside_packet': review_top3 and truth_id is None,
            'choices': choices, 'pre_reveal_review_file': review['source_file'],
            'abstained_from_ordering': not choices,
            'abstained_from_definitive_identification': review['review'].get('abstain_from_definitive_identification')}


def summarize(rows):
    fields = ('truth_in_baseline_top25','truth_in_full_packet','baseline_top1','baseline_top3','review_top1','review_top3',
              'gained_top1','lost_top1','gained_top3','lost_top3','external_structure_recovered_outside_packet')
    return {'n':len(rows), **{field:sum(row[field] for row in rows) for field in fields},
            'rr_at_3_before':sum(1/row['baseline_rank25'] for row in rows if row['baseline_top3'])/len(rows) if rows else None,
            'rr_at_3_after':sum(1/row['review_rank3'] for row in rows if row['review_top3'])/len(rows) if rows else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-sha256', required=True)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--ack-root-authorized-r69-reveal', action='store_true')
    args = parser.parse_args()
    require(args.preflight_only or args.ack_root_authorized_r69_reveal, 'Explicit root authorization required for reveal')
    manifest, records, options = verify_freeze(PROJECT/'FREEZE.json', args.freeze_sha256)
    if args.preflight_only:
        print('PASS_FREEZE_NO_LABELS_40'); return
    out = PROJECT/'evaluation_v1'
    out.mkdir(exist_ok=False)
    gate = {'utc':datetime.now(timezone.utc).isoformat(), 'status':'VERIFIED_ALL_THREE_LISTS_BEFORE_MAPPING_OR_ANSWERS',
            'freeze_sha256':args.freeze_sha256, 'packet_manifest_sha256':PACKET_MANIFEST_SHA,
            'evaluator_sha256':digest(Path(__file__).read_bytes()), 'review_count':len(records),
            'mapping_opened':False, 'answers_opened':False}
    write_new(out/'LABEL_JOIN_GATE.json', gate)
    mapping = checked_json(PROJECT/'curator_private/CASE_MAPPING_DO_NOT_OPEN.json', manifest['mapping_commitment_sha256'])
    manifest69 = checked_json(PANEL/'safe_manifest.json', R69_MANIFEST_SHA)
    answers = checked_json(PANEL/'curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json', manifest69['private_answers_commitment_sha256'])
    lookup = {r['case_id']:r for r in answers['cases']}
    aligned = {r['case_id']:r['r69_query_id'] for r in mapping['cases']}
    require(len(lookup) == len(aligned) == 40 and set(aligned) == set(CASE_IDS) and set(aligned.values()) == set(lookup), 'R69 alignment changed')
    names = cached_names()
    rows = [score_case(case, lookup[aligned[case]], records[case], options[case], names) for case in CASE_IDS]
    total = summarize(rows)
    require((total['baseline_top1'],total['baseline_top3'],total['truth_in_baseline_top25']) == (17,22,24), 'Original R69 score did not reproduce')
    require(Counter(row['stratum'] for row in rows) == {'withdrawn':24,'intact_control':16}, 'Original R69 allocation did not reproduce')
    subsets={'all40':rows,'baseline_top1_errors':[r for r in rows if not r['baseline_top1']],
             'baseline_top3_errors':[r for r in rows if not r['baseline_top3']],
             'outside_baseline_top25':[r for r in rows if not r['truth_in_baseline_top25']],
             'outside_full_packet':[r for r in rows if not r['truth_in_full_packet']],
             'withdrawn':[r for r in rows if r['stratum']=='withdrawn'],
             'intact_control':[r for r in rows if r['stratum']=='intact_control']}
    aggregates={k:summarize(v) for k,v in subsets.items()}
    write_new(out/'case_results.json', {'phase':'R71_post_reveal','freeze_sha256':args.freeze_sha256,'case_count':40,'records':rows})
    write_new(out/'RESULTS.json', {'status':'COMPLETE_FROZEN_R71_REVIEW','gate':gate,'aggregates':aggregates,
        'missing_from_baseline_top25':[r['case_id'] for r in rows if not r['truth_in_baseline_top25']],
        'missing_from_full_packet':[r['case_id'] for r in rows if not r['truth_in_full_packet']],
        'case_results_sha256':digest((out/'case_results.json').read_bytes()),'new_training':False,'submission':False})
    print(json.dumps(aggregates, indent=2))


if __name__ == '__main__':
    main()
