"""Custodian-only audit; reports aggregates without exposing identity mappings."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
from datetime import datetime, timezone
import collections, hashlib, json, sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
PRIVATE = Path(__file__).resolve().parent
PANEL = PRIVATE.parent
ROOT = PANEL.parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
from metric_key import metric_key, metric_smiles
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def observation(row, fields):
    return digest(json.dumps({field: plain(row[field]) for field in fields}, sort_keys=True, allow_nan=False))


assert not (PANEL / 'PREPARATION_AUDIT.json').exists(), 'Immutable preparation audit already exists'
manifest = read(PANEL / 'safe_manifest.json')
assert manifest['n_queries'] == 40 and manifest['n_spectra'] == 137
assert sha(PANEL / 'queries.parquet') == manifest['query_sha256']
assert sha(PANEL / 'sample.csv') == manifest['sample_sha256']
assert sha(PRIVATE / 'answers_DO_NOT_OPEN_BEFORE_FREEZE.json') == manifest['private_answers_commitment_sha256']
assert sha(PANEL / 'PROTOCOL.txt') == manifest['protocol_sha256']
for relative, expected in manifest['source_pins'].items():
    assert sha(ROOT / relative) == expected, 'Source provenance changed'
receipt = read(PRIVATE / 'PRESELECTION_RECEIPT.json')
assert receipt['protocol_sha256'] == manifest['protocol_sha256']
assert receipt['prior_exclusion_audit_sha256'] == sha(PANEL / 'PRIOR_EXCLUSION_AUDIT.txt')
assert receipt['predictions_read'] is False and receipt['sealed_reserves_read'] is False
assert receipt['utc'] < manifest['utc']
schema = pq.ParquetFile(ROOT / 'data/test.parquet').schema_arrow.remove_metadata()
qtable = pq.read_table(PANEL / 'queries.parquet', use_threads=False)
assert qtable.schema == schema and qtable.schema.metadata is None
queries = qtable.to_pandas(use_threads=False)
cases = read(PRIVATE / 'answers_DO_NOT_OPEN_BEFORE_FREEZE.json')['cases']
sample = pd.read_csv(PANEL / 'sample.csv', keep_default_na=False)
assert list(sample.columns) == ['molecule_id', 'smiles'] and (sample.smiles == '').all()
assert len(sample) == sample.molecule_id.nunique() == 40
assert len(cases) == 40
assert set(sample.molecule_id) == set(queries.molecule_id) == {case['case_id'] for case in cases}
assert queries.spectrum_id.nunique() == len(queries) == 137
assert len({case['key'] for case in cases}) == len({case['scaffold_group'] for case in cases}) == 40
assert sum(case['structure_withdrawn'] for case in cases) == 24
assert queries.molecule_id.str.fullmatch('R69Q_[0-9a-f]{20}').all()
assert queries.spectrum_id.str.fullmatch('R69S_[0-9a-f]{24}').all()
fields = [name for name in schema.names if name not in ('molecule_id', 'spectrum_id')]
identity = {case['case_id']: case for case in cases}
key_source = pd.read_parquet(ROOT / 'experiments/b0_e00_metric_key/results/metric_keys.parquet')
smi2key = key_source.set_index('normalized_smiles').metric_key.to_dict()
source = ds.dataset(ROOT / 'data/train.parquet', format='parquet').to_table(
    columns=['normalized_smiles', 'inchikey14', *fields],
    filter=ds.field('ingest_lib') == 'enveda-np-examples', use_threads=False).to_pandas(use_threads=False)
alias = pd.read_parquet(ROOT / 'experiments/r27_fragment_presence_student/sources/structures.parquet',
                        columns=['inchikey14', 'scorer_key', 'identity_group', 'scaffold_group'])
raw = alias.drop_duplicates('inchikey14').set_index('inchikey14')
source['key'] = source.normalized_smiles.map(smi2key)
source['group'] = source.inchikey14.map(raw.identity_group).astype(int).astype(str)
source['scaffold_group'] = source.inchikey14.map(raw.scaffold_group).astype(int)


def qualifying(row):
    mz, intens = np.asarray(row['ms2_mzs'], float), np.asarray(row['ms2_normalized_intensities'], float)
    ce = np.asarray(row['collision_energy_ev'], float)
    assert len(mz) == len(intens)
    n = ((np.isfinite(mz) & np.isfinite(intens) & (mz > 10) &
          (mz < row['precursor_mz'] - 1.5) & (intens > 0))).sum()
    return row['instrument_type'] == 'timsTOF' and row['adduct'] == '[M+H]+' and row['ionization_mode'] == 'positive' and (
        np.isfinite(row['precursor_mz']) and row['precursor_mz'] > 0 and len(ce) == 1 and np.isfinite(ce[0]) and ce[0] > 0
        and row['collision_energy_orig_units'] == 'eV' and n >= 5)


usable = source[source.apply(qualifying, axis=1)].copy()
assert queries.apply(qualifying, axis=1).all()
source_observations = collections.defaultdict(set)
for _, row in usable.iterrows():
    source_observations[row['key']].add(observation(row, fields))
verified = 0
for case in cases:
    assert metric_key(case['smiles']) == case['key']
    assert str(raw.loc[case['raw_key'], 'identity_group']) == case['group']
    assert int(raw.loc[case['raw_key'], 'scaffold_group']) == case['scaffold_group']
    case_rows = queries[queries.molecule_id == case['case_id']]
    assert len({float(ce[0]) for ce in case_rows.collision_energy_ev}) >= 3
    expected = {entry['spectrum_id']: entry['source_observation_sha256'] for entry in case['source_views']}
    assert set(case_rows.spectrum_id) == set(expected)
    exact = set()
    for _, row in case_rows.iterrows():
        complete_hash = observation(row, fields)
        assert complete_hash in source_observations[case['key']]
        assert observation(row, ['ms2_mzs', 'ms2_normalized_intensities', 'adduct', 'precursor_mz', 'collision_energy_ev']) == expected[row.spectrum_id]
        exact.add(complete_hash)
        verified += 1
    assert exact == source_observations[case['key']], 'Missing or extra qualifying observation'

r67_panel = ROOT / 'experiments/r67b_generation_repairs/panel'
r67_manifest = read(r67_panel / 'safe_manifest.json')
r67_answers = r67_panel / 'curator_private/answers_DO_NOT_OPEN_BEFORE_FREEZE.json'
assert sha(r67_answers) == r67_manifest['private_answers_commitment_sha256']
old_cases = read(r67_answers)['cases']
old_keys = {case['key'] for case in old_cases}
old_groups = {str(case['group']) for case in old_cases}
old_scaffolds = {int(case['scaffold_group']) for case in old_cases}
r61_tokens = set(read(ROOT / 'experiments/r61_full_base_bridge96/upload/reference_mask.json')['blocked_group_tokens'])
eligible = []
for key, rows in usable.groupby('key'):
    if len({float(ce[0]) for ce in rows.collision_energy_ev}) < 3:
        continue
    assert rows.group.nunique() == rows.scaffold_group.nunique() == 1
    group, scaffold = rows.group.iloc[0], int(rows.scaffold_group.iloc[0])
    if key in old_keys or group in old_groups or scaffold in old_scaffolds or digest(group) in r61_tokens:
        continue
    eligible.append((key, group, scaffold))
eligible.sort(key=lambda item: digest('R69_20261106|SELECT40|' + item[0]))
selected, selected_scaffolds = [], set()
for entry in eligible:
    if entry[2] not in selected_scaffolds:
        selected.append(entry[0])
        selected_scaffolds.add(entry[2])
    if len(selected) == 40:
        break
assert len(selected) == 40 and set(selected) == {case['key'] for case in cases}
withdrawn = set(sorted(selected, key=lambda key: digest('R69_20261106|WITHDRAW24|' + key))[:24])
assert withdrawn == {case['key'] for case in cases if case['structure_withdrawn']}
mask = read(PRIVATE / 'mask_payload/reference_mask.json')
assert sha(PRIVATE / 'mask_payload/reference_mask.json') == manifest['mask_payload']['reference_mask_sha256']
lookup_path = PRIVATE / 'mask_payload/reference_identity_lookup.parquet'
assert sha(lookup_path) == manifest['mask_payload']['lookup_sha256']
lookup = pd.read_parquet(lookup_path)
forbidden = set(mask['forbidden_metric_keys'])
tokens = set(mask['blocked_group_tokens'])
assert mask['query_count'] == 40 and mask['withdrawn_count'] == 24 and mask['control_count'] == 16
assert mask['allow_legitimate_generated_targets'] is True and mask['query_to_identity_mapping_included'] is False
assert forbidden == withdrawn
assert tokens == {digest(case['group']) for case in cases if case['structure_withdrawn']}
assert not (tokens & {digest(case['group']) for case in cases if not case['structure_withdrawn']})
assert set(lookup.loc[lookup.metric_key.isin(forbidden), 'group_token']) == tokens
assert set(lookup.loc[lookup.group_token.isin(tokens), 'metric_key']) <= forbidden
blocked = key_source[key_source.inchikey14.map(raw.identity_group).astype(int).astype(str).map(digest).isin(tokens)]
for row in blocked.itertuples():
    assert row.metric_key in forbidden and row.inchikey14 in mask['forbidden_raw_keys']
    mol = Chem.MolFromSmiles(row.normalized_smiles)
    Chem.RemoveStereochemistry(mol)
    for variant in (row.normalized_smiles, Chem.MolToSmiles(mol), metric_smiles(row.normalized_smiles)):
        assert digest(variant) in mask['forbidden_smiles_sha256']
        assert metric_key(variant) in forbidden
assert not ({case['key'] for case in cases} & old_keys)
assert not ({case['scaffold_group'] for case in cases} & old_scaffolds)
assert not ({digest(case['group']) for case in cases} & r61_tokens)
audit = {
    'utc': datetime.now(timezone.utc).isoformat(), 'status': 'PASS_PREPARATION_AUDIT',
    'n_queries': 40, 'n_spectra': 137, 'withdrawn': 24, 'controls': 16,
    'distinct_scaffolds': 40, 'all_source_observations_exactly_verified': verified,
    'full_public_query_schema_match': True, 'query_identity_columns_absent': True,
    'selection_hash_reproduced': True, 'assignment_hash_reproduced': True,
    'source_and_protocol_hashes_verified': True,
    'r67_r68_metric_overlap': 0, 'r67_r68_scaffold_overlap': 0, 'r61_r49_group_overlap': 0,
    'global_historical_freshness_claimed': False,
    'forbidden_identity_groups': len(tokens), 'blocked_source_structures': len(blocked),
    'forbidden_controls': 0, 'alias_closure_verified': True,
    'runtime_mask_audit_still_required': True,
    'new_predictions_read': False, 'other_sealed_reserves_read': False,
    'private_current_ledger_read_for_integrity_only': True,
    'already_evaluated_r67_ledger_read_for_exclusion_only': True,
    'answers_transmitted_to_root_or_jobs': False, 'training': False, 'GPU': False,
    'safe_manifest_sha256': sha(PANEL / 'safe_manifest.json'), 'audit_script_sha256': sha(Path(__file__)),
    'limitations': manifest['limitations'],
}
(PANEL / 'PREPARATION_AUDIT.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
print(json.dumps(audit, indent=2))
