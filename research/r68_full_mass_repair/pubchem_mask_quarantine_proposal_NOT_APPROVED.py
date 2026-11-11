"""R68 query-only identity exclusion before PubChem selection and pool scoring.

Never scans/reorders the full PubChem store and never filters generated proposals.
The caller packages the existing RetrievalMask and its global, unmapped union.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

SOURCE_PINS = {
    'CORE': 'f0dc873834ba800b59512374e7717d1ab1e82c3d10a002d13de9424683e29271',
    'V17_PATCH': 'b87bdef31f916bdfb498b3b2345c42b213989a9a5a566cb51a510ece7fa7cd0c',
    'RUNNER': '4b4b8ca36ab9cc868bfe263895b490aa35c95ff90d83ba652577edd0aec9f53d',
}
_MASK = None
UNKEYABLE_ASSERTION = 'Unidentifiable recovered structure; refusing silent acceptance'


def get_mask():
    global _MASK
    if _MASK is None:
        payload = Path(os.environ['R68_PAYLOAD']).resolve(strict=True)
        if str(payload) not in sys.path:
            sys.path.insert(0, str(payload))
        from component_mask import RetrievalMask
        _MASK = RetrievalMask(payload)
    return _MASK


def _record(stage, before, removed, *, sink=None, **extra):
    binding = getattr(_MASK, 'report', {}) if _MASK is not None else {}
    record = dict(protocol='R68_RETRIEVAL_MASK_V1', process_id=os.getpid(),
                  stage=stage, rows_before=int(before), removed=int(removed),
                  rows_after=int(before-removed), remaining_forbidden=0,
                  mask_sha256=binding.get('mask_sha256'),
                  lookup_sha256=binding.get('lookup_sha256'),
                  query_mapping_loaded=False, **extra)
    if sink is not None:
        sink(record)
    else:
        directory = Path(os.environ.get('R68_MASK_AUDIT_DIR', '/kaggle/working'))
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f'r68_pubchem_mask_{os.getpid()}.jsonl').open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(record, allow_nan=False) + '\n')
    return record


def _confirm_unkeyable(smiles):
    """Confirm the precise public-record failure before quarantining it.

    An assertion alone is insufficient: a real metric-key computation must
    agree. Never treat arbitrary mask/programming exceptions as dirty data.
    """
    from metric_key import metric_key
    assert metric_key(smiles) is None, 'Identity guard failed on a keyable record'
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        reason = 'smiles_parse_or_sanitize_failure'
    elif mol.GetNumAtoms() == 0:
        reason = 'empty_molecule'
    else:
        Chem.RemoveStereochemistry(mol)
        try:
            canonical = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        except Exception as exc:
            reason = 'tautomer_failure:' + type(exc).__name__
        else:
            try:
                inchi = Chem.MolToInchiKey(canonical)
            except Exception as exc:
                reason = 'inchi_failure:' + type(exc).__name__
            else:
                assert not inchi, 'Non-reproducible metric identity failure'
                reason = 'inchi_key_unavailable'
    return dict(smiles_sha256=hashlib.sha256(smiles.encode()).hexdigest(),
                character_count=len(smiles), reason=reason,
                metric_key_rechecked_none=True, action='quarantine_exclude')


def _admissible_rows(smiles, raw_keys, mask):
    """Three outcomes: allowed, withdrawn, or confirmed unkeyable/excluded."""
    keep = []
    invalid = []
    forbidden_count = 0
    for i, (value, raw_key) in enumerate(zip(smiles, raw_keys)):
        value, raw_key = str(value), str(raw_key)
        try:
            forbidden = bool(mask.forbidden(value, raw_key))
        except AssertionError as exc:
            if str(exc) != UNKEYABLE_ASSERTION:
                raise
            item = _confirm_unkeyable(value)
            item['window_row'] = i
            invalid.append(item)
            keep.append(False)
        else:
            forbidden_count += int(forbidden)
            keep.append(not forbidden)
    return np.asarray(keep, dtype=bool), forbidden_count, invalid


def filter_bundle(smiles, priors, *, mask=None, sink=None, stage='pubchem_before_pass1'):
    """Filter the local union window and ALL row-aligned priors before pass1.

    Store row indices remain untouched; only already-materialized window rows
    are selected with a common boolean mask. Confirmed unkeyable public records
    are quarantined with receipts; all other identity-mask failures still abort.
    """
    mask = get_mask() if mask is None else mask
    smiles = list(smiles)
    n = len(smiles)
    arrays = {key: np.asarray(value) for key, value in priors.items()}
    assert all(value.shape == (n,) for value in arrays.values()), 'Prior/window row misalignment'
    keep, forbidden_count, invalid = _admissible_rows(smiles, ['']*n, mask)
    selected = [s for s, valid in zip(smiles, keep) if valid]
    result = {key: value[keep] for key, value in arrays.items()}
    assert len(selected) == int(keep.sum())
    assert all(value.shape == (len(selected),) for value in result.values())
    assert not any(mask.forbidden(str(s)) for s in selected)
    _record(stage, n, int((~keep).sum()), sink=sink,
            aligned_prior_names=sorted(arrays), before_selection=True,
            forbidden_removed=forbidden_count, unidentifiable_removed=len(invalid),
            unidentifiable_records=invalid,
            invalid_policy='independently_confirmed_metric_none_excluded_not_admitted')
    return selected, result


def install_worker(scope, *, mask=None, sink=None):
    """Call after the FINAL V17 store-union patch, without replacing probe_one.

    Keeping probe_one as the original module-level function preserves multiprocessing
    picklability. All fork/spawn workers use this patched window at call time.
    """
    assert '_R68_PUBCHEM_MASK_INSTALLED' not in scope, 'Worker mask installed twice'
    assert callable(scope.get('_window_bundle')) and callable(scope.get('_window'))
    original_bundle = scope['_window_bundle']
    original_single = scope['_window']

    def masked_bundle(target):
        smiles, priors = original_bundle(target)
        # _W.last_window_counts remains the original store-window diagnostic.
        result = filter_bundle(smiles, priors, mask=mask, sink=sink)
        scope['_W']['r68_last_filtered_window'] = {
            'rows_before': len(smiles), 'rows_after': len(result[0]),
            'before_pass1': True, 'all_stores': True}
        return result

    def masked_single(target):
        smiles = original_single(target)
        return filter_bundle(smiles, {}, mask=mask, sink=sink,
                             stage='pubchem_legacy_window_before_pass1')[0]

    scope['_window_bundle'] = masked_bundle
    scope['_window'] = masked_single
    scope['_R68_PUBCHEM_MASK_INSTALLED'] = True


def load_pool_metadata(path):
    """Only the small main pool metadata, never the 105M-row PubChem arrays."""
    import pandas as pd
    frame = pd.read_parquet(path, columns=['mass', 'smiles', 'key'])
    mass = frame.mass.values.astype(np.float64)
    assert np.all(np.diff(mass) >= 0), 'Pool not mass-sorted'
    return mass, frame.smiles.astype(str).values, frame.key.astype(str).values


def filtered_pool_window(mass, smiles, keys, target, ppm, *, mask=None, sink=None):
    """Return ORIGINAL main-pool pids; filter before f.z max and fallback."""
    mask = get_mask() if mask is None else mask
    assert len(mass) == len(smiles) == len(keys), 'Pool metadata row misalignment'
    target = float(target)
    assert np.isfinite(target) and target > 0
    tolerance = target * float(ppm) * 1e-6
    lo = int(np.searchsorted(mass, target-tolerance, 'left'))
    hi = int(np.searchsorted(mass, target+tolerance, 'right'))
    pids = np.arange(lo, hi, dtype=np.int64)
    keep, forbidden_count, invalid = _admissible_rows(smiles[pids], keys[pids], mask)
    for item in invalid:
        item['original_pool_pid'] = int(pids[item['window_row']])
    result = pids[keep]
    assert not any(mask.forbidden(str(smiles[i]), str(keys[i])) for i in result)
    _record('pubchem_best_pool_fz_before_max', len(pids), int((~keep).sum()),
            sink=sink, ppm=float(ppm), preserve_original_indices=True,
            forbidden_removed=forbidden_count, unidentifiable_removed=len(invalid),
            unidentifiable_records=invalid,
            invalid_policy='independently_confirmed_metric_none_excluded_not_admitted')
    return result


def pool_reference_indices(mass, smiles, keys, target, *, mask=None, sink=None):
    pids = filtered_pool_window(mass, smiles, keys, target, 10., mask=mask, sink=sink)
    if not len(pids):
        pids = filtered_pool_window(mass, smiles, keys, target, 30., mask=mask, sink=sink)
    return pids


def filter_retrieved_smiles(smiles, *, mask=None, sink=None, stage):
    """Only for explicitly retrieved channels, e.g. DreaMS mass-fill.

    NEVER call on a mixed final list: legitimate generated identities are allowed.
    """
    return filter_bundle(smiles, {}, mask=mask, sink=sink, stage=stage)[0]


def patch_pubchem_sources(core, v17_patch, runner):
    """Return (core, patched_v17, patched_runner, receipt); exact-source only."""
    values = {'CORE': core, 'V17_PATCH': v17_patch, 'RUNNER': runner}
    for name, text in values.items():
        assert hashlib.sha256(text.encode()).hexdigest() == SOURCE_PINS[name], (name, 'source drift')

    import_hook = ("\n# R68: global retrieval union, no query-to-identity mapping.\n"
                   "import sys as _r68_sys\n"
                   "_r68_sys.path.insert(0, os.environ['R68_PAYLOAD'])\n"
                   "from pubchem_mask import install_worker as _r68_install_worker\n"
                   "_r68_install_worker(globals())\n")
    patched_v17 = v17_patch + import_hook
    old_load = "    pmass = pd.read_parquet(os.path.join(POOL_DIR, 'pool_meta.parquet'), columns=['mass']).mass.values.astype(np.float64)"
    new_load = ("    sys.path.insert(0, os.environ['R68_PAYLOAD'])\n"
                "    from pubchem_mask import load_pool_metadata, pool_reference_indices\n"
                "    pmass, _r68_pool_smiles, _r68_pool_keys = load_pool_metadata(os.path.join(POOL_DIR, 'pool_meta.parquet'))")
    assert runner.count(old_load) == 1, 'Pool load anchor drift'
    patched_runner = runner.replace(old_load, new_load)
    old_window = """        tol = target * 10e-6
        a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')
        if b <= a:
            tol = target * 30e-6
            a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')
        if b > a:
            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)"""
    new_window = """        _r68_pool_pids = pool_reference_indices(pmass, _r68_pool_smiles, _r68_pool_keys, target)
        if len(_r68_pool_pids):
            F = np.unpackbits(np.asarray(pfp[_r68_pool_pids]), axis=1)[:, :nbits].astype(np.float64)"""
    assert patched_runner.count(old_window) == 1, 'Pool window/max anchor drift'
    patched_runner = patched_runner.replace(old_window, new_window)
    compile(core + patched_v17, 'r68_probe_core2.py', 'exec')
    compile(patched_runner, 'r68_pc_runner.py', 'exec')
    receipt = dict(source_sha256=SOURCE_PINS.copy(),
                   patched_worker_sha256=hashlib.sha256((core+patched_v17).encode()).hexdigest(),
                   patched_runner_sha256=hashlib.sha256(patched_runner.encode()).hexdigest(),
                   before_pubchem_pass1=True, covers_stores=['tier', 'delta_pc', 'growth_pc'],
                   pool_max_masked_before_selection=True, original_pool_indices_preserved=True,
                   generated_proposals_filtered=False)
    return core, patched_v17, patched_runner, receipt


# Short alias for adapters; the canonical name remains explicit in audit receipts.
patch_sources = patch_pubchem_sources


def _patch_backfill_source(code):
    """Return (patched_cell48_body, receipt), excluding DreaMS BEFORE tail fill.

    Already ranked originals/extras may contain legitimate generated identities
    and are deliberately not passed through this retrieval-only filter.
    """
    expected = 'c31215bc2416fff5b73b49e48f520cf2a4092da5b57ec63e9b9bfc971e1facc6'
    assert hashlib.sha256(code.encode()).hexdigest() == expected, 'Cell48 source drift'
    anchor = '        _revised = safe_extend(_revised, _mass_candidates)'
    replacement = ("        from pubchem_mask import filter_retrieved_smiles as _r68_filter_retrieved\n"
                   "        _mass_candidates = _r68_filter_retrieved(_mass_candidates, stage='dreams_mass_fill_before_selection')\n"
                   + anchor)
    assert code.count(anchor) == 1, 'DreaMS fill anchor drift'
    patched = code.replace(anchor, replacement)
    compile(patched, 'r68_frozen_cell48.py', 'exec')
    return patched, dict(source_sha256=expected,
                         patched_sha256=hashlib.sha256(patched.encode()).hexdigest(),
                         stage='dreams_mass_fill_before_selection',
                         base_and_generated_lists_untouched=True,
                         indexed_store_arrays_unchanged=True)


def patch_backfill_cell(code):
    """Adapter API: return code string; record the installed body at runtime."""
    body, receipt = _patch_backfill_source(code)
    receipt['patched_body_sha256'] = receipt.pop('patched_sha256')
    header = ("from pathlib import Path as _r68_backfill_Path\n"
              "import json as _r68_backfill_json\n"
              "_r68_backfill_Path('/kaggle/working/r68_backfill_source_patch.json').write_text("
              f"_r68_backfill_json.dumps({receipt!r}, indent=2), encoding='utf-8')\n")
    result = header + body
    compile(result, 'r68_frozen_cell48.py', 'exec')
    return result


def patch_pubchem_cell(code):
    """Adapter API: inject verified source hooks before materialization; CPU1."""
    expected = '78ff9a9406a3cbc306c871246e63217f52b2f8c4afaf7df6bff5717073756a5f'
    assert hashlib.sha256(code.encode()).hexdigest() == expected, 'Cell34 source drift'
    anchor = "open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)"
    injection = ("from pubchem_mask import patch_pubchem_sources as _r68_patch_pc_sources\n"
                 "CORE, V17_PATCH, RUNNER, _r68_pc_receipt = _r68_patch_pc_sources(CORE, V17_PATCH, RUNNER)\n"
                 f"_r68_pc_receipt.update(cell_source_sha256={expected!r}, workers=1, failure_policy='fail_fast')\n"
                 "Path('/kaggle/working/r68_pubchem_source_patch.json').write_text(json.dumps(_r68_pc_receipt, indent=2), encoding='utf-8')\n")
    assert code.count(anchor) == 1, 'Cell34 materialization anchor drift'
    result = code.replace(anchor, injection+anchor)
    workers = "'/kaggle/working/pc_lists.json', '4']"
    assert result.count(workers) == 1, 'Cell34 worker-count anchor drift'
    result = result.replace(workers, "'/kaggle/working/pc_lists.json', '1']")
    fallback = "    print('PUBCHEM CHANNEL FAILED -> base lists only:', repr(e))"
    assert result.count(fallback) == 1, 'Cell34 failure handler drift'
    result = result.replace(fallback, fallback+"\n    raise RuntimeError('R68 masked PubChem channel failed') from e")
    compile(result, 'r68_frozen_cell34.py', 'exec')
    return result


def preflight_pubchem_sources(notebook_path):
    """Verify the ACTUAL outer notebook -> B64 -> cell -> emitted source chain.

    This uses literal extraction, text patches and compile only. It never runs
    notebook cells, reads a query, loads a model, or touches NumPy. Thus it can
    run before GPU/model setup, on both supported Python interpreters.
    """
    import ast
    import base64
    source_pin = 'dd60e6df82856ddb055d8ad8c8a6399d6e7d318fe242a83a0b196a9574c6be64'
    frozen_pin = 'd1e757c2b71b46e6e8a5777f14302a4737d0fdbcd56d8365093c039b93c5fd88'
    raw = Path(notebook_path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source_pin, 'Preflight outer source drift'
    outer = json.loads(raw)
    literal = {}
    for node in ast.parse(''.join(outer['cells'][11]['source'])).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ('FROZEN_B64', 'FROZEN_SHA256'):
                assert target.id not in literal
                literal[target.id] = ast.literal_eval(node.value)
    assert literal['FROZEN_SHA256'] == frozen_pin
    frozen_bytes = base64.b64decode(literal['FROZEN_B64'], validate=True)
    assert hashlib.sha256(frozen_bytes).hexdigest() == frozen_pin, 'Preflight frozen source drift'
    frozen = json.loads(frozen_bytes)
    cell34 = ''.join(frozen['cells'][34]['source'])
    cell48 = ''.join(frozen['cells'][48]['source'])
    patched34 = patch_pubchem_cell(cell34)
    patched48 = patch_backfill_cell(cell48)
    values = {}
    for node in ast.parse(cell34).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in SOURCE_PINS:
                assert target.id not in values
                values[target.id] = ast.literal_eval(node.value)
    assert set(values) == set(SOURCE_PINS), 'PubChem literal source fields changed'
    core, patch, runner, receipt = patch_pubchem_sources(
        values['CORE'], values['V17_PATCH'], values['RUNNER'])
    worker = core + patch
    assert hashlib.sha256(worker.encode()).hexdigest() == receipt['patched_worker_sha256']
    assert hashlib.sha256(runner.encode()).hexdigest() == receipt['patched_runner_sha256']
    compile(worker, 'preflight_probe_core2.py', 'exec')
    compile(runner, 'preflight_pc_runner.py', 'exec')
    body, fill_receipt = _patch_backfill_source(cell48)
    assert patched48.endswith(body)
    return dict(status='PASS_PUBCHEM_DREAMS_SOURCE_CHAIN',
                python_version=sys.version.split()[0], outer_source_sha256=source_pin,
                frozen_source_sha256=frozen_pin, public_literal_source_sha256=SOURCE_PINS.copy(),
                source_patch_receipt=receipt, backfill_body_receipt=fill_receipt,
                patched_cell34_sha256=hashlib.sha256(patched34.encode()).hexdigest(),
                patched_cell48_sha256=hashlib.sha256(patched48.encode()).hexdigest(),
                notebook_cells_executed=False, query_data_loaded=False,
                models_loaded=False, numerical_operations_performed=False)
