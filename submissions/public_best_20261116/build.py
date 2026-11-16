"""Package the public 0.492 source for an audited, complete visible base run.

This builder only reads/writes JSON and compiles Python; it never runs inference.
Run from the repository with: .venv/Scripts/python.exe submissions/public_best_20261116/build.py
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import json
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE_DIR = HERE / "selected_source"
READY = HERE / "ready"
UPSTREAM_NAME = "casmi26-0-492-test-set-network-rerank.ipynb"
UPSTREAM_SHA256 = "75fdf3f700b65d880952292755d713035f04d65a4431f98b022fb6bef652671e"
UPSTREAM_REF = "mathleteutd/casmi26-0-492-test-set-network-rerank"
SLUG = "jarturo/casmi26-public-0-492-base-full-visible-audit"
FLAG = "CASMI_FORCE_FULL_VISIBLE"


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def replace_once(source: str, old: str, new: str) -> str:
    assert source.count(old) == 1, (old[:150], source.count(old))
    return source.replace(old, new, 1)


def extract_constants(source: str) -> dict:
    result = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                try:
                    result[target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
            elif (isinstance(target, ast.Subscript)
                  and isinstance(target.value, ast.Name)
                  and target.value.id == "MODULES"):
                result["MODULES"][ast.literal_eval(target.slice)] = ast.literal_eval(node.value)
    return result


FULL_MODE = '''# Packaging control only: run every visible molecule using the original full-run path.
import os as _base_os
_base_os.environ.setdefault("CASMI_FORCE_FULL_VISIBLE", "1")
BASE_FORCE_FULL_VISIBLE = _base_os.environ["CASMI_FORCE_FULL_VISIBLE"] == "1"
BASE_NETWORK_AUDIT = None
'''

MODEL_PREFLIGHT = '''# Packaging preflight: two real, distinct checkpoints are required for this base.
def _base_digest(path):
    _h = hashlib.sha256()
    with open(path, 'rb') as _f:
        for _block in iter(lambda: _f.read(8 << 20), b''):
            _h.update(_block)
    return _h.hexdigest()
BASE_MODEL_AUDIT = {
    'public_path': str(Path(PUB_BUNDLE).resolve()),
    'second_path': str(Path(OURS_BUNDLE).resolve()),
    'public_sha256': _base_digest(Path(PUB_BUNDLE) / 'final_model.pt'),
    'second_sha256': _base_digest(Path(OURS_BUNDLE) / 'final_model.pt'),
}
assert BASE_MODEL_AUDIT['public_sha256'] == MODEL_PINS['final_model.pt'], 'Public checkpoint differs from the source pin'
assert BASE_MODEL_AUDIT['second_sha256'] != BASE_MODEL_AUDIT['public_sha256'], 'Second scorer missing: source silently selected the public model twice'
(ROOT / 'base_model_audit.json').write_text(json.dumps(BASE_MODEL_AUDIT, indent=2))
'''

FINAL_AUDIT = '''# Packaging verification only. This cell never edits the candidate lists.
from functools import lru_cache as _base_lru_cache
from rdkit import Chem as _base_Chem
from rdkit.Chem.MolStandardize import rdMolStandardize as _base_standardize
import rdkit as _base_rdkit

def _base_load(name):
    _p = ROOT / name
    assert _p.is_file(), 'Missing base audit: ' + name
    return json.loads(_p.read_text())

_base_receipt = _base_load('execution_receipt.json')
_base_v43 = _base_load('v43_execution_receipt.json')
_base_candidates = _base_load('candidate_audit.json')
_base_extlib = _base_load('apex_extlib_audit.json')
_base_sub = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
_base_expected = list(map(str, SAMPLE_IDS))
_base_test_ids = set(pd.read_parquet(COMP / 'test.parquet', columns=['molecule_id']).molecule_id.astype(str))
_base_failures = []
def _base_check(ok, message):
    if not bool(ok):
        _base_failures.append(message)

_base_check(list(_base_sub.columns) == ['molecule_id', 'smiles'], 'Wrong submission columns')
_base_check(_base_sub.molecule_id.tolist() == _base_expected and _base_sub.molecule_id.is_unique, 'Missing, duplicated or reordered output molecule IDs')
_base_check(set(_base_expected) == _base_test_ids, 'Sample and test molecule IDs differ')
_base_check(_base_receipt.get('is_full_run') and _base_receipt.get('processed_molecules') == len(_base_expected), 'Frozen pipeline did not process every molecule')
_base_check(_base_v43.get('placeholder_rows') == 0 and _base_v43.get('processed_molecules') == len(_base_expected), 'Placeholder rows remain')
_base_check(_base_v43.get('main_errors') == 0, 'Base inference reported errors')
_base_check(PIPELINE_DONE and NEURAL_OK and CONSENSUS_OK and SUBMITTED == VARIANT, 'Required baseline or consensus stage failed')
_base_check(all(_s[2] == 'ok' for _s in STAGES), 'Subprocess stage failed')
_base_check(sum('final lists' in _s[0] for _s in STAGES) == 2, 'Both neural scorers did not execute')
_base_check(OUTSIDERS_OK, 'Outside-candidate stage skipped or failed')
_base_check(MERGE_REPORT.get('status') == 'applied', 'Variant M merge skipped or failed')
_base_check(not PARALLAX_DIAGNOSTICS.get('error') and not str(PARALLAX_DIAGNOSTICS.get('status', '')).startswith(('skipped', 'disabled')), 'Physical stage skipped or failed')
_base_check(MASS_REPORT.get('status') == 'on' and MASS_LEAD_REPORT.get('status') == 'ran', 'Mass stages skipped or failed')
_base_check(BASE_NETWORK_AUDIT is not None, 'Network stage did not finish')
_base_check(_base_extlib.get('molecules') == len(_base_expected), 'External-library stage did not finish')
_base_check(PROVENANCE is False and RR8 is False, 'Unexpected experiment enabled')
_base_check(_base_rdkit.__version__ == '2026.03.3', 'Official RDKit version differs')
_base_check(_base_receipt.get('source_sha256') == FROZEN_SHA256, 'Frozen source pin differs')
if BASE_FORCE_FULL_VISIBLE:
    _base_check(len(_base_receipt.get('source_adaptations', [])) == 1, 'Expected one audited full-visible source adaptation')

_base_neural = {}
for _label, _name in [('public', 'neural_public.parquet'), ('second', 'neural_ours.parquet')]:
    _f = pd.read_parquet(ROOT / _name)
    _base_check({'molecule_id', 'smiles', 'neural_ok', 'neural_score'} <= set(_f.columns), 'Neural output lacks required columns: ' + _label)
    _base_check(set(_f.molecule_id.astype(str)) == _base_test_ids, 'Neural output lacks molecules: ' + _label)
    _base_check(_f.neural_ok.fillna(False).astype(bool).all(), 'Neural input or scoring failures: ' + _label)
    _base_check(np.isfinite(pd.to_numeric(_f.neural_score, errors='coerce')).all(), 'Nonfinite neural scores: ' + _label)
    _base_neural[_label] = {'rows': len(_f), 'molecules': int(_f.molecule_id.nunique()), 'all_neural_ok': bool(_f.neural_ok.fillna(False).astype(bool).all())}

# Same stereo-removal/tautomer/InChIKey14 identity convention as frozen cell 47.
_base_tautomer = _base_standardize.TautomerEnumerator()
@_base_lru_cache(maxsize=150000)
def _base_identity(smiles):
    try:
        _m = _base_Chem.MolFromSmiles(smiles)
        if _m is None:
            return None
        _composition = collections.Counter(_a.GetSymbol() for _a in _m.GetAtoms() if _a.GetSymbol() != 'H')
        _base_Chem.RemoveStereochemistry(_m)
        _key = _base_Chem.MolToInchiKey(_base_tautomer.Canonicalize(_m))
        return (_key[:14], tuple(sorted(_composition.items()))) if _key else None
    except (ValueError, RuntimeError, TypeError):
        return None

_base_bad = []
_base_duplicate_identities = []
_base_lengths = []
_base_dummy = ';'.join(['C' + 'C'*_i + 'O' for _i in range(25)])
for _row in _base_sub.itertuples(index=False):
    _guesses = _row.smiles.split(';')
    _base_lengths.append(len(_guesses))
    if not 1 <= len(_guesses) <= 25 or any(not _x.strip() for _x in _guesses):
        _base_bad.append({'molecule_id': _row.molecule_id, 'reason': 'list length/empty token'})
    _ids = [_base_identity(_x) for _x in _guesses]
    if any(_x is None for _x in _ids):
        _base_bad.append({'molecule_id': _row.molecule_id, 'reason': 'invalid SMILES/identity'})
    if len(set(_ids)) < len(_ids):
        _base_duplicate_identities.append({'molecule_id': _row.molecule_id, 'duplicates': len(_ids)-len(set(_ids))})
    if _row.smiles == _base_dummy:
        _base_bad.append({'molecule_id': _row.molecule_id, 'reason': 'fast-mode dummy'})
_base_check(not _base_bad, 'Invalid final output rows')
# Duplicated metric identities are reported, never silently removed or reranked.
_base_audit = {
    'status': 'passed' if not _base_failures else 'failed', 'failures': _base_failures,
    'upstream': 'mathleteutd/casmi26-0-492-test-set-network-rerank',
    'reported_upstream_score': 0.492, 'own_score': None,
    'validation_note': 'Visible execution verifies inference only; no generalization or leaderboard score claimed.',
    'rows': len(_base_sub), 'processed_molecules': _base_receipt.get('processed_molecules'),
    'placeholder_rows': _base_v43.get('placeholder_rows'),
    'min_candidates': min(_base_lengths), 'max_candidates': max(_base_lengths),
    'invalid_rows': _base_bad, 'duplicate_identity_rows': _base_duplicate_identities,
    'submission_sha256': _base_digest(ROOT / 'submission.csv'),
    'source_adaptations': _base_receipt.get('source_adaptations'),
    'real_hidden_rerun': _base_receipt.get('real_hidden_rerun'),
    'full_visible_requested': _base_receipt.get('full_visible_requested'),
    'execution_mode': _base_receipt.get('execution_mode'),
    'models': BASE_MODEL_AUDIT, 'neural': _base_neural, 'stages': STAGES,
    'network': BASE_NETWORK_AUDIT, 'external_library': _base_extlib,
    'physical': PARALLAX_DIAGNOSTICS, 'merge': MERGE_REPORT.get('status'),
    'mass': MASS_REPORT, 'mass_lead': MASS_LEAD_REPORT,
    'disabled_by_original_recipe': ['PROVENANCE', 'RR8'],
}
(ROOT / 'base_final_audit.json').write_text(json.dumps(_base_audit, indent=2, default=str))
assert not _base_failures, 'Base audit failed: ' + '; '.join(_base_failures)
print('BASE FULL EXECUTION VERIFIED', json.dumps({k: _base_audit[k] for k in ('rows', 'processed_molecules', 'placeholder_rows', 'min_candidates', 'max_candidates', 'submission_sha256')}))
'''


def main() -> None:
    SOURCE_DIR.mkdir(exist_ok=True)
    READY.mkdir(exist_ok=True)
    incoming = REPO / "research/review_20261116/public/mathleteutd"
    for name in (UPSTREAM_NAME, "kernel-metadata.json"):
        target = SOURCE_DIR / name
        if not target.exists():
            target.write_bytes((incoming / name).read_bytes())
    original_bytes = (SOURCE_DIR / UPSTREAM_NAME).read_bytes()
    assert sha(original_bytes) == UPSTREAM_SHA256, "Source snapshot changed"
    original = json.loads(original_bytes)
    notebook = copy.deepcopy(original)
    originals = ["".join(c["source"]) for c in original["cells"]]
    patches = {}

    def patch(index: int, source: str, reason: str) -> None:
        notebook["cells"][index]["source"] = source.splitlines(keepends=True)
        patches[index] = reason

    # All prediction/ranking coefficients and the embedded frozen source remain exact.
    patch(2, FULL_MODE + originals[2], "Add named full-visible packaging flag; original configuration unchanged")
    outer_old = "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or TEST_SIGNATURE != '654e030e4173780e945252b4a5adf70b'"
    patch(3, replace_once(originals[3], outer_old, outer_old + " or BASE_FORCE_FULL_VISIBLE"),
          "Allow explicit full-visible execution without spoofing Kaggle environment")

    constants = extract_constants(originals[9])
    frozen_bytes = base64.b64decode(constants["FROZEN_B64"])
    assert sha(frozen_bytes) == constants["FROZEN_SHA256"]
    frozen = json.loads(frozen_bytes)
    frozen30 = "".join(frozen["cells"][30]["source"])
    inner_old = "IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or _sig != '654e030e4173780e945252b4a5adf70b'"
    inner_new = inner_old + " or os.getenv('CASMI_FORCE_FULL_VISIBLE') == '1'"
    assert frozen30.count(inner_old) == 1
    frozen30_full = frozen30.replace(inner_old, inner_new, 1)
    runner = constants["MODULES"]["runner.py"]
    runner_new = replace_once(runner, "    scope={'__name__':'__main__','display':display}\n",
                             "    scope={'__name__':'__main__','display':display}\n    adaptations=[]\n")
    old_exec = "        exec(compile(''.join(c['source']),f'pipeline_cell_{i}','exec'),scope)"
    new_exec = "\n".join([
        "        code=''.join(c['source'])",
        "        if i == 30 and os.getenv('CASMI_FORCE_FULL_VISIBLE') == '1':",
        f"            assert hashlib.sha256(code.encode()).hexdigest() == {sha(frozen30)!r}, 'Frozen full-mode cell changed'",
        f"            old={inner_old!r}",
        f"            new={inner_new!r}",
        "            assert code.count(old) == 1, 'Full-visible source anchor differs'",
        "            before=hashlib.sha256(code.encode()).hexdigest()",
        "            code=code.replace(old,new,1)",
        f"            assert hashlib.sha256(code.encode()).hexdigest() == {sha(frozen30_full)!r}",
        "            adaptations.append(dict(cell=i,kind='explicit_full_visible_mode',flag='CASMI_FORCE_FULL_VISIBLE',before_sha256=before,after_sha256=hashlib.sha256(code.encode()).hexdigest(),old=old,new=new))",
        "        exec(compile(code,f'pipeline_cell_{i}','exec'),scope)",
    ])
    runner_new = replace_once(runner_new, old_exec, new_exec)
    runner_new = replace_once(runner_new, "mode='submission',source_adaptations=[]", "mode='submission',source_adaptations=adaptations")
    runner_new = replace_once(runner_new, "    (root/'execution_receipt.json').write_text", "    real_hidden=bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or scope['_sig'] != '654e030e4173780e945252b4a5adf70b'\n    full_requested=os.getenv('CASMI_FORCE_FULL_VISIBLE') == '1'\n    (root/'execution_receipt.json').write_text")
    runner_new = replace_once(runner_new, "is_full_run=bool(scope['IS_RERUN']),processed_molecules=", "real_hidden_rerun=real_hidden,full_visible_requested=full_requested,\n        execution_mode='hidden_rerun' if real_hidden else ('full_visible' if full_requested else 'smoke_visible'),\n        is_full_run=bool(scope['IS_RERUN']),processed_molecules=")
    assert sha(runner) == constants["MODULE_SHA256"]["runner.py"]
    source9 = replace_once(originals[9], "MODULES['runner.py'] = " + repr(runner), "MODULES['runner.py'] = " + repr(runner_new))
    source9 = replace_once(source9, constants["MODULE_SHA256"]["runner.py"], sha(runner_new))
    patch(9, source9, "Runner executes one exact audited full-visible adaptation; frozen bytes/hash and other seven modules remain unchanged")

    insertion = "OURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)\n"
    patch(12, replace_once(originals[12], insertion, insertion + MODEL_PREFLIGHT),
          "Require original pinned public checkpoint plus a distinct real second scorer; add hashes only")
    marker = "    sub['smiles'] = out; sub.to_csv(sp, index=False)\n"
    status = "    globals()['BASE_NETWORK_AUDIT'] = dict(status='ran', molecules=len(L), with_spectra=len(K), edges=sum(len(v) for v in E.values()) // 2, changed_lists=nch, top1_changed=nt1, lam=LAM, tau=TAU)\n"
    patch(21, replace_once(originals[21], marker, marker + status),
          "Record successful network completion only; prediction code unchanged")

    parity = []
    for i, cell in enumerate(notebook["cells"]):
        source = "".join(cell["source"])
        parity.append(dict(upstream_cell=i, derived_cell=i + 1, type=cell["cell_type"],
                           before_sha256=sha(originals[i]), after_sha256=sha(source),
                           source_unchanged=source == originals[i], reason=patches.get(i, "Exact source parity")))
        cell["id"] = f"upstream-{i:02d}"
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        cell.get("metadata", {}).pop("execution", None)
        cell.get("metadata", {}).pop("papermill", None)

    intro = f"""# Public 0.492 base — complete visible execution

Private packaging of [{UPSTREAM_REF}](https://www.kaggle.com/code/{UPSTREAM_REF}), API version 7, snapshot SHA256 `{UPSTREAM_SHA256}`.
The upstream 0.492 is a reported leaderboard score; this package claims no score until independently measured.
Original attribution/credits and all ranking settings are preserved. This is a baseline execution, with no new signal experiment or training.

`CASMI_FORCE_FULL_VISIBLE=1` selects the original full pipeline for all visible molecules. The frozen source remains byte-identical; its runner records one exact in-memory mode adaptation. The official Kaggle rerun environment is never overwritten.
Extra checks verify distinct checkpoints, real inference coverage, stage completion and the final submission. Metric-equivalent duplicates are reported without changing the answers. A completed visible run validates execution, not generalization.

Dependencies retain the original ten dataset slugs and v80 kernel source. The API availability inventory does not establish historical scored-version equivalence. Original embedded source IDs are preserved in `code_parity_manifest.json`; stale/incomplete embedded attachment metadata is removed from the derived notebook.
"""
    notebook["cells"].insert(0, dict(cell_type="markdown", id="base-provenance", metadata={}, source=intro.splitlines(keepends=True)))
    notebook["cells"].append(dict(cell_type="code", id="base-final-audit", metadata={}, source=FINAL_AUDIT.splitlines(keepends=True), outputs=[], execution_count=None))
    notebook["nbformat_minor"] = 5
    notebook["metadata"].pop("papermill", None)
    kaggle_meta = notebook["metadata"].setdefault("kaggle", {})
    original_sources = kaggle_meta.pop("dataSources", None)
    kaggle_meta.update(isGpuEnabled=True, isInternetEnabled=False, accelerator="nvidiaTeslaT4")
    notebook["metadata"]["base_packaging"] = dict(upstream=UPSTREAM_REF, upstream_sha256=UPSTREAM_SHA256,
        full_visible_flag=FLAG, inference_only=True, prediction_settings_changed=False)

    derived_constants = extract_constants("".join(notebook["cells"][10]["source"]))
    assert derived_constants["FROZEN_B64"] == constants["FROZEN_B64"]
    assert derived_constants["MODEL_PINS"] == constants["MODEL_PINS"]
    for name, source in derived_constants["MODULES"].items():
        assert sha(source) == derived_constants["MODULE_SHA256"][name]
        if name != "runner.py":
            assert source == constants["MODULES"][name]
        compile(source, name, "exec")
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"derived_cell_{i}", "exec")
    for i, cell in enumerate(frozen["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"frozen_cell_{i}", "exec")
    compile(frozen30_full, "frozen_cell_30_full_mode", "exec")
    nbformat.validate(notebook)

    metadata = json.loads((SOURCE_DIR / "kernel-metadata.json").read_text())
    metadata.pop("id_no", None)
    metadata.update(id=SLUG, title="CASMI26 Public 0.492 Base Full Visible Audit", code_file="base.ipynb", is_private=True,
                    enable_gpu=True, enable_tpu=False, enable_internet=False)
    output_bytes = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode()
    (READY / "base.ipynb").write_bytes(output_bytes)
    (READY / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    manifest = dict(upstream_ref=UPSTREAM_REF, upstream_api_version=7, upstream_sha256=UPSTREAM_SHA256,
                    output_sha256=sha(output_bytes), cells=parity, original_embedded_data_sources=original_sources,
                    added_cells=["base-provenance", "base-final-audit"], frozen_sha256=constants["FROZEN_SHA256"],
                    runner_before_sha256=sha(runner), runner_after_sha256=sha(runner_new),
                    frozen_cell30_before_sha256=sha(frozen30), frozen_cell30_execution_sha256=sha(frozen30_full),
                    exact_frozen_cell30_replacement=dict(old=inner_old,new=inner_new),
                    prediction_settings_changed=False, model_pins_unchanged=True,
                    dependency_slugs_unchanged=True, static_validation_only=True,
                    caveat="Upstream public score reported, not reproduced; dataset availability does not prove historical version equivalence.")
    (READY / "code_parity_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    audit = dict(status="static_validation_passed", builder_executes_inference=False, builder_pushes_kaggle=False,
                 runtime_status_file="RUN_STATUS.json",
                 source_sha256=UPSTREAM_SHA256, payload_sha256=sha(output_bytes),
                 nbformat="4.5", original_cells=len(original["cells"]), derived_cells=len(notebook["cells"]),
                 changed_source_cells=sorted(patches), exact_source_cells=len(original["cells"])-len(patches),
                 frozen_source_byte_identical=True, model_pins_unchanged=True,
                 compiled_top_level_cells=True, compiled_modules=True, compiled_frozen_cells=True,
                 no_ranking_parameters_changed=True, payload=str(READY),
                 expected_runtime_artifacts=["base_model_audit.json", "execution_receipt.json", "v43_execution_receipt.json", "base_final_audit.json", "submission.csv"])
    (HERE / "BUILD_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
