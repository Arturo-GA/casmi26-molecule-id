import os, json, hashlib
from pathlib import Path
import pandas as pd

def _n480_sha(path):
    _n480_digest=hashlib.sha256()
    with Path(path).open('rb') as _n480_handle:
        for _n480_block in iter(lambda:_n480_handle.read(8 << 20),b''):
            _n480_digest.update(_n480_block)
    return _n480_digest.hexdigest()

N480_PARENT_REF='bgunshui/casmi26-480-neural-ensemble'
N480_PARENT_VERSION=2
N480_PARENT_SCRIPT_VERSION_ID=364699681
N480_PARENT_CODE_SHA256=['d38a6741e3e97e8e8e91599d45e912663d76520edfc2ff94038fc0789560b783', '5f407becd26523267665876fd8eca7f590921305f30e84c9ecc312b89765a857', 'a39902b5293e44366a19d37d142ad6f9bf01e7350a5d97ec5d850cc78a4f8ff0', 'c4f88296f5f2444a1553d0f1b02f2dc517a63ca586c83a1a07f07794dd5f2391', '4f2e1794c8025bba19c85eeda8e79597014b936e2f7e301b7fb58c9522fb7c14', '43ebebd1ac4f9d788d490ea21b92dfeda70f31402d48ac84a40dffb4f5262372', '0323f9663d876f8d3b4fb355f4e4a30f26d6e890479422e3a49314e0006d6d09', '43202d71bcede058392ecaa84c6503fd30aad213f6ca37c1323bf0f81b6a1d93', '1349016a89bbe50fb07dd303408a780609b8c95032361175d5a54099f22e3044', 'bf3e40abb1b41a5532c06cce4b3f6c374e3b2cd2b95745136c200a7e8d2c0112', 'ad49c2840a20afa535528824190142a71d2d6329f467bd6eb48bd92a47f307f0', '06093f589a8de6a5cf0f7cb1cd36f3d7cb6af8555f1528a2e0624bf3f85db42d', 'e6d9752ee7f4967653d7ccaac9ca1e6575c2d79d7be47fceaaf312e869cdfd97']
_n480_candidates=(
    Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
    Path('/kaggle/input/enveda-casmi26-molecule-id-mass-spectra'),
    Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'),
)
N480_COMP=next(
    path for path in _n480_candidates
    if (path/'test.parquet').is_file() and (path/'sample_submission.csv').is_file()
)
_n480_spectrum_ids=pd.read_parquet(
    N480_COMP/'test.parquet', columns=['spectrum_id']
).spectrum_id.astype(str)
N480_TEST_SIGNATURE=hashlib.md5(
    ','.join(sorted(_n480_spectrum_ids)).encode()
).hexdigest()
N480_EXECUTE_FULL=(
    bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))
    or N480_TEST_SIGNATURE!='654e030e4173780e945252b4a5adf70b'
)
_n480_sample=pd.read_csv(
    N480_COMP/'sample_submission.csv', dtype=str, keep_default_na=False
)
if list(_n480_sample.columns)!=['molecule_id','smiles']:
    raise RuntimeError('sample submission columns drift')
if _n480_sample.empty:
    raise RuntimeError('sample submission is empty')
_n480_sample_ids=_n480_sample.molecule_id.astype(str)
if not _n480_sample_ids.str.strip().map(bool).all():
    raise RuntimeError('sample molecule IDs are blank')
if not _n480_sample_ids.is_unique:
    raise RuntimeError('sample molecule IDs are duplicated')
N480_OUTPUT_ID_SIGNATURE=hashlib.md5(
    ','.join(_n480_sample_ids).encode()
).hexdigest()
if not N480_EXECUTE_FULL and N480_OUTPUT_ID_SIGNATURE!='40b8087db0b560daca5d9b1b9eb118d4':
    raise RuntimeError('visible output identity drift')
if not N480_EXECUTE_FULL:
    _n480_carrier=_n480_sample.copy()
    _n480_carrier['smiles']='CCO'
    _n480_carrier.to_csv('/kaggle/working/submission.csv', index=False)
_n480_binding={
    'status':'PASS_N480_EXACT_PARENT_INPUT_BINDING',
    'parent_ref':N480_PARENT_REF,
    'parent_version':N480_PARENT_VERSION,
    'parent_script_version_id':N480_PARENT_SCRIPT_VERSION_ID,
    'parent_displayed_score':'0.480',
    'test_signature':N480_TEST_SIGNATURE,
    'output_id_signature':N480_OUTPUT_ID_SIGNATURE,
    'competition_rerun':bool(N480_EXECUTE_FULL),
    'visible_carrier_only':not N480_EXECUTE_FULL,
    'sample_test_id_set_asserted':False,
    'pre_parent_model_scan':False,
    'runtime_guard_policy':'exact_scored_parent',
}
Path('/kaggle/working/N480_EXACT_PARENT_INPUT_BINDING.json').write_text(
    json.dumps(_n480_binding, indent=2, sort_keys=True)+'\n', encoding='utf-8'
)
print('N480 exact-parent gate', 'hidden' if N480_EXECUTE_FULL else 'carrier')

N480_DYNAMIC_ROOT=None
