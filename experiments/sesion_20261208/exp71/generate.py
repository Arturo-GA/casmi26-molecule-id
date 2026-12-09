"""Offline TTT-MSMS predictions and a sealed experimental-spectrum control."""

import argparse
from collections import Counter
from hashlib import blake2b, file_digest
import json
import os
from pathlib import Path
import pickle
import sys
from time import monotonic


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = HERE / 'assets'
PROTOCOL = HERE / 'PROTOCOL.md'
PANELS = {'rypar': 'exp03/panel', 'ciead': 'exp03/panel/ciead', 'myco': 'exp07/myco_panel'}
POSITIVE = '[M+H]+'
sys.path[:0] = [str(HERE / 'site'), str(HERE / 'upstream/src'), str(ROOT / 'exp03')]
os.environ.setdefault('HF_HOME', str(HERE / 'hf_cache'))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from evaluate_rescues import key


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def save(path, rows):
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def stable(text):
    return blake2b(text.encode(), digest_size=12).digest()


def peaks(row, cutoff=np.inf):
    mz = np.asarray(row['ms2_mzs'], dtype=float)
    intensity = np.asarray(row['ms2_normalized_intensities'], dtype=float) * 100
    qualified = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (mz < cutoff) & (intensity > 1)
    return np.stack((mz[qualified], intensity[qualified]), axis=-1).tolist()


def prepare():
    parent = ROOT / 'exp64/blind.json'
    assert sha(parent) == read(ROOT / 'exp64/freeze.json')['blind']
    base = read(parent)
    selected_formula = {}
    inputs = {'exp64': sha(parent)}
    for parent_dir, receipt, field in (('exp61', 'freeze.json', 'selection'), ('exp62', 'freeze.json', 'cohort')):
        path = ROOT / parent_dir / 'cohort.json'
        assert sha(path) == read(ROOT / parent_dir / receipt)[field]
        inputs[parent_dir] = sha(path)
        selected_formula[parent_dir] = read(path)
    cases = {}
    for panel, folder in PANELS.items():
        source = ROOT / folder / 'blind/casmi_blind_panel.parquet'
        assert sha(source) == read(source.with_name('blind_manifest.json'))['sha256']
        inputs[panel] = sha(source)
        table = pd.read_parquet(source)
        candidates = {}
        for mid, rows in table[table.adduct.eq(POSITIVE)].groupby('molecule_id'):
            options = [(peaks(row), row) for row in rows.to_dict('records')]
            p, best = min(options, key=lambda x: (-len(x[0]), x[1]['spectrum_id']))
            if len(p) >= 4:
                candidates[mid] = best
        formulas = selected_formula['exp61'][panel] | selected_formula['exp62'][panel]
        assert len(formulas) == len(selected_formula['exp61'][panel]) + len(selected_formula['exp62'][panel])
        cases[panel] = {}
        for mid in sorted(set(formulas) & set(candidates), key=lambda word: stable('exp71:' + word)):
            real = candidates[mid]
            formula = formulas[mid]['formula']
            mz = float(real['precursor_mz'])
            others = sorted((abs(mz - float(s['precursor_mz'])), j) for j, s in candidates.items()
                            if j != mid and abs(mz - float(s['precursor_mz'])) >= 0.03)
            for _, donor in others:
                wrong = peaks(candidates[donor], mz)
                if len(wrong) < 4:
                    continue
                cases[panel][mid] = {
                    'formula': formula, 'base': base[panel][mid]['actual']['frnet_ice_tail'],
                    'precursor_mz': mz, 'spectrum_id': real['spectrum_id'],
                    'real': peaks(real), 'donor': wrong, 'donor_id': donor,
                    'donor_spectrum_id': candidates[donor]['spectrum_id'],
                }
                break
            if len(cases[panel]) == 8:
                break
    path = HERE / 'blind_cohort.json'
    save(path, cases)
    save(HERE / 'cohort_freeze.json', {'protocol': sha(PROTOCOL), 'cohort': sha(path), 'input_sha256': inputs,
                                    'counts': {k: len(v) for k, v in cases.items()}})
    print({k: len(v) for k, v in cases.items()}, flush=True)


class TokenizerLoader(pickle.Unpickler):
    allowed = {
        ('transformers.tokenization_utils_fast', 'PreTrainedTokenizerFast'),
        ('tokenizers', 'Tokenizer'), ('tokenizers.models', 'Model'),
        ('analytical_fm.data.preprocessing.msms_text', 'MSMSTextPreprocessor'),
        ('analytical_fm.data.preprocessing.no_action', 'NoActionPreprocessor'),
    }

    def find_class(self, module, name):
        if module.startswith('mmbart.'):
            module = 'analytical_fm' + module[len('mmbart'):]
        if (module, name) not in self.allowed:
            raise pickle.UnpicklingError(f'Unexpected tokenizer class {module}.{name}')
        return super().find_class(module, name)


def load(device, formula_length):
    import torch
    import yaml
    from analytical_fm.data.datamodules import MultiModalDataCollator
    from analytical_fm.modeling.wrapper import HFWrapper

    receipt = read(ASSETS / 'download_receipt.json')
    inventory = {r['path']: r for r in read(HERE / 'hf_inventory.json') if r['type'] == 'file'}
    for target, source in (('preprocessor.pkl', 'msg/preprocessor.pkl'), ('ttt-msg.ckpt', 'msg/ttt-msg/ttt-msg.ckpt')):
        assert receipt['files'][target]['sha256'] == inventory[source]['lfs']['oid'] == sha(ASSETS / target)
    with (ASSETS / 'preprocessor.pkl').open('rb') as file:
        data_config, preprocessor = TokenizerLoader(file).load()
    options = yaml.safe_load((ASSETS / 'config.yaml').read_text(encoding='utf-8'))['model']
    options['model_name'] = str(ASSETS / 'bart_base')
    model = HFWrapper(data_config=data_config, target_tokenizer=preprocessor['Smiles'], num_steps=100, **options)
    checkpoint = torch.load(ASSETS / 'ttt-msg.ckpt', map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    model.to(device)
    collator = MultiModalDataCollator(preprocessor, data_config, options['model_type'], dataset=None,
                                      max_source_length={'Formula': formula_length}, max_target_length=128)
    return model, collator, preprocessor, receipt


def structures(raw, formula):
    seen = {}
    valid = exact = 0
    for entry in raw:
        candidate = ''.join(entry.split())
        molecule = Chem.MolFromSmiles(candidate)
        if molecule is None or not molecule.GetNumAtoms() or len(Chem.GetMolFrags(molecule)) != 1:
            continue
        valid += 1
        if Chem.GetFormalCharge(molecule) or rdMolDescriptors.CalcMolFormula(molecule) != formula:
            continue
        exact += 1
        identity = key(candidate)
        if identity:
            seen.setdefault(identity, candidate)
    return {'beams': len(raw), 'raw': raw, 'valid': valid, 'formula_matches': exact,
            'structures': list(seen.items())}


def infer(device, smoke):
    import torch

    torch.set_num_threads(5)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    protocol = read(HERE / 'cohort_freeze.json')
    cohort_path = HERE / 'blind_cohort.json'
    assert sha(cohort_path) == protocol['cohort'] and sha(PROTOCOL) == protocol['protocol']
    panel_cases = read(cohort_path)
    rows = [(panel, mid, row) for panel, cases in panel_cases.items() for mid, row in cases.items()]
    if smoke:
        rows = rows[:1]
    start = monotonic()
    model, collator, tokenizers, assets = load(device, 32)
    print('Model loaded in', round(monotonic()-start, 2), 'seconds', flush=True)
    length = max(len(tokenizers['Formula'](row['formula'], padding=False)['input_ids'])
                 for cases in panel_cases.values() for row in cases.values())
    collator.max_source_length = {'Formula': length + 5}
    print('Fixed input formula padding', length + 5, flush=True)
    result = {}
    beams = 2 if smoke else 20
    RDLogger.DisableLog('rdApp.*')
    for panel, mid, row in rows:
        start = monotonic()
        encoder, padding = collator.prepare_encoder_input(
            {'Formula': [row['formula']] * 2, 'MSMS': [row['real'], row['donor']]}, 'pt')
        formula_ids = encoder['Formula'].T
        if torch.any(formula_ids.eq(tokenizers['Formula'].unk_token_id)):
            result[mid] = {'panel': panel, 'formula': row['formula'], 'state': 'unsupported_formula_token'}
            continue
        spec_ids = encoder['MSMS'].T
        if torch.equal(spec_ids[0], spec_ids[1]):
            result[mid] = {'panel': panel, 'formula': row['formula'], 'state': 'spectra_tokenized_identically'}
            continue
        payload = {'encoder_input': {name: values.to(device) for name, values in encoder.items()},
                   'encoder_pad_mask': padding.to(device)}
        with torch.inference_mode():
            sequence = model.generate(payload, n_beams=beams)
        raw = tokenizers['Smiles'].batch_decode(sequence.detach().cpu(), skip_special_tokens=True)
        assert len(raw) == beams * 2
        result[mid] = {'panel': panel, 'formula': row['formula'], 'donor': row['donor_id'], 'state': 'complete',
                       'real': structures(raw[:beams], row['formula']),
                       'permuted': structures(raw[beams:], row['formula']),
                       'duration_seconds': round(monotonic()-start, 3)}
        print(panel, mid, len(result[mid]['real']['structures']), len(result[mid]['permuted']['structures']),
              result[mid]['duration_seconds'], 's', flush=True)
    name = 'smoke' if smoke else 'pilot'
    path = HERE / f'{name}.json'
    save(path, result)
    save(HERE / f'{name}_freeze.json', {'prediction': sha(path), 'protocol': sha(PROTOCOL), 'cohort': sha(cohort_path),
                                       'source_sha256': sha(Path(__file__)), 'device': device, 'torch': torch.__version__,
                                       'beams': beams, 'cases': len(result), 'assets': assets,
                                       'max_gpu_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'smoke', 'pilot'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare()
    else:
        infer(args.device, smoke=args.phase == 'smoke')
