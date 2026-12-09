"""Use the published MARINA inference methods with a bare PyTorch module."""

import ast
from collections import Counter
from hashlib import file_digest
import json
import logging
import pickle
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from rdkit import Chem
import torch
from torch import nn
from torch.nn import functional as F

from download import ASSETS, CODE


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verified_sources():
    manifest = read(ASSETS / 'manifest.json')
    assert all(digest(ASSETS / p) == v['sha256'] for p, v in manifest['sources'].items())
    assert all(digest(CODE / p) == h for p, h in manifest['upstream'].items())
    return manifest


def definitions(file, names=None):
    tree = ast.parse((CODE / ('src/modules/' + file)).read_text(encoding='utf-8'))
    related = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and (names is None or node.name in names):
            related.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in (names or ()) for t in node.targets):
            related.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in (names or ()):
            related.append(ast.Assign(targets=[node.target], value=node.value))
    return related


def exec_definitions(nodes, namespace, label):
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), label, 'exec'), namespace)


def inference_namespace():
    namespace = dict(torch=torch, nn=nn, F=F, np=np, List=List, Optional=Optional, Sequence=Sequence,
                     Tuple=Tuple, Dict=Dict, MARINAArgs=SimpleNamespace, FPLoader=object,
                     logger=logging.getLogger('exp60.marina'))
    code = []
    code += definitions('core/const.py', {'FORMULA_ELEMENTS', 'SELF_ATTN_INPUTS'})
    code += definitions('data/encoder.py')
    code += definitions('loss/cosine.py', {'BCECosineHybridLoss'})
    code += definitions('data/inputs.py', {'normalize_mass_spec'})
    nodes = definitions('marina/model.py', {'CrossAttentionBlock', 'FormulaEncoder', 'MARINA'})
    layer = next(n for n in nodes if n.name == 'MARINA')
    assert ast.unparse(layer.bases[0]) == 'pl.LightningModule'
    layer.bases = [ast.Attribute(value=ast.Name(id='nn', ctx=ast.Load()), attr='Module', ctx=ast.Load())]
    layer.body = [n for n in layer.body if isinstance(n, ast.FunctionDef) and n.name in ('__init__', 'forward')]
    exec_definitions(code + nodes, namespace, 'verified MARINA inference source')
    network = namespace['MARINA']
    network.global_rank = 0
    return network, namespace['normalize_mass_spec']


def load_network(device):
    network, normalize = inference_namespace()
    safe = torch.load(ASSETS / 'model.ckpt', map_location='cpu', weights_only=True, mmap=True)
    assert safe['epoch'] == 616 and safe['global_step'] == 531_854
    model = network(SimpleNamespace(**read(ASSETS / 'params.json')), fp_loader=None)
    state = model.load_state_dict(safe['state_dict'], strict=True)
    assert not state.missing_keys and not state.unexpected_keys
    return model.to(device).eval(), normalize


class PrimitiveVocabulary(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'MARINA vocabulary may not load a global: {module}.{name}')


def fingerprints():
    scope = dict(Chem=Chem, Optional=Optional, Iterable=Iterable, Dict=Dict, Tuple=Tuple,
                 Counter=Counter, MULTIPLICITY_CAP=5, Multiplicity=Tuple[str, int])
    exec_definitions(definitions('data/smiles.py', {'MAX_PASSES', 'canonicalize_smiles'}), scope,
                     'verified MARINA canonical SMILES')
    canonical = scope['canonicalize_smiles']
    scope['_canonicalize_fixed_point'] = canonical
    exec_definitions(definitions('data/fp_utils.py', {'canonicalize_smiles', '_substructure_occurrences',
                                                     'count_substructure_multiplicities'}), scope,
                     'verified MARINA fingerprint definitions')
    with (ASSETS / 'bitinfo_to_idx.pkl').open('rb') as f:
        vocab = PrimitiveVocabulary(f).load()
    assert isinstance(vocab, dict) and sorted(vocab.values()) == list(range(16_384))
    multip = scope['count_substructure_multiplicities']

    def columns(smiles):
        try:
            features = multip(smiles, 10, cap=1 << 30, dedup=True)
        except ValueError:
            return np.empty(0, dtype=np.int64)
        return np.array(sorted(vocab[f] for f in features if f in vocab), dtype=np.int64)

    return canonical, columns
