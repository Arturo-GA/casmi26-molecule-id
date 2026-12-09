"""Run the pinned FLARE encoders and compare native DGL with a dense adjacency implementation."""
import argparse
import ast
from collections import defaultdict
from functools import partial
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Optional

import numpy as np
from rdkit import Chem, RDLogger
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

HERE = Path(__file__).resolve().parent
UP = HERE / "upstream/flare"
FIXTURE = ["CCO","c1ccccc1","CC(=O)OC1=CC=CC=C1C(=O)O","CC(C)C1=CC=C(C=C1)C(C)C(=O)O","CCN(CC)CC","OC1CCCCC1"]


def original(path, names, scope):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    assert {node.name for node in selected} == set(names)
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=future + selected, type_ignores=[]), str(path), "exec"), scope)
    return scope


def weights(ckpt, prefix):
    return {key.removeprefix(prefix): value for key,value in ckpt.items() if key.startswith(prefix)}


class Model:
    def __init__(self, backend, device):
        self.backend, self.device = backend, torch.device(device)
        path = HERE / "upstream/pretrained_models/flare.ckpt"
        assert sha256(path.read_bytes()).hexdigest() == "78d0be3cc488b2cccaa39cdcdf4fe1abe05aa22a76007f5ba7095a72fa93b9e0"
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        args = SimpleNamespace(**ckpt["hyper_parameters"])
        assert args.gnn_channels == [128,256,512] and args.model == "filipContrastive"
        scope = {"torch":torch,"nn":nn,"F":F,"np":np,"re":re,"CHEM_ELEMS_SMALL":list(args.element_list),
                 "SpecTransform":object,"MolTransform":object,"Chem":Chem,"Optional":Optional}
        original(UP/"models/encoders.py", ["MLP"], scope)
        original(UP/"models/spec_encoder.py", ["SpecFormulaTransformer"], scope)
        self.spec = scope["SpecFormulaTransformer"](args)
        self.spec.load_state_dict(weights(ckpt["state_dict"], "spec_enc_model."), strict=True)
        self.spec.eval().to(self.device)
        original(UP/"utils/general.py", ["filip_similarity_batch"], scope)
        self.similarity = scope["filip_similarity_batch"]
        original(UP/"data/transforms.py", ["MolToGraph","SpecFormulaFeaturizer"], scope)
        norm = [102,59,25,13,3,6,6,17,4,4,1,1,5,2]
        self.tokenizer = scope["SpecFormulaFeaturizer"](True, max_mz=1000, element_list=list(args.element_list),
                                                        formula_normalize_vector=np.array(norm))
        molweights = weights(ckpt["state_dict"], "mol_enc_model.")
        if backend == "native":
            import dgl
            import dgllife.utils as chemutils
            from dgllife.model import GCN, GAT
            scope.update(dgl=dgl, chemutils=chemutils, GCN=GCN, GAT=GAT)
            original(UP/"models/mol_encoder.py", ["MolEnc"], scope)
            self.graph_transform = scope["MolToGraph"]("full", "full", list(args.element_list))
            self.mol = scope["MolEnc"](args, 78)
            self.mol.load_state_dict(molweights, strict=True)
            # DGL's original CPU binary is sufficient for the molecular encoder.
            self.mol.eval()
            self.dgl = dgl
        else:
            featurizers = ["one_hot_encoding","ConcatFeaturizer","BaseAtomFeaturizer","atom_mass","atom_type_one_hot",
                           "bond_type_one_hot","atom_degree_one_hot","atom_total_degree_one_hot","atom_explicit_valence_one_hot",
                           "atom_implicit_valence_one_hot","atom_hybridization_one_hot","atom_total_num_H_one_hot",
                           "atom_formal_charge_one_hot","atom_num_radical_electrons_one_hot","atom_is_aromatic_one_hot",
                           "atom_is_in_ring_one_hot","atom_chiral_tag_one_hot"]
            fs = original(HERE/"dgl_source/dgllife/utils/featurizers.py", featurizers,
                          dict(Chem=Chem,np=np,torch=torch,itertools=itertools,partial=partial,defaultdict=defaultdict,
                               F=SimpleNamespace(zerocopy_from_numpy=torch.from_numpy)))
            scope["chemutils"] = SimpleNamespace(**{name:fs[name] for name in featurizers})
            obj = scope["MolToGraph"].__new__(scope["MolToGraph"])
            obj.atom_feature = "full"
            self.atom_features = obj._get_atom_featurizer(list(args.element_list))
            self.layers = [{k.removeprefix(f"GNN.gnn_layers.{i}."):v.to(self.device) for k,v in molweights.items()
                            if k.startswith(f"GNN.gnn_layers.{i}.")} for i in range(len(args.gnn_channels))]

    def spectrum(self, tokens):
        # The canonical loader has already sorted and filtered the measured peaks by m/z.
        rows = self.tokenizer._featurize_formula([f for f,_ in tokens]) / self.tokenizer.formula_normalize_vector
        feature = np.column_stack((rows, [v for _,v in tokens])).astype(np.float32)
        return self.spec(torch.from_numpy(feature).to(self.device)[None])[0]

    def molecules(self, smiles):
        if self.backend == "native":
            graphs = [self.graph_transform.from_smiles(s) for s in smiles]
            counts = [g.num_nodes() for g in graphs]
            graph = self.dgl.batch(graphs)
            values = self.mol(graph).to(self.device).split(counts)
            return list(values)
        mols = [Chem.MolFromSmiles(s) for s in smiles]
        counts = [m.GetNumAtoms() for m in mols]
        maximum = max(counts)
        adjs = torch.zeros(len(mols), maximum, maximum)
        xs = []
        for i, (m,n) in enumerate(zip(mols, counts, strict=True)):
            # DGLLife uses both directions for every bond and one self loop per atom.
            adjs[i,:n,:n] = torch.from_numpy(Chem.GetAdjacencyMatrix(m).astype(np.float32) + np.eye(n,dtype=np.float32))
            xs.append(self.atom_features(m)["h"])
        adj = adjs.to(self.device)
        h = pad_sequence(xs, batch_first=True).to(self.device)
        for l in self.layers:
            messages = torch.bmm(adj,h) @ l["graph_conv.weight"] + l["graph_conv.bias"]
            residual = F.linear(h,l["res_connection.weight"],l["res_connection.bias"])
            h = F.relu(messages) + F.relu(residual)
            h = F.batch_norm(h.transpose(1,2),l["bn_layer.running_mean"],l["bn_layer.running_var"],
                             l["bn_layer.weight"],l["bn_layer.bias"],training=False).transpose(1,2)
        return [h[i,:n] for i,n in enumerate(counts)]

    def scores(self, tokens, molecules):
        mol = pad_sequence(molecules,batch_first=True)
        lengths = torch.tensor([len(x) for x in molecules],device=self.device)
        molmask = torch.arange(mol.shape[1],device=self.device)[None] < lengths[:,None]
        query = tokens.expand(len(molecules),-1,-1)
        peakmask = torch.ones(query.shape[:2],dtype=torch.bool,device=self.device)
        return self.similarity(query,mol,peakmask,molmask).cpu().numpy()


def score_panel(model, name, run_dir, backend):
    path = run_dir / f"{name}_inputs.json"
    freeze = json.loads((run_dir / "input_freeze.json").read_bytes())
    expected = freeze["panels"][name]["inputs_sha"]
    assert sha256(path.read_bytes()).hexdigest() == expected
    data = json.loads(path.read_bytes())
    modes = ["primary", "stereo", "tautomer"] if freeze.get("sensitivities") else ["primary"]
    results = {mode: {} for mode in modes}
    for mid, row in data.items():
        queries = [model.spectrum(view) for view in row["views"]]
        control = model.spectrum([[row["formula"], 1.1]])
        primary = {key: (smiles,) for key, smiles in row["candidates"].items()}
        representations = {"primary": primary}
        if freeze.get("sensitivities"):
            stereo = {key: (row["stereo"].get(key, smiles[0]),) for key, smiles in primary.items()}
            representations["stereo"] = stereo
            representations["tautomer"] = {key: row["tautomer"].get(key, smiles) for key, smiles in stereo.items()}
        unique = sorted({smiles for arm in representations.values() for graphs in arm.values() for smiles in graphs})
        graph_scores = {}
        for start in range(0, len(unique), 48):
            batch = unique[start:start + 48]
            mol = model.molecules(batch)
            real = np.mean(np.stack([model.scores(query, mol) for query in queries]), axis=0)
            prior = model.scores(control, mol)
            assert np.isfinite(real).all() and np.isfinite(prior).all()
            graph_scores.update({smiles: (float(s), float(c)) for smiles, s, c in zip(batch, real, prior, strict=True)})
        for mode, candidates in representations.items():
            results[mode][mid] = {key: np.mean([graph_scores[smiles] for smiles in graphs], axis=0).tolist()
                                  for key, graphs in candidates.items()}
    for mode, scores in results.items():
        suffix = "" if mode == "primary" else f"_{mode}"
        output = run_dir / f"{name}_{backend}_scores{suffix}.json"
        output.write_text(json.dumps(scores, separators=(",", ":"), sort_keys=True), encoding="utf-8")
        print(output.name, len(scores), sum(map(len, scores.values())), sha256(output.read_bytes()).hexdigest(), flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("native","dense"), required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--panel", choices=("rypar","ciead","myco","all"))
    p.add_argument("--run-dir", type=Path, default=HERE / "corrected")
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model = Model(args.backend,args.device)
    if args.fixture:
        tokens = model.spectrum([["C2H4O",.42],["C7H6O2",1.1]])
        mol = model.molecules(FIXTURE)
        path = HERE / f"fixture_{args.backend}_{args.device.split(':')[0]}.npz"
        np.savez(path, tokens=tokens.cpu().numpy(), scores=model.scores(tokens,mol),
                 **{f"mol{i}":v.cpu().numpy() for i,v in enumerate(mol)})
        print(path.name, flush=True)
    if args.panel:
        panels = ("rypar", "ciead", "myco") if args.panel == "all" else (args.panel,)
        for name in panels:
            score_panel(model, name, args.run_dir, args.backend)


if __name__ == "__main__":
    main()
