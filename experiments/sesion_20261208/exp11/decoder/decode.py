"""Generate formula-matched FRIGID candidates from blinded MIST probabilities."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import time

from common import ATOMS, HERE, TOKENIZER, UPSTREAM, UPSTREAM_REVISION, configure, digest, formula_counts, tokenizer

configure()
import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from dlm.model import DLM
import dlm.model as upstream_model
from dlm.sampler import Sampler, Slicer
from dlm.utils.formula_encoder import FormulaEncoder
from length_prior import draw

BITS = 4096
THRESHOLD = 0.187
MORGAN = GetMorganGenerator(radius=2, fpSize=BITS)


def load_input(path):
    with np.load(path, allow_pickle=False) as bundle:
        ids, formulas, values = (bundle[field] for field in ("molecule_id", "formula", "probabilities"))
    if (ids.ndim != 1 or formulas.shape != ids.shape or ids.dtype.kind not in "US" or formulas.dtype.kind not in "US"
            or values.shape != (len(ids), BITS) or values.dtype != np.float32):
        raise ValueError("Expected Unicode/bytes id and formula vectors plus float32 (n,4096) probabilities")
    ids, formulas = ids.astype(str), formulas.astype(str)
    if not len(ids) or len(set(ids)) != len(ids) or any(not i for i in ids):
        raise ValueError("Molecule IDs must be non-empty and unique")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Fingerprint probabilities must be finite and in [0,1]")
    return ids, formulas, values


def create_sampler(device):
    receipt = json.loads((HERE / "release_receipt.json").read_bytes())
    checkpoint_path = HERE / "DLM.ckpt"
    if digest(checkpoint_path) != receipt["checkpoint_sha256"]:
        raise ValueError("DLM checkpoint fails official archive receipt")
    # The official Lightning checkpoint contains OmegaConf configuration and RNG state.
    # Load only after verifying the archive and this extracted member's recorded SHA-256.
    with checkpoint_path.open("rb") as checkpoint_file:
        mapped = checkpoint_file.read(4) == b"PK\x03\x04"
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=mapped)
    config = saved["hyper_parameters"]["config"]
    if isinstance(config, dict):
        from omegaconf import OmegaConf
        config = OmegaConf.create(config)
    tk = tokenizer()
    upstream_model.get_tokenizer = lambda: tk
    model = DLM(config)
    state = dict(saved["state_dict"])
    extras = state.keys() - model.state_dict().keys()
    if extras:
        # The upstream shared-attention loader drops this legacy unused branch.
        prefix = "fingerprint_conditioner.cross_attention_layers."
        if not model.use_shared_cross_attention or any(not name.startswith(prefix) for name in extras):
            raise ValueError(f"Unexpected learned state names: {sorted(extras)}")
        for name in extras:
            del state[name]
    incompatible = model.load_state_dict(state, strict=True)
    assert set(incompatible.missing_keys) <= {"token_atom_counts", "formula_loss_atom_weights"}
    assert not incompatible.unexpected_keys
    assert model.use_formula_conditioning and model.use_fingerprint_conditioning
    assert tuple(FormulaEncoder.ATOM_VOCAB) == ATOMS and model.fingerprint_bits == BITS
    expected_vocab = len(tk) if config.training.get("use_bracket_safe") else tk.vocab_size
    assert model.backbone.config.vocab_size == expected_vocab
    if model.ema:
        model.ema.load_state_dict(saved["ema"])
        assert all(a.shape == b.shape for a, b in
                   zip(model.ema.shadow_params, [x for x in model.backbone.parameters() if x.requires_grad],
                       strict=True))
        model.ema.copy_to(model.backbone.parameters())
    del saved, state
    sampler = attach_sampler(model, tk, device)
    return sampler, receipt, model.ema is not None, len(extras)


def attach_sampler(model, tk, device):
    # Use the upstream denoising path while keeping model loading and tokenizer local.
    sampler = Sampler.__new__(Sampler)
    sampler.model = model.eval().to(device)
    sampler.slicer = Slicer()
    sampler.dot_index = tk(".")["input_ids"][1]
    sampler.pad_index = tk.pad_token_id
    sampler.mdlm = model.mdlm
    sampler.mdlm.to_device(device)
    sampler.fingerprint_bits = model.fingerprint_bits
    sampler.max_position_embeddings = int(model.config.model.max_position_embeddings)
    return sampler


def qualify(smiles, wanted, target):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if formula_counts(CalcMolFormula(mol)) != wanted:
        return None
    Chem.RemoveStereochemistry(mol)
    match = Chem.MolToInchiKey(mol)[:14]
    score = DataStructs.TanimotoSimilarity(target, MORGAN.GetFingerprint(mol))
    return dict(smiles=Chem.MolToSmiles(mol), inchikey14=match, tanimoto=score) if match else None


def generate(sampler, qid, formula, probabilities, prior_counts, prior_lengths, args):
    counts = formula_counts(formula)
    if not counts:
        return dict(molecule_id=qid, formula=formula, status="invalid_formula", attempted=0, candidates=[])
    active = probabilities >= THRESHOLD
    fingerprint = active.astype(np.float32)
    target = DataStructs.ExplicitBitVect(BITS)
    target.SetBitsFromList(np.flatnonzero(active).tolist())
    lengths_used = []
    candidates = {}
    decoded, matched = 0, 0
    rng = np.random.default_rng(int.from_bytes(sha256(f"{args.seed}:{qid}".encode()).digest()[:8], "little"))
    torch.manual_seed(int(rng.integers(0, 2**31)))
    random.seed(int(rng.integers(0, 2**31)))
    started = time.perf_counter()
    for index in range(0, args.samples, args.batch_size):
        size = min(args.batch_size, args.samples - index)
        lengths = draw(counts, prior_counts, prior_lengths, rng, size, sampler.max_position_embeddings)
        lengths_used.extend(lengths)
        samples = sampler.unified_conditioned_generation(
            formula=formula, fingerprint=fingerprint, num_samples=size,
            softmax_temp=1.0, randomness=10.0, target_lengths=lengths, min_add_len=2)
        decoded += len(samples)
        for smiles in samples:
            hit = qualify(smiles, counts, target)
            if hit is None:
                continue
            matched += 1
            previous = candidates.get(hit["inchikey14"])
            if previous is None or (-hit["tanimoto"], hit["smiles"]) < (-previous["tanimoto"], previous["smiles"]):
                candidates[hit["inchikey14"]] = hit
    return dict(molecule_id=qid, formula=formula, status="generated", attempted=args.samples,
                decoded=decoded, exact_formula_samples=matched, active_bits=int(active.sum()),
                target_lengths=lengths_used, seconds=time.perf_counter() - started,
                candidates=sorted(candidates.values(), key=lambda r: (-r["tanimoto"], r["inchikey14"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=115909)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = parser.parse_args()
    if args.samples < 1 or args.batch_size < 1 or args.output.exists():
        parser.error("Positive sample/batch counts and a fresh output are required")
    args.output.resolve().relative_to(HERE)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA but GPU is unavailable")
    ids, formulas, vectors = load_input(args.input)
    prior_path = HERE / "train_length_prior.npz"
    prior_receipt = json.loads((HERE / "length_receipt.json").read_bytes())
    assert digest(prior_path) == prior_receipt["prior_sha256"]
    with np.load(prior_path, allow_pickle=False) as prior:
        prior_counts, prior_lengths = prior["counts"], prior["lengths"]
    sampler, receipt, ema, obsolete_keys = create_sampler(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tmp = args.output.with_name(args.output.name + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as f, torch.inference_mode():
        for qid, formula, values in zip(ids, formulas, vectors, strict=True):
            entry = generate(sampler, qid, formula, values, prior_counts, prior_lengths, args)
            print({k: v for k, v in entry.items() if k not in {"candidates", "target_lengths"}}, flush=True)
            f.write(json.dumps(entry) + "\n")
    tmp.replace(args.output)
    stamp = dict(upstream_revision=UPSTREAM_REVISION, weights_sha256=receipt["checkpoint_sha256"],
                 ema_backbone=ema, obsolete_shared_attention_keys=obsolete_keys,
                 input_sha256=digest(args.input), output_sha256=digest(args.output),
                 prior_sha256=prior_receipt["prior_sha256"], torch=torch.__version__, fp_threshold=THRESHOLD,
                 tokenizer_sha256=digest(TOKENIZER / "tokenizer.json"),
                 source_sha256={name: digest(UPSTREAM / "src/dlm" / name)
                                for name in ("model.py", "sampler.py", "bert_with_cross_attention.py")},
                 samples_per_query=args.samples, batch_size=args.batch_size, seed=args.seed, requested_device=args.device,
                 gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                 allocated_gpu_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                 reserved_gpu_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None)
    args.output.with_name(args.output.name + ".receipt.json").write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
    print(stamp, flush=True)


if __name__ == "__main__":
    main()
