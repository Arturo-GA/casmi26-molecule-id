"""Blind MS-GPT generation from a batch of formula-conditioned posteriors."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "upstream"
SHARED_SITE = HERE.parent / "exp11" / "decoder" / "site"
LOCAL_SITE = HERE / "runtime" / "site"
sys.path[:0] = [str(UPSTREAM / "src"), str(LOCAL_SITE), str(SHARED_SITE)]
for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
from omegaconf import OmegaConf
from rdkit import RDLogger
from rdkit.Chem import rdMolDescriptors

from ms_gpt.data.mlm_pretraining_dataset import ELEMENTS, formula_str_to_vec, load_molecule_tokenizer
from ms_gpt.data.posterior_queries import BAND_POINTS, construct_queries, resolve_threshold_band
from ms_gpt.models.conditional_mlm import ConditionalMoleculeLanguageModel, normalize_mlm_checkpoint_state_dict
from ms_gpt.pipeline.postprocessing import CandidateRanker, candidate_record
from ms_gpt.utils.mol_repair import formula_counts


SEED = 115909
TEMPERATURE = 1.0
TOP_P = 0.95
TOP_K = 50
MAX_CANDIDATES = 25
REQUIRED_FIELDS = {"molecule_id", "formula", "probabilities"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_input(path):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != REQUIRED_FIELDS:
            raise ValueError(f"Expected exactly {sorted(REQUIRED_FIELDS)} in {path}")
        ids, formulas, probabilities = (data[name] for name in ("molecule_id", "formula", "probabilities"))
    if ids.ndim != 1 or not len(ids) or len(set(ids)) != len(ids) or ids.dtype.kind != "U":
        raise ValueError("molecule_id must contain distinct Unicode strings")
    if formulas.shape != ids.shape or formulas.dtype.kind != "U":
        raise ValueError("formula must contain one Unicode formula per ID")
    if probabilities.dtype != np.float32 or probabilities.shape != (len(ids), 4096):
        raise ValueError("probabilities must be float32 with shape (n, 4096)")
    if not np.isfinite(probabilities).all() or probabilities.min() < 0 or probabilities.max() > 1:
        raise ValueError("Fingerprint probabilities must be finite and within [0, 1]")
    for mid, formula in zip(ids, formulas, strict=True):
        counts = formula_counts(str(formula))
        if not mid or counts is None or set(counts) - set(ELEMENTS):
            raise ValueError(f"Unsupported formula for {mid}: {formula}")
        if any(count <= 0 for count in counts.values()) or sum(counts.values()) != formula_str_to_vec(formula).sum():
            raise ValueError(f"Malformed formula for {mid}: {formula}")
    return ids, formulas, probabilities


def draw_plan(samples, n_queries=BAND_POINTS):
    full, remainder = divmod(samples, n_queries)
    draws = np.full(n_queries, full, dtype=np.int32)
    if remainder:
        extra = np.rint(np.linspace(0, n_queries - 1, remainder)).astype(int)
        draws[extra] += 1
    return draws


def load_model(args, cfg, device):
    tokenizer = load_molecule_tokenizer(str(args.tokenizer))
    model = ConditionalMoleculeLanguageModel.from_config(cfg, len(tokenizer), dropout=0.0)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(normalize_mlm_checkpoint_state_dict(checkpoint), strict=True)
    del checkpoint
    if args.adapter is not None:
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file

        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
        installed = get_peft_model_state_dict(model)
        expected = load_file(str(args.adapter / "adapter_model.safetensors"))
        if set(installed) != set(expected) or not all(torch.equal(installed[k], v) for k, v in expected.items()):
            raise ValueError("Loaded LoRA tensors differ from the archived weights")
        model = model.merge_and_unload(safe_merge=True)
    return model.to(device).eval(), tokenizer


def decode_tokens(tokenizer, token_ids):
    if tokenizer.eos_token_id in token_ids:
        token_ids = token_ids[:token_ids.index(tokenizer.eos_token_id)]
    return tokenizer.decode(token_ids, skip_special_tokens=True)


def generate_sequences(model, tokenizer, posterior, formula, band, plan, token_limit, batch_size, device):
    queries = construct_queries("density_calibrated_band", posterior, num_queries=len(plan),
                                threshold_low=band[0], threshold_high=band[1])
    formula_vector = torch.from_numpy(formula_str_to_vec(formula)).to(device)
    results = [[] for _ in plan]
    for draws in sorted({int(n) for n in plan if n}):
        indices = np.flatnonzero(plan == draws)
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            fingerprints = torch.from_numpy(queries[batch]).to(device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                tokens = model.generate(fingerprint=fingerprints, formula_vec=formula_vector.repeat(len(batch), 1),
                                        max_len=token_limit, temperature=TEMPERATURE, top_k=TOP_K, top_p=TOP_P,
                                        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
                                        num_samples=draws).cpu().tolist()
            for j, index in enumerate(batch):
                results[index] = [decode_tokens(tokenizer, row) for row in tokens[j * draws:(j + 1) * draws]]
    return [sequence for group in results for sequence in group]


def json_line(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expect-input-sha")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--tokenizer", required=True, type=Path, help="Local SAFE-GPT tokenizer directory")
    p.add_argument("--config", type=Path, default=UPSTREAM / "configs" / "mlm_pretraining.yaml")
    p.add_argument("--adapter", type=Path, help="Optional MassSpecGym adapter directory")
    p.add_argument("--posterior-profile", choices=("mist_official", "frigid_legacy"), default="mist_official")
    p.add_argument("--adapter-profile", choices=("mist_official", "frigid_legacy"))
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=4, help="Threshold queries per generation batch")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if (args.adapter is None) != (args.adapter_profile is None):
        p.error("Supply both --adapter and --adapter-profile for a verified adapter")
    if args.adapter is not None and args.adapter_profile != args.posterior_profile:
        p.error("Adapter and threshold profile must be paired")
    if args.samples < 1 or args.batch_size < 1 or args.seed < 0:
        p.error("Samples, batch size and seed must be valid nonnegative/positive values")
    return args


def main():
    args = arguments()
    started = time.perf_counter()
    input_digest = sha256(args.inputs)
    if args.expect_input_sha and input_digest != args.expect_input_sha:
        raise ValueError("Input SHA-256 does not match the frozen pilot")
    ids, formulas, probabilities = read_input(args.inputs)
    receipt_path = args.output.with_name(args.output.name + ".receipt.json")
    partial = args.output.with_name(args.output.name + ".partial")
    if any(path.exists() for path in (args.output, receipt_path, partial)):
        raise FileExistsError("Output, receipt or partial exists; preserve it and choose a new output")
    calibration = UPSTREAM / "density_calibration" / args.posterior_profile / "canonical_band.json"
    profile = json.loads(calibration.read_text(encoding="utf-8"))["benchmarks"]["massspecgym"]
    band = resolve_threshold_band(profile["threshold_low"], profile["threshold_high"])
    cfg = OmegaConf.load(args.config)
    plan = draw_plan(args.samples)
    assets = [args.checkpoint, args.config, calibration, Path(__file__),
              *sorted(p for p in args.tokenizer.glob("*.json") if p.is_file()),
              *sorted((UPSTREAM / "src" / "ms_gpt").rglob("*.py"))]
    if args.adapter is not None:
        profile_path = args.adapter / "inference_config.json"
        adapter_profile = json.loads(profile_path.read_bytes())
        if (adapter_profile["benchmark"] != "massspecgym" or adapter_profile["mist_variant"] != args.adapter_profile
                or adapter_profile["calibration_file"] != f"density_calibration/{args.adapter_profile}/canonical_band.json"):
            raise ValueError("Official adapter metadata does not match the requested benchmark and band")
        assets.extend(args.adapter / name for name in
                      ("adapter_config.json", "adapter_model.safetensors", "inference_config.json"))
    asset_hashes = {str(p.resolve().relative_to(HERE) if p.resolve().is_relative_to(HERE) else p.resolve()): sha256(p)
                    for p in assets}
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; choose --device cpu explicitly if intended")
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    model, tokenizer = load_model(args, cfg, device)
    loaded = time.perf_counter()
    RDLogger.DisableLog("rdApp.*")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("xb") as output:
        for i, (mid, formula, posterior) in enumerate(zip(ids, formulas, probabilities, strict=True), 1):
            start = time.perf_counter()
            seed_text = f"{args.seed}:{mid}".encode("utf-8")
            seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:8], "little") % (2**63)
            torch.manual_seed(seed)
            sequences = generate_sequences(model, tokenizer, posterior, formula, band, plan,
                                           cfg.model.max_seq_len, args.batch_size, device)
            if len(sequences) != args.samples:
                raise RuntimeError("The generator did not return the prescribed number of draws")
            ranker = CandidateRanker(posterior, band, num_reference_queries=len(plan))
            ranked = ranker.rank(sequences, str(formula), top_k=MAX_CANDIDATES)
            target = formula_counts(str(formula))
            if any(formula_counts(rdMolDescriptors.CalcMolFormula(mol)) != target for mol in ranked):
                raise RuntimeError(f"Formula-incompatible candidate for {mid}")
            candidates = [candidate_record(mol) for mol in ranked]
            output.write(json_line(dict(molecule_id=str(mid), formula=str(formula), candidates=candidates,
                                        candidate_safe=sequences)))
            output.flush()
            direct = sum("parent_key" not in c for c in candidates)
            print(f"{i}/{len(ids)} {mid} {direct} direct + {len(candidates)-direct} repaired "
                  f"{time.perf_counter()-start:.2f}s", flush=True)
    partial.rename(args.output)
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "numpy", "rdkit", "transformers", "tokenizers", "safe-mol", "omegaconf")}
    if args.adapter is not None:
        versions["peft"] = importlib.metadata.version("peft")
    receipt = dict(input_sha256=input_digest, output_sha256=sha256(args.output), asset_sha256=asset_hashes,
                   rows=len(ids), model="MS-GPT-Base" if args.adapter is None else "MS-GPT+MassSpecGym-Adapter",
                   device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                   posterior_profile=args.posterior_profile, band=band, samples=args.samples, seed=args.seed,
                   threshold_draws=plan.tolist(), batch_size=args.batch_size, max_tokens=cfg.model.max_seq_len,
                   temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, max_candidates=MAX_CANDIDATES,
                   seconds_before_generation=loaded-started, seconds_total=time.perf_counter()-started,
                   peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                   versions=versions)
    receipt_path.write_bytes(json_line(receipt))
    print(args.output, receipt["output_sha256"], flush=True)


if __name__ == "__main__":
    main()
