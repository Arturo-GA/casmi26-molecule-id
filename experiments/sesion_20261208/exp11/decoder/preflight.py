"""Check native CUDA and the upstream denoiser before trained weights arrive."""

import json

from common import HERE, UPSTREAM, tokenizer
from decode import DLM, attach_sampler, load_input, upstream_model

import torch
import numpy as np
from omegaconf import OmegaConf


def main():
    assert torch.cuda.is_available()
    ids, formulas, fp = load_input(HERE / "smoke_input.npz")
    assert len(ids) == 2
    config = OmegaConf.load(UPSTREAM / "configs/fp2mol_pretraining.yaml")
    for key, value in {"num_hidden_layers": 1, "hidden_size": 48, "intermediate_size": 96,
                       "num_attention_heads": 4, "fingerprint_num_self_attention_layers": 1}.items():
        config.model[key] = value
    config.training.ema = 0
    tok = tokenizer()
    upstream_model.get_tokenizer = lambda: tok
    torch.manual_seed(1003)
    model = DLM(config)
    sampler = attach_sampler(model, tok, torch.device("cuda:0"))
    seen = []

    def observe(_module, _inputs, output):
        assert output.device.type == "cuda" and torch.isfinite(output).all()
        seen.append(list(output.shape))

    handle = sampler.model.register_forward_hook(observe)
    sampler.unified_conditioned_generation(formula=str(formulas[0]), fingerprint=(fp[0] > 0.187).astype(np.float32),
                                           num_samples=2, target_lengths=[12, 13], min_add_len=2)
    handle.remove()
    assert seen and seen[-1] == [2, 13, 1880]
    data = dict(random_untrained=True, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                denoising_steps=len(seen), logits_shape=seen[-1], weights_generated_only_for_preflight=True)
    (HERE / "preflight_receipt.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(data, flush=True)


if __name__ == "__main__":
    main()
