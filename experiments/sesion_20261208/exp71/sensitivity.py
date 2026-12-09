"""Repeat the same blind cohort with the published 50-beam budget."""

from pathlib import Path
from time import monotonic

from generate import HERE, PROTOCOL, load, read, save, sha, structures, RDLogger
import torch


def run():
    freeze = read(HERE / 'pilot_freeze.json')
    prior = read(HERE / 'pilot.json')
    cohort = read(HERE / 'blind_cohort.json')
    assert sha(HERE / 'pilot.json') == freeze['prediction'] and sha(HERE / 'blind_cohort.json') == freeze['cohort']
    assert sha(PROTOCOL) == freeze['protocol'] and sha(HERE / 'generate.py') == freeze['source_sha256']
    protocol = HERE / 'SENSIBILIDAD_HACES.md'
    device = 'cuda'
    beams = 50
    model, collator, tokens, assets = load(device, 32)
    length = max(len(tokens['Formula'](row['formula'], padding=False)['input_ids'])
                 for cases in cohort.values() for row in cases.values())
    collator.max_source_length = {'Formula': length + 5}
    RDLogger.DisableLog('rdApp.*')
    outcomes = {}
    for panel, cases in cohort.items():
        for mid, row in cases.items():
            original = prior[mid]
            if original['state'] != 'complete':
                outcomes[mid] = original
                continue
            start = monotonic()
            input_ids, padding = collator.prepare_encoder_input(
                {'Formula': [row['formula']] * 2, 'MSMS': [row['real'], row['donor']]}, 'pt')
            payload = {'encoder_input': {name: values.to(device) for name, values in input_ids.items()},
                       'encoder_pad_mask': padding.to(device)}
            with torch.inference_mode():
                sequence = model.generate(payload, n_beams=beams)
            raw = tokens['Smiles'].batch_decode(sequence.detach().cpu(), skip_special_tokens=True)
            assert len(raw) == 2 * beams
            outcomes[mid] = {'panel': panel, 'formula': row['formula'], 'donor': row['donor_id'], 'state': 'complete',
                             'real': structures(raw[:beams], row['formula']),
                             'permuted': structures(raw[beams:], row['formula']),
                             'duration_seconds': round(monotonic() - start, 3)}
            print(panel, mid, len(outcomes[mid]['real']['structures']), len(outcomes[mid]['permuted']['structures']),
                  outcomes[mid]['duration_seconds'], 's', flush=True)
    path = HERE / 'beam50.json'
    save(path, outcomes)
    save(HERE / 'beam50_freeze.json',
         {'prediction': sha(path), 'protocol': freeze['protocol'], 'sensitivity_protocol': sha(protocol),
          'cohort': freeze['cohort'], 'source_sha256': freeze['source_sha256'], 'wrapper_sha256': sha(Path(__file__)),
          'device': device, 'torch': torch.__version__, 'beams': beams, 'cases': len(outcomes), 'assets': assets,
          'max_gpu_allocated_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    run()
