"""Run the same inference adapter on a small prefix of public MSG test spectra."""

from io import BytesIO
import argparse

from generate import ASSETS, HERE, RDLogger, load, save, sha, structures, key
import pandas as pd
import torch


def run(middle=False):
    prefix = ASSETS / 'msg_tsv_prefix.tsv'
    source = ASSETS / 'msg_tsv_mid.tsv' if middle else prefix
    raw = source.read_bytes()
    header = prefix.read_bytes().split(b'\n', 1)[0]
    complete = raw[:raw.rfind(b'\n')]
    if middle:
        complete = header + b'\n' + complete[complete.find(b'\n') + 1:]
    frame = pd.read_csv(BytesIO(complete), sep='\t')
    rows = frame[frame.fold.eq('test') & frame.adduct.eq('[M+H]+')]
    rows = rows.sort_values(['precursor_mz', 'identifier']).drop_duplicates('inchikey').head(4 if middle else 8)
    torch.set_num_threads(5)
    device = 'cuda'
    model, collator, tokens, checkpoint = load(device, 32)
    length = max(len(tokens['Formula'](formula, padding=False)['input_ids']) for formula in rows.formula)
    collator.max_source_length = {'Formula': length + 5}
    RDLogger.DisableLog('rdApp.*')
    result = {}
    for row in rows.itertuples():
        paired = [[float(m), float(i) * 100] for m, i in zip(row.mzs.split(','), row.intensities.split(','), strict=True)
                  if float(i) * 100 > 1]
        encoder, pad = collator.prepare_encoder_input({'Formula': [row.formula], 'MSMS': [paired]}, 'pt')
        with torch.inference_mode():
            sequences = model.generate({'encoder_input': {k: v.to(device) for k, v in encoder.items()},
                                        'encoder_pad_mask': pad.to(device)}, n_beams=50)
        values = tokens['Smiles'].batch_decode(sequences.detach().cpu(), skip_special_tokens=True)
        output = structures(values, row.formula)
        reference = key(row.smiles)
        exact = [i for i, (identity, _) in enumerate(output['structures'], 1) if identity == reference]
        result[row.identifier] = {'formula': row.formula, 'exact_rank': exact[0] if exact else None,
                                  'formula_matches': output['formula_matches'], 'valid': output['valid']}
        print(row.identifier, result[row.identifier], flush=True)
    name = 'benchmark_smoke_mid.json' if middle else 'benchmark_smoke.json'
    save(HERE / name, {'source': 'https://huggingface.co/datasets/roman-bushuiev/MassSpecGym',
                       'range_sha256': sha(source), 'rows': result, 'checkpoint': checkpoint})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--middle', action='store_true')
    run(parser.parse_args().middle)
