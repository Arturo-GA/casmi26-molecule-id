"""Direct per-candidate CPU score replay, independent of GPU bincount aggregation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import *
sys.path.insert(0, str(R29 / 'upload'))
import torch
from student_model import Presence


@torch.inference_mode()
def main():
    start = time.monotonic()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    audit = read(HERE / 'checks/audit.json')
    assert sha(HERE / 'checks/numerical_inputs.npz') == audit['numerical_inputs_sha256']
    z = np.load(HERE / 'checks/numerical_inputs.npz')
    pred = np.load(HERE / 'results/predictions.npz')
    manifest = read(HERE / 'prepared_manifest.json')
    mol = np.unpackbits(z['mol'], axis=1)
    frag = np.unpackbits(z['frag'], axis=1)
    scores = {}; worst = 0.; comparisons = 0
    for rec in manifest['models']:
        assert sha(rec['path']) == rec['sha256']
        ck = torch.load(rec['path'], map_location='cpu', weights_only=True)
        model = Presence(ck['input_dim'], ck['kind']); model.load_state_dict(ck['state_dict']); model.eval()
        values, shuffled = [], []
        for i in range(len(z['indices'])):
            a, b = z['offsets'][i:i + 2]; energy_values, control = [], []
            for e in range(3):
                one = np.zeros((b - a, 3), np.float32); one[:, e] = 1
                x = np.concatenate([np.repeat(mol[i:i + 1], b - a, axis=0), frag[a:b],
                                    (z['desc'][a:b, None, :] * one[:, :, None]).reshape(b - a, -1), one], axis=1)
                p = torch.sigmoid(model(torch.tensor(x)) - np.log(ck['pos_weight'])).numpy().astype(np.float64)
                norm = np.linalg.norm(p)
                energy_values.append(np.dot(p, z['weights'][a:b]) / norm)
                control.append(np.dot(p, z['shuffled'][a:b, e]) / norm)
            values.append(np.mean(energy_values)); shuffled.append(np.mean(control))
        scores[rec['name']] = np.array(values)
        if rec['name'].startswith('r28_full_'):
            scores[rec['name'].replace('full', 'shuffled')] = np.array(shuffled)
    for prefix in ['r28_full', 'r28_linear', 'r28_descriptors', 'r27_full', 'r28_shuffled']:
        scores[prefix + '_ensemble'] = np.mean([scores[f'{prefix}_{s}'] for s in [27011, 27012, 27013]], axis=0)
    scores['uniform'] = np.array([z['weights'][a:b].sum() / np.sqrt(b - a) for a, b in zip(z['offsets'][:-1], z['offsets'][1:])])
    for name, actual in scores.items():
        expected = pred[name][z['indices']]
        np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=2e-6)
        worst = max(worst, float(np.abs(actual - expected).max())); comparisons += len(actual)
    report = dict(status='PASS_DIRECT_CPU_SCORE_REPLAY', utc=utc(), seconds=time.monotonic() - start,
                  models=len(manifest['models']), candidates=len(z['indices']), scores=comparisons,
                  max_absolute_error=worst, gpu_used=False, confirmation_reserved_read=False)
    save(HERE / 'checks/numerical_audit.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
