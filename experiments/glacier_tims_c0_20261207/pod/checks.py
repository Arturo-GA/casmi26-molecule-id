"""C0 pod: checks before anything trains, and of every runner output (PROTOCOL 5-6).

    checks.py z --z <glacier.pt> --sha <sha256> --val-pos in/runner_val_pos.json --val-neg in/runner_val_neg.json
                --out io/check_z.json
        Z = the package's ckpt/glacier.pt (sha256 as verified locally) loads with strict=True into ms-pred e2fc3a9
        glacier.JointModel built from its own hyper_parameters (15,108,154 parameters). Writes io/tiny_pos.json and
        io/tiny_neg.json (the first 4 validation items of each mode) for the runner checks.
    checks.py scores --out io/score_<arm>_<set>_<mode>.json [--min-cover 0.98]
        a runner output and its .meta.json: status ok, and at least min-cover of all candidates scored (not null).
Exit code 1 when a check fails. Prints one JSON line.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def check_z(a):
    import torch
    from ms_pred.glacier.joint_model import JointModel
    digest = sha256(a.z)
    c = torch.load(a.z, map_location='cpu', weights_only=True)
    hp = {k: v for k, v in dict(c['hyper_parameters']).items() if not str(k).startswith('_')}
    m = JointModel(**hp)
    m.load_state_dict(c['state_dict'], strict=True)
    n_par = sum(p.numel() for p in m.parameters())
    io = Path(a.out).parent
    for mode, src in (('pos', a.val_pos), ('neg', a.val_neg)):
        items = json.loads(Path(src).read_text())[:4]
        (io / f'tiny_{mode}.json').write_text(json.dumps(items, allow_nan=False))
    rep = dict(sha256=digest, sha_ok=digest == a.sha, params=n_par, params_ok=n_par == 15108154, strict_load=True,
               tensors=len(c['state_dict']), hyper_parameters={k: (v if isinstance(v, (int, float, str, bool)) or v is None
                                                                   else str(v)) for k, v in hp.items()})
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ('sha_ok', 'params', 'params_ok', 'tensors')}))
    return rep['sha_ok'] and rep['params_ok']


def check_scores(a):
    out = json.loads(Path(a.out).read_text())
    meta = json.loads(Path(a.out + '.meta.json').read_text())
    n_c = sum(len(v) for v in out.values())
    n_ok = sum(1 for v in out.values() for x in v.values() if x is not None)
    full = sum(1 for v in out.values() if v and all(x is not None for x in v.values()))
    cover = n_ok / max(1, n_c)
    rep = dict(file=Path(a.out).name, status=meta.get('status'), items=len(out), candidates=n_c, scored=n_ok,
               cover=round(cover, 4), items_fully_scored=full, seconds=meta.get('seconds'), device=meta.get('device'),
               rdkit=meta.get('rdkit'), torch=meta.get('torch'), errors=len(meta.get('errors') or []))
    ok = meta.get('status') == 'ok' and cover >= a.min_cover and len(out) > 0
    rep['ok'] = ok
    print(json.dumps(rep))
    return ok


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    z = sub.add_parser('z')
    z.add_argument('--z', required=True)
    z.add_argument('--sha', required=True)
    z.add_argument('--val-pos', required=True)
    z.add_argument('--val-neg', required=True)
    z.add_argument('--out', required=True)
    s = sub.add_parser('scores')
    s.add_argument('--out', required=True)
    s.add_argument('--min-cover', type=float, default=0.98)
    a = ap.parse_args()
    ok = check_z(a) if a.cmd == 'z' else check_scores(a)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
