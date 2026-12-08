"""Submits the output of jarturo/casmi26-isolayer-0520 version 1 to the competition, once (isolayer_0520, 5-dic-2026).

Approval: Arturo, 2026-12-05 ~00:10 UTC, once the GPU quota came back: "ya puedes enviar submission" and "osea usar
gpu para lo que quedo pendiente". It covers one submission of the GPU variant he approved on 3-dic ("Si apruebo");
version 1 was pushed on 2026-12-05 00:11 UTC (kernel_push_gpu_v1_receipt.txt). Kaggle scores a code-competition
submission by re-running the notebook on the hidden test (up to 9 h); the commit-run output only has to be valid.

Checks before submitting; any failure stops without submitting:
  * version 1 is COMPLETE on Kaggle;
  * output_v1/ holds that version's submission.csv, submission_pre_isolayer.csv, isolayer_audit.json, the output file
    list and the execution log (downloaded here the first time, never overwritten);
  * submission.csv: header molecule_id,smiles; ids non-empty, unique and the same set as data/sample_submission.csv;
    every list has 1-25 candidates separated by ';';
  * the log carries "[isolayer] commit run: {...}" with status "written" (the cell ran on Kaggle's T4 image and its
    output passed the cell's own checks);
  * submission-limits shows at least one submission left today;
  * submission_gpu_v1.lock and submission_ledger.json do not exist; the lock is created exclusively right before the
    submit (it records the attempt, not its success).
Then it writes submission_ledger.json (the attempt), runs `kaggle competitions submit`, writes
submission_gpu_v1_receipt.txt and completes the ledger with the submission row read back from Kaggle. No retries.
Run (repo root): .venv\\Scripts\\python.exe -B submissions\\isolayer_0520\\submit_gpu.py [--check-only]
  --check-only: all checks (the download happens if the version is complete); no lock, no ledger, no submit.
Exit codes: 0 submitted (or checks pass in --check-only), 2 a check failed (nothing submitted), 3 the submit command
failed after the lock was created (reconcile with Kaggle before anything else).
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLUG = 'jarturo/casmi26-isolayer-0520'
VERSION = 1
COMP = 'enveda-CASMI26-molecule-id-mass-spectra'
OUT = HERE / f'output_v{VERSION}'
LOCK = HERE / f'submission_gpu_v{VERSION}.lock'
RECEIPT = HERE / f'submission_gpu_v{VERSION}_receipt.txt'
LEDGER = HERE / 'submission_ledger.json'
SAMPLE = ROOT / 'data' / 'sample_submission.csv'
NB_SHA = 'f0c14845b996e582c5f3cb8a011b2c5a24f94cb0f31327fd9b01c4362d2678e4'
PATTERN = r'^(submission(_pre_isolayer)?\.csv|isolayer_audit\.json)$'
NEEDED = ('submission.csv', 'submission_pre_isolayer.csv', 'isolayer_audit.json', 'OUTPUT_FILES.txt', 'kernel_logs.txt')
TAG = '[isolayer] commit run:'
APPROVAL = ('Arturo, 2026-12-05 ~00:10 UTC (4-dic 19:10 hora de Perú), con la cuota de GPU ya renovada: "ya puedes '
            'enviar submission" y "osea usar gpu para lo que quedo pendiente". Cubre un envío de la versión 1 de la '
            'variante GPU aprobada el 3-dic ("Si apruebo").')
MESSAGE = ('isolayer_0520 v1 (T4 GPU): public 0.520 (kozykappa v66ag+Overlay+ICE+GL v6, 37 cells byte-identical) + one '
           'final cell, protected same-formula isomer layer: in each same-formula group of the top 25 the library '
           'leader (lib_max>0, margin>=0.05) keeps its slot and the other members with an IR2L score (LightGBM isomer '
           'ranker: 80 engine features, fr_pub, NP-likeness, BT/BTML/FR/K01 signals) are re-sorted in their own slots '
           'by z(1/rank)+2z(IR2L). Candidate set unchanged; PYTHONHASHSEED=0.')
PERU = datetime.timezone(datetime.timedelta(hours=-5))


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc)


def stamp(t):
    return f"{t.strftime('%Y-%m-%dT%H:%M:%SZ')} ({t.astimezone(PERU).strftime('%Y-%m-%d %H:%M')} hora de Perú)"


def kaggle(*args, timeout=300):
    exe = shutil.which('kaggle')
    assert exe, 'kaggle CLI not found in PATH'
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    p = subprocess.run([exe, '-W', *args], capture_output=True, text=True, encoding='utf-8', errors='replace',
                       timeout=timeout, env=env, cwd=str(ROOT))
    out = '\n'.join(x for x in (p.stdout + '\n' + p.stderr).splitlines()
                    if x.strip() and 'outdated `kaggle` version' not in x)
    return p.returncode, out, [exe, '-W', *args]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fetch_output():
    """Downloads version 1's small files and its log once into output_v1/; an existing folder is kept as it is."""
    if OUT.exists():
        return 'already downloaded; kept as it is'
    OUT.mkdir()
    notes = []
    rc, files, _ = kaggle('kernels', 'files', f'{SLUG}/{VERSION}', '--page-size', '200')
    (OUT / 'OUTPUT_FILES.txt').write_text(files + '\n', encoding='utf-8')
    notes.append(f'files rc {rc}')
    rc, out, _ = kaggle('kernels', 'output', f'{SLUG}/{VERSION}', '-p', str(OUT), '--file-pattern', PATTERN,
                        timeout=1800)
    notes.append(f'output rc {rc}: {out[-300:]}')
    rc, logs, _ = kaggle('kernels', 'logs', SLUG, timeout=900)
    (OUT / 'kernel_logs.txt').write_text(logs + '\n', encoding='utf-8')
    notes.append(f'logs rc {rc} ({len(logs)} chars)')
    return '; '.join(notes)


def log_lines(txt):
    """Plain lines of the execution log, whether the CLI printed text or Kaggle's JSON list of stream entries."""
    try:
        entries = json.loads(txt)
        if isinstance(entries, list):
            return ''.join(str(e.get('data', '')) for e in entries if isinstance(e, dict)).splitlines()
    except ValueError:
        pass
    return txt.splitlines()


def parse_isolayer(txt):
    """The JSON payload of the cell's last "[isolayer] commit run:" line, or None."""
    found = None
    for ln in log_lines(txt):
        i = ln.find(TAG)
        if i < 0:
            continue
        payload = ln[i + len(TAG):].strip()
        for cand in (payload, payload.encode('utf-8').decode('unicode_escape', errors='replace')):
            try:
                found = json.loads(cand[:cand.rindex('}') + 1])
                break
            except ValueError:
                continue
    return found


def validate_csv(path, ref_ids):
    with open(path, encoding='utf-8', newline='') as fh:
        rows = list(csv.reader(fh))
    head, body = (rows[0] if rows else []), rows[1:]
    ids = [r[0].strip() if r else '' for r in body]
    ncand = [len([s for s in r[1].split(';') if s.strip()]) if len(r) == 2 else 0 for r in body]
    d = dict(rows=len(body), header=head, bad_width=sum(1 for r in body if len(r) != 2),
             empty_ids=sum(1 for i in ids if not i), duplicate_ids=len(ids) - len(set(ids)),
             missing_ids=len(set(ref_ids) - set(ids)), extra_ids=len(set(ids) - set(ref_ids)),
             empty_lists=sum(1 for n in ncand if n == 0), over_25=sum(1 for n in ncand if n > 25),
             empty_tokens=sum(sum(1 for s in r[1].split(';') if not s.strip()) for r in body if len(r) == 2),
             candidates_min=min(ncand) if ncand else 0, candidates_max=max(ncand) if ncand else 0)
    ok = (head == ['molecule_id', 'smiles'] and d['rows'] > 0 and not any(
        d[k] for k in ('bad_width', 'empty_ids', 'duplicate_ids', 'missing_ids', 'extra_ids', 'empty_lists', 'over_25')))
    return ok, d


def checks(check_only):
    res = []

    def add(name, ok, detail, blocking=True):
        res.append(dict(check=name, ok=bool(ok), blocking=blocking, detail=detail))

    rc, out, _ = kaggle('kernels', 'status', SLUG)
    complete = 'KernelWorkerStatus.COMPLETE' in out
    add(f'version {VERSION} COMPLETE on Kaggle', complete, out.strip()[:200])
    info = dict(sub_sha256=None, isolayer=None, csv=None)
    if complete:
        add('output downloaded to ' + str(OUT.relative_to(ROOT)), True, fetch_output())
    missing = [f for f in NEEDED if not (OUT / f).is_file()]
    if not complete and not OUT.exists():
        add('output files', False, 'pending: the version has not finished')
    else:
        add('output files present', not missing, 'all present' if not missing else f'missing {missing}')
    if (OUT / 'submission.csv').is_file():
        ref = [r['molecule_id'] for r in csv.DictReader(open(SAMPLE, encoding='utf-8', newline=''))]
        ok, d = validate_csv(OUT / 'submission.csv', ref)
        info['sub_sha256'], info['csv'] = sha256(OUT / 'submission.csv'), d
        add('submission.csv valid', ok, json.dumps(d))
    if (OUT / 'kernel_logs.txt').is_file():
        il = parse_isolayer((OUT / 'kernel_logs.txt').read_text(encoding='utf-8', errors='replace'))
        info['isolayer'] = il
        add('isolayer cell wrote its output in the commit run', bool(il) and il.get('status') == 'written',
            json.dumps(il, ensure_ascii=False)[:600] if il else f'no "{TAG}" line found in the log')
    rc, out, _ = kaggle('competitions', 'submission-limits', COMP)
    m = re.search(r'Remaining today:\s*(\d+)', out)
    add('submissions left today', bool(m) and int(m[1]) >= 1, out.replace('\n', '; ')[:200])
    add('lock absent (no earlier attempt)', not LOCK.exists(), str(LOCK.relative_to(ROOT)))
    add('ledger absent (no earlier attempt)', not LEDGER.exists(), str(LEDGER.relative_to(ROOT)))
    return res, info


def read_back():
    rc, out, _ = kaggle('competitions', 'submissions', COMP, '--format', 'json', '--page-size', '20')
    try:
        rows = json.loads(out[out.index('['):])
    except ValueError:
        return None, out[:500]
    mine = [r for r in rows if str(r.get('description', '')).startswith(MESSAGE[:80])]
    return (mine[0] if mine else None), out[:500]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-only', action='store_true')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    res, info = checks(a.check_only)
    for r in res:
        print(f"[{'PASS' if r['ok'] else 'FAIL'}] {r['check']}: {r['detail']}")
    failed = [r for r in res if r['blocking'] and not r['ok']]
    if failed:
        print(f'STOP: {len(failed)} blocking check(s) failed; nothing was submitted.')
        return 2
    if a.check_only:
        print('CHECK-ONLY: all blocking checks pass; no lock, no ledger, no submit.')
        return 0
    t0 = now_utc()
    fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        json.dump(dict(attempt=f'kaggle competitions submit (version {VERSION})', slug=SLUG, created_utc=stamp(t0),
                       submission_csv_sha256=info['sub_sha256'], approval=APPROVAL), fh, ensure_ascii=False, indent=1)
    ledger = dict(kernel=SLUG, version=VERSION, notebook_sha256=NB_SHA, submission_csv_sha256=info['sub_sha256'],
                  approval=APPROVAL, message=MESSAGE, attempt_utc=stamp(t0), submitted='attempting',
                  isolayer_commit_run=info['isolayer'], csv=info['csv'], checks=res)
    LEDGER.write_text(json.dumps(ledger, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    try:
        rc, out, cmd = kaggle('competitions', 'submit', COMP, '-k', SLUG, '-v', str(VERSION), '-f', 'submission.csv',
                              '-m', MESSAGE, timeout=900)
    except Exception as e:  # noqa: BLE001  (record any failure in the receipt)
        rc, out, cmd = -1, f'{type(e).__name__}: {e}', ['kaggle', '-W', 'competitions', 'submit', COMP]
    t1 = now_utc()
    row, raw = read_back()
    ok = rc == 0 and row is not None
    ledger.update(submitted=ok, submit_rc=rc, submit_output=out, finished_utc=stamp(t1), submission=row)
    LEDGER.write_text(json.dumps(ledger, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    lines = [f'Envío a la competencia de {SLUG} versión {VERSION} (isolayer_0520)', '',
             f'Aprobación: {APPROVAL}', f'Intento: {stamp(t0)}  ->  fin del comando: {stamp(t1)}',
             'Comando (desde la raíz del repo): ' + ' '.join(['kaggle'] + [x if ' ' not in x else '"..."' for x in cmd[1:]]),
             f'Mensaje: {MESSAGE}', f'Código de salida: {rc}', 'Salida:', out, '',
             f'Fila leída de Kaggle: {json.dumps(row, ensure_ascii=False) if row else "no encontrada; respuesta: " + raw}', '',
             f'submission.csv (salida del commit) sha256 {info["sub_sha256"]}', f'Notebook sha256 {NB_SHA}',
             f'Celda isolayer en el commit: {json.dumps(info["isolayer"], ensure_ascii=False)}', '',
             'Comprobaciones previas:'] + [f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['check']}: {r['detail']}" for r in res]
    lines += ['', 'Resultado: ' + ('ENVIADO; Kaggle vuelve a ejecutar el notebook sobre el test oculto y luego publica el '
                                    'puntaje.' if ok else 'FALLÓ o no se pudo confirmar el envío: reconciliar con '
                                    'Kaggle antes de cualquier otra cosa; no reintentar.')]
    RECEIPT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    return 0 if ok else 3


if __name__ == '__main__':
    sys.exit(main())
