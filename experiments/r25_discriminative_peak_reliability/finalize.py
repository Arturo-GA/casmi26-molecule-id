"""Close R25 using completed artifacts, without recalculating or selecting rules."""
import ast
import base64
import hashlib
import json
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


class ReportCheck(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []
        self.remote_resources = []
        self.headings = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'img':
            self.images.append(a)
        if tag == 'h2':
            self.headings += 1
        for k in ('src', 'href'):
            if a.get(k, '').startswith(('http:', 'https:', '//')):
                self.remote_resources.append(a[k])


def main():
    audit = read(HERE / 'results/audit.json')
    assert audit['status'] == 'PASS_COMPUTATIONAL_AND_SEPARATION_AUDIT'
    frozen = read(HERE / 'results/evaluation_freeze.json')
    for file, key in [('evaluate.py', 'evaluate_sha256'), ('rules.py', 'rules_sha256'), ('panels.json', 'panels_sha256')]:
        assert sha(HERE / file) == frozen[key], file
    prepared = read(HERE / 'prepared_manifest.json')
    assert sha(HERE / 'PROTOCOL.txt') == prepared['files']['PROTOCOL.txt']
    assert read(HERE / 'results/rule_checks.json')['rules_sha256'] == frozen['rules_sha256']
    for p in HERE.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'))
    parser = ReportCheck()
    parser.feed((HERE / 'REPORT.html').read_text(encoding='utf-8'))
    assert len(parser.images) == 1 and parser.headings == 5 and not parser.remote_resources
    img = parser.images[0]
    assert img.get('alt') and img['src'].startswith('data:image/png;base64,')
    assert base64.b64decode(img['src'].split(',', 1)[1]) == (HERE / 'r25_resultados.png').read_bytes()
    with Image.open(HERE / 'r25_resultados.png') as im:
        image_size = list(im.size)
        im.verify()
    assert '<svg' in (HERE / 'r25_resultados.svg').read_text(encoding='utf-8')
    utc = datetime.now(timezone.utc).isoformat()
    qa = dict(status='PASS_ARTIFACT_INTEGRITY', utc=utc, scientific_freezes_unchanged=True,
              html_embeds_verified_png=True, external_resources=0, image_size=image_size,
              figure_visual_inspection='Passed by assistant; axes start at zero; confidence intervals included.',
              html_checks='Parser/embedded resource integrity only; no browser rendering claimed.')
    save(HERE / 'results/report_qa.json', qa)
    state = dict(status='COMPLETE_AUDITED', updated_utc=utc,
                 authorized_scope='Continue isomer research R25 and prepare an optional parallel Claude prompt.',
                 local_cpu_threads=1, gpu=False, model_training=False, competition_submission=False,
                 reserved_R21_R22_answers_read=False, R21_R22='PAUSED', active_experiment_processes=0,
                 estimated_total_hours=[1, 2], report='REPORT.html',
                 decision='Do not promote stable-peak selection: worse than full-spectrum L1 on RIKEN; no Enveda three-record panel.',
                 scope_limit='Retrospective measured-reference diagnostic; no model generalization or leaderboard improvement claimed.',
                 note='Original evaluation.json retains pre-audit status; audit.json and this state record completion.')
    save(HERE / 'state.json', state)
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.suffix != '.log'
                   and p.name != 'completion_manifest.json')
    files += sorted(p for p in (HERE / 'results').iterdir() if p.is_file())
    prompt = ROOT / 'research/CLAUDE_PARALELO_VALIDACION_R25.txt'
    manifest = dict(status='COMPLETE_AUDITED', utc=utc,
                    files={str(p.relative_to(HERE)).replace('\\', '/'): sha(p) for p in files},
                    claude_prompt_sha256=sha(prompt),
                    source_R24_spectra_sha256=prepared['files']['R24_spectra_selected.parquet'])
    save(HERE / 'completion_manifest.json', manifest)
    status_path = ROOT / 'experiments/STATUS.txt'
    status_text = status_path.read_text(encoding='utf-8')
    if 'R25 COMPLETE_AUDITED:' not in status_text:
        with status_path.open('a', encoding='utf-8') as out:
            out.write('\n\n' + utc + ' R25 COMPLETE_AUDITED: close-isomer measured-reference retrospective diagnostic. Enveda40identities/18formulas/26pairs/67conditions; exclusive markers>=0.1% retain exclusivity24.7092%, >=1%28.6748%; no matched third-record panel. RIKEN174identities/71formulas/107pairs/364conditions; held-third stableL1 .868476 vs fullL1 .903866,delta-.035390 CI95[-.061578,-.008294], all3rotations negative; random .726950; NOT_ESTABLISHED. R10 diagnostic84queries/208closepairs, common neuralICEGL151pairs/67queries; scalar exports cannot attribute individual peaks. Audit2389separations/35636metrics/1050independentmargins/80poison-swap/2288R10metrics/44summaries PASS. CPU1thread,noGPU/training/submission/NIST/upload/GitHub/automation; R21/R22remainpaused, reservesuntouched. REPORT.html and RESULTS/NEXT_STEPS archived; Claude complementary validation/provenance prompt in research/CLAUDE_PARALELO_VALIDACION_R25.txt. No active R25 process.\n')
    print(json.dumps(dict(status=state['status'], manifest_files=len(manifest['files']), report_qa=qa['status'], utc=utc)))


if __name__ == '__main__':
    main()
