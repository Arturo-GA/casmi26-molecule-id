"""Finalize audited R26 artifacts; no scientific rerun or new launch."""
import ast,base64,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
from html.parser import HTMLParser
from PIL import Image
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'results'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
class ReportParser(HTMLParser):
    def __init__(self):super().__init__();self.images=[];self.remote=[];self.headings=0
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='img':self.images.append(attrs)
        if tag=='h2':self.headings+=1
        for k in ('href','src'):
            if attrs.get(k,'').startswith(('http:','https:','//')):self.remote.append(attrs[k])
def main():
    audit=read(OUT/'audit.json');result=read(OUT/'evaluation.json');frozen=read(OUT/'run_freeze.json')
    assert audit['status']=='PASS_SEPARATION_AND_INDEPENDENT_ARITHMETIC'
    for name,digest in frozen['files'].items():assert sha(HERE/name)==digest,name
    for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    # Ensure the prior experiment has not been rewritten by this follow-up.
    prior=HERE.parent/'r25_discriminative_peak_reliability'
    for name,digest in read(prior/'completion_manifest.json')['files'].items():assert sha(prior/name)==digest,name
    parser=ReportParser();parser.feed((HERE/'REPORT.html').read_text(encoding='utf-8'))
    assert parser.headings==5 and len(parser.images)==1 and not parser.remote
    img=parser.images[0];assert img.get('alt') and img['src'].startswith('data:image/png;base64,')
    assert base64.b64decode(img['src'].split(',',1)[1])==(HERE/'r26_resultados.png').read_bytes()
    with Image.open(HERE/'r26_resultados.png') as picture:dimensions=list(picture.size);picture.verify()
    assert '<svg' in (HERE/'r26_resultados.svg').read_text(encoding='utf-8')
    utc=datetime.now(timezone.utc).isoformat()
    save(OUT/'report_qa.json',dict(status='PASS_ARTIFACT_CHECKS',utc=utc,image_dimensions=dimensions,embedded_png_matches=True,remote_resources=0,
        visual_figure_review='Assistant inspected complete chart; zero-based bars and full intervals; no clipped text.',
        html_review='Structure and embedded artifact verification; no browser-rendering claim.',R25_artifact_hashes_unchanged=True))
    state=dict(status='COMPLETE_AUDITED',utc=utc,scientific_gate=result['scientific_gate'],estimated_total_hours=[1,2],
        decision='Do not adopt or scale soft uncertainty weighting. Presence control is exploratory and requires a distinct test.',
        cpu_threads=1,gpu=False,neural_training=False,statistical_noise_curve_fitted=True,submission=False,
        R21_R22='PAUSED',reserved_R21_R22_labels_read=False,active_R26_processes=0,
        report='REPORT.html',scope='Known candidates and measured references; new query contents relative to R24/R25, not new identities.',
        claude_application='Launch/raise attempted; window exists but Code input area not accessible. Prompt not sent.',
        note='evaluation.json retains pre-audit status; this state and audit.json record completion.')
    save(HERE/'state.json',state)
    files=sorted(p for p in HERE.iterdir() if p.is_file() and p.suffix!='.log' and p.name!='completion_manifest.json')
    files+=sorted(p for p in OUT.iterdir() if p.is_file())
    save(HERE/'completion_manifest.json',dict(status=state['status'],utc=utc,files={str(p.relative_to(HERE)).replace('\\','/'):sha(p) for p in files},
        source_spectra_sha256=read(HERE/'prepared_manifest.json')['source_sha256']))
    path=ROOT/'experiments/STATUS.txt'
    if 'R26 COMPLETE_AUDITED:' not in path.read_text(encoding='utf-8'):
        with path.open('a',encoding='utf-8') as f:
            f.write('\n\n'+utc+' R26 COMPLETE_AUDITED: soft intensity-uncertainty weighting NOT_ESTABLISHED. RIKEN101identities/42formulas/61pairs/125conditions/233queryrecords not scored R24/R25; known identities. Noise calibration918fit+214validation formulas disjoint from evaluation. Primary .849504 vs fullL1 .869529,delta-.020026 CI95[-.062898,+.027142], all4predefined corrected-CI comparisons fail. Presence control .911040; posthoc vs sqrtcos+.037982 CI95[+.002338,+.086311], exploratory not adopted/full-base improvement. Audit233querycontents/3000calibrationgroups/17curves/303noisebins/4500margins/26summaries PASS. CPU1thread,run4.891s,audit10.094s,noGPU/neuraltraining/submission/NIST/upload/GitHub/automation;R21/R22remainpaused,reservesuntouched. REPORT/RESULTS/NEXT_STEPS/manifest saved;noactiveR26process. Claude window exists but input not ready;launch/raise attempted,prompt not sent.\n')
    print(json.dumps(dict(status=state['status'],gate=result['scientific_gate'],artifacts=len(files),utc=utc)))
if __name__=='__main__':main()
