"""Adapt reviewed arithmetic, before model training; do not mutate old experiments."""
import sys,ast
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from commonf import *
assert not(R/'RUN_FREEZE.json').exists()

def adapt(text):
    return (text.replace('from commone import *','from commonf import *').replace("E/'","R/'")
        .replace('E/name','R/name').replace('E/n','R/n').replace('E/manifest','R/manifest').replace('E/(','R/(')
        .replace('pair_unfrozen','replay_kd').replace('pair_frozen','replay').replace('ordinary','pair_only')
        .replace('R65-E','R65-F'))

text=adapt((E/'evaluatee.py').read_text())
start=text.index("    previous=c.read(C/'RESULTS.json')['reports']")
end=text.index('    comparisons={}',start)
text=text[:start]+"""    previous=c.read(E/'RESULTS.json')['reports']
    for panel in ('outer4096','external_raw512','external_fused512'):
        for name,old in [('baseline','baseline'),('frozen','frozen'),('pair_only','pair_unfrozen')]:
            for m in ('mrr25','top1','recall25'):assert abs(reports[f'{panel}/{name}'][m]-previous[f'{panel}/{old}'][m])<1e-12
"""+text[end:]
start=text.index("    broad=comparisons['outer4096/replay_kd-replay']")
end=text.index('    result=dict(',start)
text=text[:start]+"""    broad=comparisons['outer4096/replay_kd-baseline']
    paired=pair_comparisons['primary_shared_tims/replay_kd-baseline']['both_correct']
    margin=c.read(R/'config.json')['noninferiority_margin_mrr']
    ni=broad['ci95'][0]>-margin; pair_gain=paired['ci95_components'][0]>0
    decision='REPLAY_PRESERVATION_INCREMENT_NOT_ESTABLISHED'
    if ni:decision='BROAD_QUALITY_PRESERVED_WITHOUT_ISOMER_INCREMENT'
    if ni and pair_gain:decision='REPLAY_PRESERVATION_PILOT_SIGNAL_REQUIRES_REPLICATION'
    if broad['ci95'][1]<-margin:decision='REPLAY_PRESERVATION_EXCEEDS_ALLOWED_REGRESSION'
    primary=dict(arm='replay_kd',noninferiority_margin_mrr=margin,broad_noninferiority_established=ni,
        paired_increment_established=pair_gain,broad_regression_established=broad['ci95'][1]<0,
        K_minus_M=comparisons['outer4096/replay_kd-replay'],M_minus_P=comparisons['outer4096/replay-pair_only'])
"""+text[end:]
text=text.replace('reports=reports,comparisons=comparisons,','primary=primary,reports=reports,comparisons=comparisons,')
start=text.index("        caveats=['One fixed head initialization;")
end=text.index("    c.save(R/'RESULTS.json'",start)
text=text[:start]+"""        caveats=['One fixed head initialization; observed development only','Original pretraining exposure remains',
        'Pair construction supplies true answer candidates; not blind or open identification',
        'Pair-only control reused with verified identical update contract; replay adds supervised exposure',
        'M and K identical examples and updates; K adds teacher ranking KL on FIT only',
        'Close-isomer strata small; rare replay support does not prove rare-isomer recognition',
        'Historical external fusion, no operational0.480 increment measured'])
"""+text[end:]
text=text.replace('fixed reciprocal FIT pilot O/F/U, same query stream, three passes','fixed FIT replay pilot P/M/K, P reused, M/K matched, no search')
ast.parse(text);(R/'evaluatef.py').write_text(text,encoding='utf-8')

text=adapt((E/'reviewe.py').read_text())
text=text.replace("assert events[-1]['spectral_presentations']==9216", "assert events[-1]['spectral_presentations']==18432\n    assert events[-1]['pair_spectral_presentations']==9216 and events[-1]['replay_spectral_presentations']==9216")
text=text.replace("assert all(set(v['arms'])==set(ARMS) for v in events)","assert all(set(v['arms'])==set(NEW_ARMS) for v in events)")
text=text.replace("assert all(v['arms']['replay_kd']['encoder_gradient_norm']>0 for v in events)","assert all(v['arms'][n]['encoder_gradient_norm']>0 for v in events for n in NEW_ARMS)")
text=text.replace("    assert all(v['arms'][n]['logit_drift']==0 for v in events for n in ('pair_only','replay'))\n",'')
text=text.replace("['ranking_loss']","['pair_ranking_loss']").replace('for n in ARMS}','for n in NEW_ARMS}')
text=text.replace("old=npz(C/'outer_scores.npz')","old=npz(E/'outer_scores.npz')")
text=text.replace("old['query_65065']","old['baseline']")
text=text.replace("    keys=np.unique(","    assert np.array_equal(new['pair_only'],old['pair_unfrozen'])\n    keys=np.unique(")
text=text.replace("reference=npz(D/'scores.npz')","reference=npz(E/'pair_scores.npz')")
text=text.replace("reference['query_65065']","reference['baseline']").replace("reference['prior_65065']","reference['prior']")
text=text.replace("    for name in ARMS:assert np.array_equal", "    assert np.array_equal(pairs['pair_only'],reference['pair_unfrozen'])\n    for name in ARMS:assert np.array_equal")
text=text.replace('raw_baseline_reused_exact=True','raw_baseline_and_pair_control_reused_exact=True')
text=text.replace("status='PASS_WEIGHTS_RECEIPTS_METRICS_AND_COUNTERFACTUAL'", "status='PASS_WEIGHTS_RECEIPTS_METRICS_AND_COUNTERFACTUAL'")
ast.parse(text);(R/'reviewf.py').write_text(text,encoding='utf-8')
print('Generated evaluation and arithmetic review before training',flush=True)
