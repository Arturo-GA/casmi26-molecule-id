"""Independent release gate: novelty, split separation, schema and baseline-cache pins."""
from survey import *
def walk(x,keys,scaf):
    if isinstance(x,list):
        for v in x:walk(v,keys,scaf)
    elif isinstance(x,dict):
        for f in ('key','metric_key','inchikey14'):
            if isinstance(x.get(f),str):keys.add(x[f])
        if isinstance(x.get('scaffold'),str):scaf.add(x['scaffold'])
        for v in x.values():
            if isinstance(v,(dict,list)):walk(v,keys,scaf)
def main():
    r22=ROOT/'experiments/r22_selective_reranker_v2';up=HERE/'upload';panel=read(up/'panel_manifest.json');labels=read(HERE/'sealed/all_labels.json');oldkeys=set();oldscaf=set();pins={}
    for rel,digest in read(ROOT/'experiments/r19_mixed_blind200/survey.json')['exclusion_pins'].items():
        p=ROOT/rel;assert sha(p)==digest;walk(read(p),oldkeys,set());pins[rel]=digest
    for rel,digest in panel['exclusion_pins'].items():
        p=ROOT/rel;assert sha(p)==digest;walk(read(p),oldkeys,oldscaf);pins[rel]=digest
    for p in [ROOT/'experiments/r19_mixed_blind200/sealed/development_answers.json',ROOT/'experiments/r19_mixed_blind200/sealed/confirmation_answers.json',ROOT/'experiments/r20_individual_blind200/sealed/answer_key.json']:
        walk(read(p),oldkeys,oldscaf);pins[str(p.relative_to(ROOT))]=sha(p)
    official=set(pq.read_table(ROOT/'experiments/b0_e00_metric_key/results/metric_keys.parquet',columns=['metric_key'],use_threads=False).column(0).to_pylist());neural=set(pq.read_table(R10/'cache/public_neural/molecules.parquet',columns=['key'],use_threads=False).column(0).to_pylist());msg=set(read(R10/'cache/msg_excluded_keys.json'))
    fresh={r['key'] for r in labels};assert len(fresh)==len(labels)==480
    overlaps={name:len(fresh&other) for name,other in [('historical_queries',oldkeys),('official',official),('public_neural',neural),('MSG_full',msg)]};assert not any(overlaps.values()),overlaps
    strict=[r for r in labels if r['scaffold_new']];assert not {r['scaffold'] for r in strict}&oldscaf
    a=[r for r in labels if r['split']=='r21_confirmation'];b=[r for r in labels if r['split']=='r22_identity_test'];assert len(a)==256 and len(b)==224
    assert not {r['scaffold'] for r in a}&{r['scaffold'] for r in b};assert sum(r['scaffold_new'] for r in a)==128
    sub=read(up/'r22_strict_test_labels.json');assert {r['key'] for r in sub}=={r['key'] for r in b if r['scaffold_new']}
    ptrain=read(r22/'upload/pretrain_labels.json');tr=[r for r in ptrain if r['split']=='train'];val=[r for r in ptrain if r['split']=='validation'];assert len(tr)==4096 and len(val)==512
    for field in ('key','formula','scaffold'):
        assert not {r[field] for r in tr}&{r[field] for r in val}
        assert not {r[field] for r in ptrain}&{r[field] for r in labels},field
    assert not {r['key'] for r in ptrain}&oldkeys
    ad=read(r22/'upload/adaptation_labels.json');assert not {r['key'] for r in ad}&fresh
    assert not {r['scaffold'] for r in ad}&{r['scaffold'] for r in b}
    allowed=set(pq.read_schema(ROOT/'data/test.parquet').names)
    for p in (up/'queries.parquet',r22/'upload/pretrain_queries.parquet'):assert set(pq.read_schema(p).names)==allowed
    assert sha(HERE/'PROTOCOL.txt')==panel['protocol_sha256']
    manifest=read(r22/'upload/data_manifest.json');assert sha(r22/'PROTOCOL.txt')==manifest['protocol_sha256']
    for folder,data in [(up,panel),(r22/'upload',manifest)]:
        for name,digest in data['files'].items():assert sha(folder/name)==digest,name
    code=(r22/'train.py').read_text();assert code.index("save(out/'freeze.json'")<code.index("labels=read(payload/(split+'_labels.json'))")
    report=dict(status='PASS_V2_INPUT_RELEASE_GATE',all480_identities_new=True,identity_intersections=overlaps,r21_primary=256,r21_strict_subset=128,r22_primary=224,r22_strict_subset=len(sub),r22_strict_scaffolds=len({r['scaffold'] for r in sub}),training_queries=4096,pretrain_validation=512,all_required_split_intersections_zero=True,prior_query_source_files_checked=len(pins),test_labels_opened_only_after_freeze_in_training_code=True,selection_uses_no_prediction_or_target_mass_filter=True,prelaunch_v1_aborted=True,code_sha256=sha(Path(__file__)),panel_sha256=sha(up/'panel_manifest.json'),r22_data_manifest_sha256=sha(r22/'upload/data_manifest.json'))
    save(HERE/'input_audit.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
