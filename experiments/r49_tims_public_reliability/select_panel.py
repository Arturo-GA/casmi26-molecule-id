"""Metadata/exposure selection only; no new scores or outcome-based selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r49_common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def main():
    assert not (HERE/'PANEL_FREEZE.json').exists();disk()
    for n in ('inputs','cache','predictions','evaluation','checks'):(HERE/n).mkdir(exist_ok=True)
    views=loadz(R47/'inputs/views.npz');ident=pd.read_parquet(R32/'data/training_identities.parquet')
    public=pd.read_parquet(R10/'cache/public_neural/molecules.parquet');cfg=read(R48/'cache/public_bundle/config.json')
    aliases=pd.read_parquet(R27/'sources/structures.parquet',columns=['scorer_key','identity_group'])
    keygroups=aliases.groupby('scorer_key').identity_group.agg(lambda x:set(x.astype(str)))
    train_keys=set(public.loc[public.split.eq('train'),'key']);held=set(public.loc[public.split.eq('validation'),'key'])
    selection_keys=set(public.loc[public.split.eq('validation'),'key'].iloc[:cfg['max_validation_molecules']])
    train_groups=set(aliases.loc[aliases.scorer_key.isin(train_keys),'identity_group'].astype(str));selection_groups=set(aliases.loc[aliases.scorer_key.isin(selection_keys),'identity_group'].astype(str))
    roster=ident.iloc[views['identity_indices']].copy();roster['outer_index']=np.arange(len(roster));roster['tims']=views['tims'];roster['views']=np.diff(views['offsets']);roster['identity_index']=views['identity_indices']
    mask=roster.key.isin(held)&~roster.key.isin(selection_keys)&roster.tims&(roster.views>=2)
    initial=int(mask.sum());reasons={};keep=[]
    md=pd.read_parquet(R32/'data/packed_metadata.parquet',columns=['row_id','ce_known','instrument'])
    for i,row in roster.loc[mask].iterrows():
        q=int(row.outer_index);groups=keygroups.get(row.key,set());lo,hi=views['offsets'][q:q+2];records=md.iloc[views['rows'][lo:hi]]
        reason=None
        if len(groups)!=1 or str(row.identity_group) not in groups:reason='unverified_identity_group'
        elif groups&train_groups:reason='sanpier_training_alias'
        elif groups&selection_groups:reason='sanpier_checkpoint_selection_alias'
        elif not records.ce_known.astype(bool).all():reason='unknown_collision_energy'
        elif not (records.instrument==1).all():reason='mixed_instrument'
        if reason:reasons[reason]=reasons.get(reason,0)+1
        else:keep.append(q)
    result=roster.iloc[keep].copy();assert len(result)>=200,(len(result),reasons)
    fit=ident.iloc[np.load(R34/'inputs/fit_ids.npy')];internal=ident.iloc[np.load(R34/'inputs/internal_ids.npy')]
    for col in ('key','identity_group','scaffold_group'):
        assert not set(result[col])&set(fit[col]);assert not set(result[col])&set(internal[col])
    result.to_parquet(HERE/'inputs/panel_roster.parquet',index=False)
    selected=np.array(keep,np.int64);np.save(HERE/'inputs/selected_outer_indices.npy',selected)
    f=loadz(R36/'features/development.npz');candidate_rows=np.concatenate([np.arange(f['offsets'][q],f['offsets'][q+1]) for q in selected]);unique=np.unique(f['rep_ids'][candidate_rows])
    np.save(HERE/'inputs/candidate_source_rows.npy',candidate_rows)
    paths=[HERE/'PROTOCOL.txt',HERE/'select_panel.py',HERE/'r49_common.py',HERE/'inputs/panel_roster.parquet',HERE/'inputs/selected_outer_indices.npy',HERE/'inputs/candidate_source_rows.npy',R47/'inputs/views.npz',R47/'prediction_freeze.json',R47/'predictions/weights.npz',R46/'SELECTION_FREEZE.json',R36/'features/development.npz',R32/'data/training_identities.parquet',R32/'data/packed_metadata.parquet',R27/'sources/structures.parquet',R10/'cache/public_neural/molecules.parquet',R48/'cache/public_bundle/config.json']
    report=dict(utc=utc(),status='PANEL_SELECTED_WITHOUT_OUTCOMES',initial_queries=initial,queries=len(result),excluded=reasons,spectra=int(result.views.sum()),candidate_representations=int(len(candidate_rows)),unique_candidate_representations=len(unique),views_histogram={str(k):int(v) for k,v in result.views.value_counts().items()},scaffolds=int(result.scaffold_group.nunique()),rare_queries=int(result.rare.sum()),sanpier_training_identity_overlap=0,sanpier_checkpoint_selection_identity_overlap=0,r34_supervised_scaffold_overlap=0,observed_development=True,sealed_read=False,files={p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    save(HERE/'PANEL_FREEZE.json',report);state('PANEL_READY',active_process=False,pid=None);log('PANEL_READY',**{k:v for k,v in report.items() if k!='files'})

if __name__=='__main__':main()
