"""Kaggle cell adapter for the pinned, original FRNet scorer."""


def _exp64_collect_votes(work, query, original, rerun, deadline, assets, stage):
    import pandas as pd
    import numpy as np
    import torch

    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        source, metric, policy, vote = dict(np=np,pd=pd),{},{},{}
        for program, filename, env in (
            (_EXP64_FRNET_SOURCE,'frnet_original',source),
            (_EXP64_FRNET_METRIC,'frnet_identity',metric),
            (_EXP64_FRNET_POLICY,'frnet_protection',policy),
            (_EXP64_FRNET_COLLECT,'frnet_votes',vote),
        ):
            exec(compile(program,filename,'exec'),env)
        ff,net,_ = source['_f3_load'](source['_f3_find_assets'](assets))
        score = policy['scorer'](source,ff,net)
        rows = policy['read_lists'](original)
        spectra = source['_f3_spectra'](pd.read_parquet(query))
        knowledge_hash = _EXP64_FRNET_CONFIG['knowledge_sha']
        docs_path = next((p for p in sorted(assets.rglob('natural_products.parquet'))
                          if p.is_file() and _fresh_digest(p)==knowledge_hash),None)
        if docs_path is None:
            raise ValueError('The pinned FRNet knowledge table is unavailable')
        docs = source['knowledge'](pd.read_parquet(docs_path,columns=['scorer_key','kingdoms','n_organisms','n_references']))
        if rerun:
            earlier = policy['read_lists'](work/'submission_pre_n1c.csv')
            library = policy['supports'](pd.read_parquet(work/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max']))
        else:
            earlier,library = rows,{}
            probe = ['Oc1ccccc1','COc1ccccc1','Oc1ccc(O)cc1']
            trial = [n for mid in list(spectra)[:6] for n in score(probe,spectra[mid]) if n is not None]
            if not trial:
                raise ValueError('Visible smoke exercised no finite FRNet score')
        decisions,details = vote['collect_votes'](rows,earlier,library,spectra,source,_EXP64_FRNET_CONFIG,
                                                  docs,score,metric['metric_key'],policy,deadline)
        path = stage/'frnet_votes.json'
        path.write_text(_fresh_json.dumps(dict(native_rows=len(rows),votes=decisions)),encoding='utf8')
        return path,details | {'votes_sha256':_fresh_digest(path),'knowledge_sha256':knowledge_hash}
    finally:
        torch.set_num_threads(old_threads)
