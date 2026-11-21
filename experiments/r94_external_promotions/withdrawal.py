"""Build the identity-level masks used only to simulate a missing reference, outside inference."""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from common import LOOKUP,RESULTS,STRUCT,WORK,read,save,sha


def aliases_for(targets):
    rows=pd.read_parquet(LOOKUP).merge(pd.read_parquet(STRUCT,columns=["smiles","inchikey14"]),
                                       left_on="normalized_smiles",right_on="smiles",validate="one_to_one")
    rows["id"]=np.arange(len(rows))
    first=[rows.groupby(c).id.transform("min").fillna(rows.id).to_numpy(dtype=int)
           for c in ("metric_key","inchikey14","group_token")]
    edges=coo_matrix((np.ones(3*len(rows),np.uint8),(np.tile(rows.id,3),np.concatenate(first))),
                     shape=(len(rows),len(rows))).tocsr()
    _,parts=connected_components(edges,directed=False)
    rows["component"]=parts
    wanted=rows[rows.metric_key.isin(targets)][["metric_key","component"]].drop_duplicates()
    assert wanted.metric_key.is_unique
    components=wanted.set_index("metric_key").component
    aliases={g:sorted(set(frame.metric_key.dropna())|set(frame.inchikey14.dropna()))
             for g,frame in rows.loc[rows.component.isin(components)].groupby("component")}
    mask={q:aliases[components[k]] for q,k in targets.items()}
    assert all(k in mask[q] for q,k in targets.items())
    return mask


def main():
    panel=read(RESULTS/"panel.json")
    assert sha(WORK/"truth.csv")==panel["truth"]
    answers=pd.read_csv(WORK/"truth.csv").set_index("query")
    mask=aliases_for(answers.key)
    save(WORK/"withdrawal.json",mask)
    print("Exclusiones por identidad",len(mask),flush=True)


if __name__=="__main__":
    main()
