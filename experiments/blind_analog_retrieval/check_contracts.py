import math
import numpy as np
from rdkit import Chem
from run import signatures,probability_hit,score_hits,retrieve

def shared(a,b):
    aa=signatures(Chem.MolFromSmiles(a));bb=signatures(Chem.MolFromSmiles(b))
    return [(x,y) for x in aa for y in bb if x['core']==y['core'] and x['group']!=y['group']]
assert shared('Oc1ccccc1-c1ccccc1','Nc1ccccc1-c1ccccc1')
assert not shared('Oc1ccccc1-c1ccccc1','Nc1ccc(-c2ccccc2)cc1')
pairs=shared('Oc1ccc(-c2ccccc2)cc1','CCOc1ccc(-c2ccccc2)cc1')
assert pairs and any(max(x['group_atoms'],y['group_atoms'])>1 for x,y in pairs)
assert shared('c1ccc(-c2ccccc2)cc1','Oc1ccc(-c2ccccc2)cc1')
assert not shared('c1ccc(-c2ccccc2)cc1','CCCCCCc1ccc(-c2ccccc2)cc1')
assert abs(probability_hit(5,2,2)-.7)<1e-12
assert probability_hit(5,0,5)==0
assert probability_hit(5,1,5)==1
assert probability_hit(5,1,-1)==0
assert abs(score_hits(np.array([1.,1.,1.,0.]),[1])['1']-1/3)<1e-12
assert score_hits(np.array([0.,1.]),[0])['1']==0
assert score_hits(np.zeros(4),[])['100']==0
# Ranking interface has no structures/labels, and uses distinct spectral blocks.
r=np.zeros((3,3005),np.float32);r[0,0]=1;r[1,1501]=1;r[2,2]=1
q=r[[0]].copy();found={a:s for a,offset,s in retrieve(r,q)}
assert found['joint'].shape==(1,3)
assert found['joint'][0,0]==1 and found['joint'][0,1]==0
assert np.isfinite(found['neutral_loss']).all()
print('PASS: rooted groups, positional rejection, H addition, size cap, ties, blind retrieval interface')
