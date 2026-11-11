import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;R63=HERE.parent/'r63_matched_rivals_pilot'
sys.path.insert(0,str(R63))
import common as c
ROOT=c.ROOT;R32=c.R32;R34=c.R34;R35=c.R35;R37=HERE.parent/'r37_strong_base_transfer';R10=HERE.parent/'r10_r8_confirmation_0479_gpu'
ARMS=('linear','global','local');CPU=c.CPU;GPU=c.GPU
read=c.read;save=c.save;sha=c.sha;utc=c.utc;disk=c.disk;log=c.log
def state(stage,**kw):save(HERE/'state.json',dict(experiment='R65-A',utc=utc(),stage=stage,**kw))
