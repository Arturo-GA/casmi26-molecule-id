import sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common65 import *
import numpy as np

def main():
    began=time.monotonic();assert not(HERE/'PREPARED.json').exists();disk()
    old=read(R63/'PREPARED.json');pins=dict(old['source_pins'])
    pins.update(read(R63/'transfer/INPUT_FREEZE.json')['sources'])
    for n,h in pins.items():assert sha(ROOT/n)==h,n
    for n,h in old['input_pins'].items():assert sha(R63/'inputs'/n)==h,n;pins[str((R63/'inputs'/n).relative_to(ROOT))]=h
    r63models=read(R63/'TRAINING_COMPLETE.json')['files']
    for n,h in r63models.items():assert sha(R63/n)==h,n;pins[str((R63/n).relative_to(ROOT))]=h
    for n,h in read(R63/'transfer/PREDICTION_FREEZE.json')['files'].items():assert sha(R63/'transfer'/n)==h,n;pins[str((R63/'transfer'/n).relative_to(ROOT))]=h
    pairs=np.load(R63/'inputs/train_pairs.npy');bounds=np.load(R63/'inputs/train_bounds.npy');lens=np.diff(np.load(R32/'data/offsets.npy',mmap_mode='r'))
    blocks=[];attention=[]
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        blocks.append(int(((lens[pairs[lo:hi]]+127)//128).sum()))
        peaks=lens[pairs[lo:hi]].sum(1)+2
        attention.append(max(int(peaks[i:i+4].max())*len(peaks[i:i+4]) for i in range(0,len(peaks),4)))
    cfg=dict(seed=65065,width=128,microbatch=4,arms=list(ARMS),steps=2400,ranking_weight=.1,temperature=10,
             residual_bound=2,optimizer=dict(lr=.0002,weight_decay=.01,foreach=False),dtype='float32',tf32=False,
             encoder='R63/mass_step2400',encoder_sha256=sha(R63/'models/mass_step2400.pt'),encoder_frozen=True,
             all_peaks=True,max_gpu_gib=6,min_free_disk_gib=20,max_runtime_seconds=7200,preflight_batches=sorted(set([0,int(np.argmax(blocks)),int(np.argmax(attention))])),
             endpoint='step2400_fixed_no_selection',new_confirmation=False)
    save(HERE/'config.json',cfg)
    for p in list(HERE.glob('*.py'))+[HERE/'PROTOCOL.txt',HERE/'config.json',R63/'transfer_run.py',R63/'transfer_evaluate.py',R63/'evaluate.py',R63/'gpu.py',HERE.parent/'r63_continuation_control/RESULTS.json']:
        pins[str(p.relative_to(ROOT))]=sha(p)
    save(HERE/'PREPARED.json',dict(status='INPUTS_VERIFIED_FOR_FROZEN_ENCODER_PILOT',utc=utc(),seconds=time.monotonic()-began,source_pins=pins,
        pairs_sha256=sha(R63/'inputs/train_pairs.npy'),candidates_sha256=sha(R63/'inputs/mass_candidates.npy'),queries=len(pairs),steps=len(bounds)-1,
        max_blocks=max(blocks),max_padded_contexts_micro4=max(attention),preflight_batches=cfg['preflight_batches'],no_new_labels=True,no_reserved_read=True))
    state('PREPARED_NOT_STARTED',active_process=False);print('PREPARED',len(pairs),'queries',len(bounds)-1,'steps',cfg['preflight_batches'],flush=True)
if __name__=='__main__':main()
