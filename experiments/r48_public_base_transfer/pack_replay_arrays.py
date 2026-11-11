"""CPU-only parquet->NPZ bridge; exact reference values, no model/target changes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r48_common import *
import pandas as pd,pyarrow as pa
pa.set_cpu_count(1);pa.set_io_thread_count(1)

def pack():
    report={}
    for panel in ('external','fixture'):
        path=HERE/f'inputs/{panel}_replay.npz';assert not path.exists()
        frame=pd.read_parquet(HERE/f'inputs/{panel}_candidates.parquet')
        if panel=='external':
            expected=frame.neural_score.to_numpy(float)[None]
        else:
            idx=pd.MultiIndex.from_frame(frame[['molecule_id','smiles']]);arrays=[]
            for label in ('public','ours'):
                source=pd.read_parquet(HERE/f'cache/public0480/neural_{label}.parquet').set_index(['molecule_id','smiles'])
                arrays.append(source.reindex(idx).neural_score.to_numpy(float))
            expected=np.stack(arrays)
        active=frame.neural_ok.to_numpy(bool)&frame.processed.to_numpy(bool)
        assert np.isfinite(expected[:,active]).all()
        np.savez_compressed(path,expected=expected,active=active)
        saved=loadz(path);np.testing.assert_array_equal(saved['expected'],expected);np.testing.assert_array_equal(saved['active'],active)
        report[panel]=dict(rows=len(frame),sha256=sha(path),source_candidates_sha256=sha(HERE/f'inputs/{panel}_candidates.parquet'),exact_numpy_roundtrip=True)
    save(HERE/'CPU_GPU_REFERENCE_BRIDGE.json',dict(utc=utc(),panels=report,purpose='Public GPU interpreter lacks pyarrow; only serialize already-prepared reference values on CPU.',query_truth_read=False))

if __name__=='__main__':pack()
