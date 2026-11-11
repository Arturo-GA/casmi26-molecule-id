"""Serialization adapter only; preserve the already frozen metric implementation."""
from common import *
import evaluate

def save_json(p,value):
    def scalar(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=scalar),encoding='utf-8')

if __name__=='__main__':
    save(HERE/'results/evaluator_serialization.json',dict(utc=utc(),reason='Serialize numpy boolean metric fields; no change to predictions, metrics, labels or selection.',adapter_sha256=sha(Path(__file__)),frozen_evaluate_sha256=sha(HERE/'evaluate.py')))
    evaluate.save=save_json
    evaluate.main()
