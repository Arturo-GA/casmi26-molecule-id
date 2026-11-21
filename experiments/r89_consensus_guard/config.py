from pathlib import Path
import sys

EXP = Path(__file__).resolve().parent
PARALLEL = EXP.parent / "r87_r88_parallel"
sys.path.insert(0,str(PARALLEL))
from inputs import CACHE85, R85, R86, RESULTS as PREV_RESULTS, ROOT, WORK as PREV_WORK, WORK86, read, save, sha
sys.path.append(str(ROOT))

WORK = ROOT/".cache/r89_consensus"
RESULTS = EXP/"results"
WORK.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
