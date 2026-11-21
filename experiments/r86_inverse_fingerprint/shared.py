from pathlib import Path
import sys

EXP = Path(__file__).resolve().parent
R85 = EXP.parent / "r85_selective_replacement"
sys.path.insert(0, str(R85))
from common import CACHE as CACHE85, ROOT, read, save, sha
# The legacy modules add sibling paths. Prefer this experiment's entry points.
sys.path.insert(0, str(EXP))

WORK = ROOT / ".cache/r86_inverse"
WORK.mkdir(exist_ok=True)
RESULTS = EXP / "results"
RESULTS.mkdir(exist_ok=True)
