"""Run the frozen public predictor with the sodium adduct and measured energies."""

from pathlib import Path
import sys


runtime = Path(__file__).resolve().parents[2] / 'exp09/runtime'
sys.path.insert(0, str(runtime))
import simulate

simulate.ADDUCT = '[M+Na]+'
simulate.INSTRUMENT = 'Orbitrap'
simulate.CES = (15.0, 17.5)


if __name__ == '__main__':
    simulate.main()
