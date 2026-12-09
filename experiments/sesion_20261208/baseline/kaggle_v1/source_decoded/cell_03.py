# ── Session: paths, run mode, Tufte editorial tokens (#FFFFF8) and booktabs display helpers ─────
import os, sys, re, io, json, time, math, base64, shutil, hashlib, subprocess, collections, warnings
from pathlib import Path

NB_T0 = time.time()
warnings.filterwarnings('ignore')
ROOT = Path('/kaggle/working'); ROOT.mkdir(parents=True, exist_ok=True); os.chdir(ROOT)
INPUT = Path('/kaggle/input')
CODE = ROOT / 'p2s_code'; CODE.mkdir(exist_ok=True)

import numpy as np
import pandas as pd
from IPython.display import display, HTML, FileLink

# Tufte Editorial & Print-Ink Palette (ADR-0003: warm ivory paper #FFFFF8, serif typography, range frames)
TUFTE_PAPER = '#FFFFF8'
SURFACE, CARD = TUFTE_PAPER, TUFTE_PAPER
INK, INK2, MUTED = '#111111', '#555555', '#666666'
GRID, AXIS = '#CCCCCC', '#111111'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    '#1B4F72', '#8C510A', '#1B5E20', '#8C510A', '#9E1B1B', '#1B5E20', '#9E1B1B', '#9E1B1B')
QUIET_GRAY = '#888888'
ROLE = {'main': BLUE, 'engine2': ORANGE, 'pubchem': AQUA, 'new': VIOLET}
TUFTE_SERIF_STACK = [
    'P052', 'Palatino Linotype', 'Palatino', 'URW Palladio L', 'Book Antiqua', 'Georgia', 'DejaVu Serif'
]
FONT = "'P052', 'Palatino Linotype', 'Palatino', 'Georgia', 'DejaVu Serif', serif"

import matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({
    'figure.facecolor': TUFTE_PAPER, 'axes.facecolor': TUFTE_PAPER,
    'savefig.facecolor': TUFTE_PAPER, 'savefig.edgecolor': TUFTE_PAPER,
    'font.family': 'serif', 'font.serif': TUFTE_SERIF_STACK,
    'font.size': 10.0, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.titlecolor': INK, 'axes.titlepad': 10, 'axes.labelcolor': INK, 'axes.edgecolor': INK,
    'axes.linewidth': 0.65, 'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelcolor': INK2,
    'ytick.labelcolor': INK2, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.grid': False, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 9.5, 'figure.dpi': 120, 'savefig.dpi': 160,
    'savefig.bbox': 'tight'})
try:
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats('retina')
except Exception:
    pass


def style_tufte_ax(ax, x_bounds=None, y_bounds=None, outward: float = 4.0):
    ax.set_facecolor(TUFTE_PAPER)
    ax.grid(False)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.65)
        ax.spines[side].set_position(('outward', outward))
    if x_bounds is not None:
        ax.spines['bottom'].set_bounds(float(x_bounds[0]), float(x_bounds[1]))
    if y_bounds is not None:
        ax.spines['left'].set_bounds(float(y_bounds[0]), float(y_bounds[1]))
    return ax


def tiles(items):
    """Compact booktabs summary table (ADR-0003: no white KPI cards or rounded boxes)."""
    summary_df = pd.DataFrame(items, columns=['Metric / Parameter', 'Value', 'Context'])
    table_html(summary_df, numeric=('Value',))


def note(title, text, color=VIOLET):
    print(f'[{title}] {text}')


def table_html(frame, highlight=None, numeric=()):
    """Booktabs HTML table on #FFFFF8 ivory paper; horizontal rules only, tabular numerals."""
    align = {c: 'right' if c in set(numeric) else 'left' for c in frame.columns}
    head = ''.join(f'<th style="text-align:{align[c]};padding:6px 12px;border-top:1.5px solid {INK};'
                   f'border-bottom:1px solid {INK};color:{INK};font-weight:600;background:{TUFTE_PAPER};">{c}</th>'
                   for c in frame.columns)
    body = []
    nrows = len(frame)
    for r_i, (idx, row) in enumerate(frame.iterrows()):
        on = highlight is not None and idx == highlight
        weight = 'font-weight:600;' if on else ''
        b_bot = f'border-bottom:1.5px solid {INK};' if r_i == nrows - 1 else f'border-bottom:0.5px solid {GRID};'
        body.append(f'<tr style="background:{TUFTE_PAPER};{weight}">' + ''.join(
            f'<td style="text-align:{align[c]};padding:5px 12px;{b_bot}color:{INK};'
            f'font-variant-numeric:tabular-nums;">{v}</td>' for c, v in zip(frame.columns, row.values)) + '</tr>')
    display(HTML(f'<table style="font-family:{FONT};font-size:12.5px;border-collapse:collapse;background:{TUFTE_PAPER};margin:6px 0 10px;">'
                 f'<thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'))


def minutes(seconds):
    return f'{seconds / 60:,.1f} min' if seconds >= 60 else f'{seconds:,.0f} s'


def gpu_name():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return ' + '.join(x.strip() for x in out.splitlines() if x.strip()) or 'none'
    except Exception:
        return 'none'


# Run mode: the commit run sees the visible format example; the scoring rerun sees the hidden test.
COMP = next((p for p in (INPUT / 'competitions/enveda-CASMI26-molecule-id-mass-spectra',
                         INPUT / 'enveda-CASMI26-molecule-id-mass-spectra',
                         INPUT / 'enveda-casmi26-molecule-id-mass-spectra',
                         Path('/home/pablo/Coding/Dados/Data-Learning/Kaggle/competitions/enveda-casmi26/data'))
             if all((p / f).is_file() for f in ('sample_submission.csv',))), None)
assert COMP is not None, 'Attach the competition data (enveda-CASMI26-molecule-id-mass-spectra)'
if (COMP / 'test.parquet').is_file():
    _ids = pd.read_parquet(COMP / 'test.parquet', columns=['spectrum_id']).spectrum_id.astype(str)
    TEST_SIGNATURE = hashlib.md5(','.join(sorted(_ids)).encode()).hexdigest()
    del _ids
else:
    TEST_SIGNATURE = '654e030e4173780e945252b4a5adf70b'
IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN')) or TEST_SIGNATURE != '654e030e4173780e945252b4a5adf70b'
RUN_PIPELINE = IS_RERUN or COMMIT_MODE != 'fast'
SHOW = not IS_RERUN                      # figures are drawn for readers; the scoring rerun skips them
SAMPLE_IDS = pd.read_csv(COMP / 'sample_submission.csv', dtype=str).molecule_id.tolist()
assert VARIANT in ('V0', 'V1', 'V2', 'V3', 'V4', 'CUSTOM'), VARIANT

GPU = gpu_name()
MODE = 'Scoring rerun' if IS_RERUN else ('Commit · smoke run' if RUN_PIPELINE else 'Commit · fast path')
tiles([('Run mode', MODE, 'hidden test' if IS_RERUN else 'visible format example'),
       ('Variant', VARIANT, 'set in the configuration cell'),
       ('Accelerator', GPU.split(' + ')[0] if GPU != 'none' else 'none', GPU if ' + ' in GPU else 'GPU required'),
       ('Python', '.'.join(map(str, sys.version_info[:3])), 'pipeline expects 3.12'),
       ('Answer rows', f'{len(SAMPLE_IDS):,}', 'molecules in sample_submission')])