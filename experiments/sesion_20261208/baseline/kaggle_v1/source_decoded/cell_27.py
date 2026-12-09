# ── Figures 4–6 · run timeline, re-ranking diagnostics and one molecule's answer ────────────
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SEQ_BLUE = LinearSegmentedColormap.from_list('seq_blue', ['#F2F4F7', '#C6D6E3', '#7FA6C4', '#3E729A', '#1B4F72', '#111111'])
NEW_STAGES = {'Outside candidates · collect', 'Neural scorer · outside candidates', 'Consensus and checks'}
PUBLIC_SCORER = {'Neural scorer · final lists'}


def run_timeline():
    rows, t, small = [], 0.0, 0.0
    for name, seconds, _ in STAGES:
        marks = STAGE_MARKS.get(name, [])
        if name == 'Public 0.465 pipeline' and marks:
            starts = {}
            for cell, kind, ts in marks:
                if kind == 'START':
                    starts[cell] = ts
                elif cell in starts:
                    d = ts - starts[cell]
                    if d >= 20:
                        rows.append((FROZEN_STAGE.get(cell, f'pipeline cell {cell}'), t + starts[cell], d, 'pipeline'))
                    else:
                        small += d
        else:
            kind = 'new' if name in NEW_STAGES else ('scorer' if name in PUBLIC_SCORER else 'pipeline')
            rows.append((name, t, seconds, kind))
        t += seconds
    colors = {'pipeline': BLUE, 'scorer': AQUA, 'new': VIOLET}
    fig, ax = plt.subplots(figsize=(13, 0.36 * len(rows) + 1.4), facecolor=TUFTE_PAPER)
    fig.patch.set_facecolor(TUFTE_PAPER)
    style_tufte_ax(ax)
    for i, (lab, start, dur, kind) in enumerate(rows):
        ax.barh(i, dur / 60, left=start / 60, height=0.56, color=colors[kind])
        ax.text((start + dur) / 60 + t / 60 * 0.006, i, minutes(dur), va='center', fontsize=9, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.tick_params(axis='y', length=0); ax.grid(axis='y', visible=False)
    ax.set_xlim(0, t / 60 * 1.1); ax.set_xlabel('minutes since the notebook started its first stage')
    ax.set_title(f'Run timeline · {minutes(t)} in stages' + (f' (cells under 20 s: {minutes(small)} in total)' if small else ''))
    ax.legend(handles=[Patch(color=BLUE, label='public pipeline'), Patch(color=AQUA, label='public neural scorer'),
                       Patch(color=VIOLET, label='this notebook')], loc='upper right')
    plt.show()


def pick_example(moves, variant):
    m = moves[(moves.variant == variant) & (moves.baseline_rank > 0)]
    if m.empty:
        return None
    shift = (m.final_rank - m.baseline_rank).abs().groupby(m.molecule_id, sort=False).sum()
    return shift.sort_values(ascending=False, kind='stable').index[0]


def rank_flow(ax, moves, variant, mid):
    m = moves[(moves.variant == variant) & (moves.molecule_id == mid)]
    outside = 27
    for r in m.itertuples(index=False):
        b = r.baseline_rank if r.baseline_rank > 0 else outside
        up = b - r.final_rank
        if r.baseline_rank == 0:
            col, lw, z = AQUA, 2.0, 4
        elif up >= 2:
            col, lw, z = VIOLET, 2.0, 3
        elif up <= -2:
            col, lw, z = QUIET_GRAY, 1.3, 2
        else:
            col, lw, z = '#e3e1da', 1.1, 1
        ax.plot([0, 1], [b, r.final_rank], color=col, lw=lw, solid_capstyle='round', zorder=z)
        ax.plot([0, 1], [b, r.final_rank], 'o', color=col, ms=6, mec=SURFACE, mew=1.5, zorder=z + 1)
    ax.set_xlim(-0.25, 1.25); ax.set_ylim(outside + 1 if (m.baseline_rank == 0).any() else 26, 0)
    ax.set_xticks([0, 1], ['baseline 0.465', variant]); ax.grid(False)
    ticks = [1, 5, 10, 15, 20, 25] + ([outside] if (m.baseline_rank == 0).any() else [])
    ax.set_yticks(ticks, [str(x) if x != outside else 'outside' for x in ticks])
    ax.spines['left'].set_visible(False); ax.spines['bottom'].set_visible(False); ax.tick_params(length=0)
    ax.set_ylabel('rank')
    ax.set_title(f'One list re-ordered · {mid}')
    ax.legend(handles=[Line2D([], [], color=VIOLET, lw=2, label='moved up 2+'),
                       Line2D([], [], color=QUIET_GRAY, lw=1.3, label='moved down 2+'),
                       Line2D([], [], color='#e3e1da', lw=1.1, label='within one place')] +
                      ([Line2D([], [], color=AQUA, lw=2, label='rescued from outside')] if (m.baseline_rank == 0).any() else []),
              loc='lower center', bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=9)


def rank_heatmap(ax, moves, variant):
    m = moves[(moves.variant == variant) & (moves.baseline_rank > 0)]
    grid = np.zeros((25, 25))
    np.add.at(grid, (m.baseline_rank.values - 1, m.final_rank.values - 1), 1)
    shown = np.ma.masked_where(grid == 0, grid)
    im = ax.imshow(shown, cmap=SEQ_BLUE, origin='upper', extent=(0.5, 25.5, 25.5, 0.5), interpolation='nearest')
    ax.plot([0.5, 25.5], [0.5, 25.5], color=AXIS, lw=0.8)
    ax.set_xticks([1, 5, 10, 15, 20, 25]); ax.set_yticks([1, 5, 10, 15, 20, 25]); ax.grid(False)
    ax.set_xlabel(f'rank in {variant}'); ax.set_ylabel('baseline rank')
    ax.set_title(f'All ranked molecules · {m.molecule_id.nunique()} lists')
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.outline.set_visible(False)
    cb.set_label('candidates', color=INK2)


def mol_png(smiles, w=420, h=320):
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    d = rdMolDraw2D.MolDraw2DCairo(w, h)
    o = d.drawOptions(); o.setBackgroundColour((1.0, 1.0, 248.0 / 255.0, 1.0)); o.bondLineWidth = 2; o.padding = 0.06
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol); d.FinishDrawing()
    return plt.imread(io.BytesIO(d.GetDrawingText()), format='png')


def molecule_card(variant, mid):
    answer = pd.read_csv(VARIANTS_DIR / f'submission_{variant}.csv', dtype=str).set_index('molecule_id').smiles[mid].split(';')
    ev = pd.read_parquet(ROOT / 'neural_candidate_features.parquet')
    ev = ev[ev.molecule_id == mid].set_index('smiles')
    n_rank = dict(zip(ev.index, ev.neural_score.rank(ascending=False, method='first').astype(int)))
    q = pd.read_parquet(ROOT / 'effective_query_spectra.parquet')
    q = q[q.molecule_id.astype(str) == mid]
    fig = plt.figure(figsize=(14.5, 3.9), facecolor=TUFTE_PAPER)
    fig.patch.set_facecolor(TUFTE_PAPER)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.45, 1, 1, 1], wspace=0.08)
    ax = fig.add_subplot(gs[0, 0])
    if len(q):
        r = q.loc[q.ms2_mzs.map(len).idxmax()]
        mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
        it = it / it.max() if it.size and it.max() > 0 else it
        ax.vlines(mz, 0, it, color=BLUE, lw=1.1)
        ax.plot([r.precursor_mz], [1.06], 'v', color=ORANGE, ms=6)
        ax.set_ylim(0, 1.2); ax.set_xlim(0, float(r.precursor_mz) * 1.08); ax.grid(axis='x', visible=False)
        ax.set_title(f'{mid} · {r.adduct} · {len(mz)} peaks', fontsize=11.5)
        ax.set_xlabel('m/z'); ax.set_ylabel('relative intensity')
    for j, smi in enumerate(answer[:3]):
        axm = fig.add_subplot(gs[0, j + 1]); axm.axis('off')
        try:
            img = mol_png(smi)
        except Exception:
            img = None
        if img is not None:
            axm.imshow(img)
        else:
            axm.text(0.5, 0.5, smi[:60], ha='center', va='center', fontsize=8, color=INK2, wrap=True)
        if smi in ev.index:
            e = ev.loc[smi]
            src = [n for n, c in (('main', 'main_rank'), ('engine 2', 'engine2_rank'), ('PubChem', 'pubchem_rank'))
                   if float(e.get(c, 0) or 0) > 0]
            sub = f"baseline #{int(e.baseline_rank)} · neural #{n_rank.get(smi, 0)}\n{' · '.join(src) or 'tail fill'}"
        else:
            sub = 'rescued from outside the list'
        axm.set_title(f'#{j + 1} in {variant}', fontsize=12, loc='center')
        axm.text(0.5, -0.04, sub, transform=axm.transAxes, ha='center', va='top', fontsize=9.5, color=INK2)
    plt.show()


if SHOW and CONSENSUS_OK:
    try:
        run_timeline()
    except Exception as exc:
        print('timeline skipped:', type(exc).__name__, exc)
    focus = SUBMITTED if SUBMITTED in REPORT and SUBMITTED not in ('V0', 'V1') else 'V2'
    base_moves = MOVES[MOVES.variant == 'V0']
    rho = base_moves.groupby('molecule_id').apply(
        lambda g: np.corrcoef(g.baseline_rank, g.neural_rank)[0, 1] if len(g) > 2 else np.nan).dropna()
    fm = MOVES[(MOVES.variant == focus) & (MOVES.baseline_rank > 0)]
    tiles([('Variant shown', focus, REPORT[focus]['label']),
           ('Rows re-ordered', f"{REPORT[focus]['changed_rows']:,}", f"of {REPORT[focus]['active_rows']:,} ranked"),
           ('Rank 1 changed', f"{REPORT[focus]['changed_top1']:,}", 'vs the 0.465 answers'),
           ('Mean shift', f'{(fm.final_rank - fm.baseline_rank).abs().mean():.2f}', 'places per candidate'),
           ('Agreement', f'{rho.median():.2f}' if len(rho) else 'n/a', 'median rank correlation, pipeline vs neural')])
    example = pick_example(MOVES, focus)
    if example is not None:
        try:
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=TUFTE_PAPER, gridspec_kw=dict(width_ratios=[1, 1.2], wspace=0.3))
            fig.patch.set_facecolor(TUFTE_PAPER)
            rank_flow(a1, MOVES, focus, example)
            rank_heatmap(a2, MOVES, focus)
            plt.show()
        except Exception as exc:
            print('re-ranking figure skipped:', type(exc).__name__, exc)
        try:
            molecule_card(focus, example)
        except Exception as exc:
            print('molecule card skipped:', type(exc).__name__, exc)
elif SHOW:
    note('No diagnostics.', 'The consensus layer did not run in this session (see the stage notes above).', BLUE)