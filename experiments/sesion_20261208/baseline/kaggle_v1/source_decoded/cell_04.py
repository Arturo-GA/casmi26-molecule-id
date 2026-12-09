# ── Figure 1 · what a move is worth, and a toy model of rank fusion (Tufte Style #FFFFF8) ──────
def toy_fusion(mus, n=24000, seed=11, rules=((0.25, 0.25), (0.25, 0.50), (0.25, 0.75))):
    """MRR change against the baseline order for reciprocal-rank rules (w_top, w_mid), offset 3."""
    rng = np.random.default_rng(seed)
    p = np.zeros(26); p[1:6] = [0.40, 0.07, 0.035, 0.025, 0.02]
    t = np.arange(6, 26) ** -0.9; p[6:] = t / t.sum() * 0.23; p[0] = 1 - p[1:].sum()
    star = rng.choice(26, size=n, p=p)                      # 0 = answer not among the 25
    rows = np.flatnonzero(star > 0); col = star[rows] - 1
    b = np.arange(1, 26)[None, :]
    ranks = np.broadcast_to(np.arange(25), (n, 25))
    base = np.zeros(n); base[rows] = 1.0 / star[rows]
    out = {r: [] for r in rules}; top1 = []
    for mu in mus:
        z = rng.normal(size=(n, 25)) + 1.0 / np.sqrt(b)     # mild agreement with the pipeline's order
        z[rows, col] += mu
        nr = np.empty((n, 25), int); np.put_along_axis(nr, np.argsort(-z, 1, kind='stable'), ranks + 1, 1)
        top1.append(float((nr[rows, col] == 1).mean()))
        def positions(w):
            o = np.argsort(-(1 / (3 + b) + w / (3 + nr)), 1, kind='stable')
            pos = np.empty((n, 25), int); np.put_along_axis(pos, o, ranks, 1)
            return pos, o[:, 0]
        for wt, wm in rules:
            pt, lead = positions(wt)
            if wm == wt:
                final = pt[rows, col]
            else:
                pm, _ = positions(wm)
                a, l = pm[rows, col], pm[rows, lead[rows]]
                final = np.where(lead[rows] == col, 0, a + (l > a))
            mrr = np.zeros(n); mrr[rows] = 1.0 / (final + 1)
            out[(wt, wm)].append(mrr.mean() - base.mean())
    return np.array(top1), {k: np.array(v) for k, v in out.items()}


if SHOW:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.5), facecolor=TUFTE_PAPER,
                                   gridspec_kw=dict(width_ratios=[1, 1.38], wspace=0.32))
    fig.patch.set_facecolor(TUFTE_PAPER)
    moves = [('Rank 2 -> 1', 1 - 1 / 2), ('Rank 3 -> 2', 1 / 2 - 1 / 3), ('Rank 8 -> 3', 1 / 3 - 1 / 8),
             ('Rank 15 -> 6', 1 / 6 - 1 / 15), ('Rank 25 -> 12', 1 / 12 - 1 / 25), ('Outside -> 25', 1 / 25)]
    y = np.arange(len(moves))[::-1]
    vals = [v for _, v in moves]
    bar_cols = [VIOLET if i == 0 else BLUE for i in range(len(moves))]
    ax1.barh(y, vals, height=0.52, color=bar_cols, edgecolor='none')
    for yi, (lab, v), c_bar in zip(y, moves, bar_cols):
        ax1.text(v + 0.012, yi, f'+{v:.3f}', va='center', color=c_bar,
                 fontweight='bold' if v >= 0.4 else 'normal', fontsize=9.5)
    ax1.set_yticks(y, [m for m, _ in moves]); ax1.set_xlim(0, 0.62)
    style_tufte_ax(ax1, x_bounds=(0.0, 0.50), y_bounds=(0, len(moves) - 1))
    ax1.spines['left'].set_visible(False); ax1.tick_params(axis='y', length=0)
    ax1.set_xlabel('Reciprocal-Rank Gain (1/r_new - 1/r_old)')
    ax1.set_title('Hyperbolic Leverage of Rank-1 vs. Secondary Moves')

    mus = np.linspace(0, 1.5, 13)
    top1, curves = toy_fusion(mus)
    names = {(0.25, 0.25): ('V1 (0.25 / 0.25, 0.466 LB)', BLUE),
             (0.25, 0.50): ('V2 (0.25 / 0.50, 0.468 LB)', AQUA),
             (0.25, 0.75): ('CUSTOM (0.25 / 0.75, 0.472 LB)', VIOLET)}
    ax2.axhline(0, color=GRID, lw=0.75, ls='--')
    for key, (lab, col) in names.items():
        ax2.plot(mus, curves[key], color=col, lw=1.8, solid_capstyle='round', label=lab)
        ax2.plot(mus[-1], curves[key][-1], 'o', color=col, ms=5, mec=TUFTE_PAPER, mew=1.2)
    ax2.set_xlim(mus[0] - 0.05, mus[-1] + 0.08)
    style_tufte_ax(ax2, x_bounds=(float(mus[0]), float(mus[-1])))
    ax2.set_xticks(mus[::2], [f'{m:.2f}\n({t:.0%})' for m, t in zip(mus[::2], top1[::2])])
    ax2.set_xlabel('Quad-Neural Signal Strength mu (Share of True Structures Ranked 1st)')
    ax2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:+.3f}'))
    ax2.set_ylabel('MRR@25 Gain vs. Baseline Order')
    ax2.set_title('Asymmetric Leader-Safe Fusion Gains with Quad-Neural Discrimination')
    ax2.legend(loc='upper left')
    plt.show()