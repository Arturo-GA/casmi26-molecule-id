# ── Figure 2 · the visible test file at a glance ─────────────────────────────────────────────
def mean_ce(v):
    try:
        a = np.atleast_1d(np.asarray(v, dtype=float))
        return float(np.nanmean(a)) if a.size else np.nan
    except (TypeError, ValueError):
        return np.nan


if SHOW:
    try:
        te_view = pd.read_parquet(COMP / 'test.parquet')
        te_view['ce'] = te_view.collision_energy_ev.map(mean_ce) if 'collision_energy_ev' in te_view else np.nan
        te_view['n_peaks'] = te_view.ms2_mzs.map(len)
        per_mol = te_view.groupby('molecule_id').size()
        tiles([('Molecules', f'{te_view.molecule_id.nunique():,}', 'visible format example'),
               ('Spectra', f'{len(te_view):,}', f'median {per_mol.median():.0f} per molecule'),
               ('Ion forms', f'{te_view.adduct.nunique()}', f'most common {te_view.adduct.mode().iat[0]}'),
               ('Peaks per spectrum', f'{te_view.n_peaks.median():.0f}', 'median'),
               ('Positive mode', f"{te_view.ionization_mode.eq('positive').mean():.0%}", 'share of spectra')])

        fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), facecolor=TUFTE_PAPER, gridspec_kw=dict(wspace=0.38))
        fig.patch.set_facecolor(TUFTE_PAPER)
        for _ax in axes: style_tufte_ax(_ax)
        counts = per_mol.value_counts().sort_index()
        axes[0].bar(counts.index, counts.values, width=0.62, color=BLUE)
        axes[0].set_title('Spectra per molecule'); axes[0].set_xlabel('spectra'); axes[0].set_ylabel('molecules')
        axes[0].grid(axis='x', visible=False)

        share = te_view.adduct.value_counts(normalize=True)
        top = share.head(5)
        if len(share) > 5:
            top = pd.concat([top, pd.Series({'other': share.iloc[5:].sum()})])
        yy = np.arange(len(top))[::-1]
        axes[1].barh(yy, top.values, height=0.55, color=BLUE)
        for yi, v in zip(yy, top.values):
            axes[1].text(v + 0.01, yi, f'{v:.0%}', va='center', fontsize=9.5, color=INK)
        axes[1].set_yticks(yy, top.index); axes[1].set_xlim(0, min(1.0, top.max() * 1.35))
        axes[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        axes[1].grid(axis='y', visible=False); axes[1].tick_params(axis='y', length=0)
        axes[1].set_title('Ion form (adduct)')

        ce = te_view.ce.dropna()
        if len(ce):
            axes[2].hist(ce, bins=24, color=BLUE, rwidth=0.85)
        axes[2].set_title('Collision energy'); axes[2].set_xlabel('eV'); axes[2].set_ylabel('spectra')
        axes[2].grid(axis='x', visible=False)

        axes[3].hist(te_view.precursor_mz, bins=28, color=BLUE, rwidth=0.85)
        axes[3].set_title('Precursor m/z'); axes[3].set_xlabel('m/z'); axes[3].set_ylabel('spectra')
        axes[3].grid(axis='x', visible=False)
        plt.show()

        # One molecule, all of its spectra: stems scaled to the base peak, precursor marked.
        example_mid = per_mol.sort_values(ascending=False, kind='stable').index[0]
        ex = te_view[te_view.molecule_id == example_mid].sort_values('ce', kind='stable').head(4)
        fig, axes = plt.subplots(len(ex), 1, figsize=(13, 1.55 * len(ex) + 0.6), sharex=True, facecolor=TUFTE_PAPER,
                                 gridspec_kw=dict(hspace=0.25))
        fig.patch.set_facecolor(TUFTE_PAPER)
        axes = np.atleast_1d(axes)
        xmax = float(ex.precursor_mz.max()) * 1.06
        for ax, r in zip(axes, ex.itertuples(index=False)):
            mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
            it = it / it.max() if it.size and it.max() > 0 else it
            ax.vlines(mz, 0, it, color=BLUE, lw=1.1)
            ax.plot([r.precursor_mz], [1.08], 'v', color=ORANGE, ms=6)
            style_tufte_ax(ax); ax.set_ylim(0, 1.42); ax.set_yticks([0, 1], ['0', '1'])
            ce_txt = f'{r.ce:.0f} eV' if np.isfinite(r.ce) else 'CE n/a'
            ax.text(0.003, 0.97, f'{r.adduct} · {ce_txt} · {len(mz)} peaks', transform=ax.transAxes,
                    fontsize=9.5, color=INK2, va='top')
        axes[0].set_title(f'One molecule, every spectrum: {example_mid}  (▼ precursor)')
        axes[-1].set_xlabel('m/z'); axes[-1].set_xlim(0, xmax)
        plt.show()
        del te_view
    except Exception as exc:
        print('data overview skipped:', type(exc).__name__, exc)