# ── Figure 3 · 6-stage pipeline architecture map (Tufte Style #FFFFF8) ─────────────────────────
from matplotlib.patches import FancyBboxPatch


def pipeline_map():
    fig = plt.figure(figsize=(14.5, 6.2), facecolor=TUFTE_PAPER)
    fig.patch.set_facecolor(TUFTE_PAPER)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=TUFTE_PAPER)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    cols = [
        ('1. Evidence & Pools', None, [
            ('MS/MS Spectra', '1-16 per molecule · timsTOF\nadduct, polarity, collision energy', MUTED),
            ('Reference Library', '2.54 M training spectra\n+ 751 public MassBank / MoNA / GNPS', MUTED),
            ('Candidate Stores', 'pool 0.71 M (training + COCONUT)\nPubChem 105.9 M + LOTUS 150k\nChEBI · LIPID MAPS · PubChemLite', MUTED)]),
        ('2. Retrieval Engines', None, [
            ('Engine 1 (Main)', 'FPNet full1 · 4 LightGBM rankers\nanalogue generation · popularity re-order', BLUE),
            ('Engine 2 (BIO+AFIX)', 'two rankers (BIO + AFIX)\n8 + 4 gradient-boosted models', ORANGE),
            ('PubChem Channel', 'FPNet A + B + fold-safe model\ndocumentation prior · 25 proposals', AQUA)]),
        ('3. Baseline Fusion', None, [
            ('Gated Merge', 'PubChem slots when library match < 0.90\nrank-1 promotion on leader evidence', MUTED),
            ('Identity Fusion', 'one vote per metric identity\nweights 1.0 / 0.6, offset 3', MUTED),
            ('Forward Simulators', 'GLACIER · ICEBERG · MetFrag-lite\nsame-formula re-order of top 40 (0.465)', MUTED)]),
        ('4-6. Quad-Neural & Variant M (v5)', VIOLET, [
            ('Quad-Neural Ensemble', '0.5*z(v1) + 0.5*mean_z(3x v80 seeds)\ninclusive OR across listed & 20 outsiders', VIOLET),
            ('Variant M + Rank-1 Guard', 'V2 physical moves -> CUSTOM (0.25/0.75)\nNP_PROMO_MARGIN=None + PIN_OLD_LEADER', VIOLET),
            ('Calibrated DocPrior', 'POP_W=0.10, SPEC_W=0.05, NP_W=0.02\ngated at LIB_HIT_GATE=0.87 (Ranks 2-25)', VIOLET),
            ('InChIKey-14 Dedup & Fill', 'tautomer K14 dedup + quad-neural outsider\n& 15 ppm LOTUS backfill -> 0.481+ LB', VIOLET)]),
    ]
    x0s, w = [0.012, 0.264, 0.516, 0.768], 0.22
    top, bottom = 0.885, 0.04
    for (head, head_col, boxes), x0 in zip(cols, x0s):
        ax.text(x0 + 0.004, 0.955, head.upper(), fontsize=10, fontweight='bold',
                color=head_col or INK, va='center')
        gap = 0.022
        h = (top - bottom - gap * (len(boxes) - 1)) / len(boxes)
        for i, (title, body, stripe) in enumerate(boxes):
            y = top - (i + 1) * h - i * gap
            new = head_col is not None
            ax.add_patch(FancyBboxPatch((x0, y), w, h, boxstyle='round,pad=0,rounding_size=0.008',
                                        fc=TUFTE_PAPER, ec=VIOLET if new else GRID, lw=1.1 if new else 0.8))
            ax.add_patch(FancyBboxPatch((x0, y + 0.010), 0.005, h - 0.020, boxstyle='round,pad=0,rounding_size=0.002',
                                        fc=stripe, ec='none'))
            ax.text(x0 + 0.016, y + h - 0.026, title, fontsize=10.8, fontweight='bold', color=INK, va='top')
            ax.text(x0 + 0.016, y + h - 0.075, body, fontsize=9.2, color=INK2, va='top', linespacing=1.42)
    for xa in (0.236, 0.488, 0.740):
        ax.annotate('', xy=(xa + 0.024, 0.46), xytext=(xa + 0.002, 0.46),
                    arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.3, mutation_scale=14))
    plt.show()


if SHOW:
    pipeline_map()