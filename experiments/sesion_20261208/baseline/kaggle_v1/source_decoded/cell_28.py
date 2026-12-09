# ── Figure 7 · tautomer multiplicity bias in skeleton voting (Tufte Style #FFFFF8) ──────────────
def simulate_lists(n=1500, n_skel=30, signal=1.5, shared=1.0, jitter=0.15, max_forms=4, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        true = int(rng.integers(n_skel))
        forms = rng.integers(1, max_forms + 1, size=n_skel)
        base = rng.normal(0.0, shared, size=n_skel)
        base[true] += signal
        skel = np.repeat(np.arange(n_skel), forms)
        score = base[skel] + rng.normal(0.0, jitter, size=len(skel))
        out.append((skel, score, true))
    return out


def mrr_at_25(lists, lam, temperature=1.0, mode='mass'):
    rr = []
    for skel, score, true in lists:
        z = np.exp((score - score.max()) / temperature)
        p = z / z.sum()
        n_forms = np.bincount(skel)
        if mode == 'mass':
            mass = np.bincount(skel, weights=p) / np.maximum(n_forms, 1) ** lam
        else:  # best form only
            mass = np.zeros(len(n_forms)); np.maximum.at(mass, skel, p)
        order = np.argsort(-mass, kind='stable')[:25]
        hit = np.where(order == true)[0]
        rr.append(1.0 / (hit[0] + 1) if len(hit) else 0.0)
    return float(np.mean(rr))


LISTS = simulate_lists()
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
CURVE = [mrr_at_25(LISTS, lam) for lam in LAMS]
BEST_LAM = LAMS[int(np.argmax(CURVE))]
MAX_FORM = mrr_at_25(LISTS, 0.0, mode='max')

fig, ax = plt.subplots(figsize=(8.6, 3.6), facecolor=TUFTE_PAPER)
ax.plot(LAMS, CURVE, color=BLUE, lw=1.6, marker='o', ms=4)
ax.plot([BEST_LAM], [max(CURVE)], 'o', color=RED, ms=7)
ax.axhline(MAX_FORM, color=QUIET_GRAY, lw=0.8, xmin=0.02, xmax=0.98)
ax.text(LAMS[0], MAX_FORM + 0.002, f'best form only: {MAX_FORM:.3f}', color=INK2, fontsize=9)
ax.annotate(f'lam = {BEST_LAM:g}: {max(CURVE):.3f}', (BEST_LAM, max(CURVE)), xytext=(0, 12),
            textcoords='offset points', ha='center', color=RED, fontsize=9.5)
ax.annotate(f'plain sum: {CURVE[0]:.3f}', (0.0, CURVE[0]), xytext=(16, 12),
            textcoords='offset points', color=INK, fontsize=9.5)
ax.set_xlabel('exponent lam on the number of written forms per skeleton')
ax.set_ylabel('simulated MRR@25')
ax.set_title('Dividing a skeleton\'s mass by its form count recovers the lost ranks')
style_tufte_ax(ax, x_bounds=(min(LAMS), max(LAMS)), y_bounds=(min(CURVE), max(CURVE)))
plt.show()
tiles([
    ('MRR@25, plain sum (lam = 0)', f'{CURVE[0]:.4f}', '1,500 simulated lists, 30 skeletons each'),
    (f'MRR@25, lam = {BEST_LAM:g}', f'{max(CURVE):.4f}', f'{max(CURVE) - CURVE[0]:+.4f} against the plain sum'),
    ('MRR@25, best form only', f'{MAX_FORM:.4f}', 'ignores the extra forms entirely'),
])
