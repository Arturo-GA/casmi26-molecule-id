# ── Configuration ─────────────────────────────────────────────────────────────────────────────
V28_PARITY_ROLLBACK = False   # Set True to disable v29/v30 additions and restore exact v28 (0.495 LB) execution order
V29_PARITY_ROLLBACK = False   # Set True to disable v30 NPX and restore exact v29 (0.500 LB) execution order

VARIANT = 'CUSTOM'
#   V0  baseline 0.465 answers, no neural term
#   V1  public 0.466 recipe: neural reciprocal-rank fusion, weight 0.25 everywhere
#   V2  leader-safe consensus: rank 1 as V1, ranks 2-25 at neural weight 0.50   (upstream default)
#   V3  V2 + tail rescue: outside candidates may take the last 3 places by neural score
#   V4  bold consensus: rank 1 as V1, ranks 2-25 at neural weight 1.00
#   'CUSTOM' uses the weights below (w_top=0.25, w_mid=0.75, rescue=0)
CUSTOM = dict(w_top=0.25, w_mid=0.75, rescue=0)

RRF_OFFSET = 3.0              # k in 1/(k + rank), as in the public recipe
COMMIT_MODE = 'smoke'         # 'smoke': the commit run ranks 12 visible molecules and draws every figure
                              # 'fast' : the commit run skips the pipeline (saves ~20 GPU minutes);
                              #          the scoring rerun on the hidden test always runs in full
OUTSIDERS_PER_MOLECULE = 20   # candidate pool for the tail rescue and deduplication backfill
TIME_GUARD_HOURS = 7.5        # optional stages are skipped once the session has run this long
QUIET_LOGS = True             # one line per pipeline stage here; full logs stay in /kaggle/working/*.log
ENABLE_TAIL_SLOT = True
PHYSICAL_POST_SECONDS = 1500

# This notebook: CUSTOM, rank 1 at neural weight 0.25, ranks 2-25 at 0.75. PHYSICAL switches the fragment check,
# PROVENANCE the provenance reranker; neural model: Dual-Neural 50/50 z-score ensemble (public v1 + v80).
SEED_DATASET = 'casmi26-self-trained-scorer-seeds'
PHYSICAL = True
PROVENANCE = False
# variant M: the fragment check reads variants/submission_V2.csv (cell 5 as upstream, the input of Spectral Parallax V17);
# the merge cell after the provenance cell keeps only its rank-1 moves, on the CUSTOM order
FRAG_ON_V2 = True
# Reclaim slots wasted on duplicate InChIKey-14 answers, then refill them with
# candidates that share no InChIKey-14 with what is already listed.
ENABLE_K14_DEDUP = True

# ── Final layer: Consensus Rank-1 Protection, Calibrated DocPrior & Scored Outsider + LOTUS Backfill ──
POP_W, SPEC_W, NP_W = 0.12, 0.12, 0.12
LIB_HIT_GATE = 0.78
NP_PROMO_MARGIN = None        # None strictly protects consensus Rank-1 leaders against false-positive demotions
PIN_OLD_LEADER = True
OUTSIDER_FILL = True

# ── v8: timsTOF Mass-Accuracy Prior (Ranks 2-25) & Mass Rank-1 Rule ──
V8 = 'MASS'                   # 'MASS': timsTOF mass prior ON, destructive RR8 isomer reranker OFF
assert V8 in ('MASS', 'RR', 'BOTH', 'BASE'), V8
MASS_ON = V8 in ('MASS', 'BOTH')
RR8 = V8 in ('RR', 'BOTH')
MASS_CENTER, MASS_FREE, MASS_FULL, MASS_W = -1.5, 3.0, 8.0, 0.15   # ppm of (exact - neutral)/neutral; above NP_W 0.12
MASS_LEAD_OFF, MASS_LIB_TAU = 5.0, 0.90                             # rank-1 rule: leader beyond 5 ppm, library < 0.90
MASS_PEN, MASS_PPM = {}, {}   # filled by Stage 5 mass prior table

# ── Stage 7: Controlled External Spectral Library Overlay (Pinned v14 Anchor + Tier-2 Hedge + NIST-Clean) ──
EXTLIB_TAU = 0.80             # Verified 0.487 v14 direct-hit cosine similarity threshold
EXTLIB_TIER2_TAU = 0.72       # Tier-2 Rank-2 hedge for cosine in [0.72, 0.80) (Rank 1 kept; zz3t3rn41 / goodpjw2008)
EXTLIB_NIST_CLEAN = True      # Host rule 750330 compliance filter: drop NIST-derived rows when source_library exists
EXTLIB_LIB_TAU = 0.90         # Pipeline library confidence shield threshold
EXTLIB_K = 4                  # Minimum matched MS/MS fragment peaks (v14 anchor)
EXTLIB_MAX_PPM = 15.0         # Candidate exact-mass sanity gate against query neutral mass
ENABLE_EXTLIB2 = False        # Ablation gate: isolate N-1c on v14 ExtLib (Source A+B) before enabling Source C
EXTLIB_CROSS_ADDUCT = False   # Ablation gate: preserve strict v14 precursor_mz matching until ExtLib2 is validated
ENABLE_DUAL_MODE_MASS_SYNC = True   # Dual-mode ([M+H]+ & [M-H]-) neutral mass consensus guard (ranks 2-25)
DUAL_MODE_MAX_PPM = 3.0             # Strict 3.0 ppm tolerance when [M+H]+ & [M-H]- agree within 25 ppm

# ── N-1c: Within-Test Molecular Network Analogue Re-ranking (GNPS-Style) ──
ENABLE_N1C = True
N1C_LAM = 0.35                # network consensus blend weight (clears Rank-1/2 2.69 SD z-gap; 0.492 LB)
N1C_TAU = 0.60                # modified cosine edge threshold (>= 6 matched peaks)
N1C_LIB_SHIELD = 0.90         # protect Rank-1 when library_max >= 0.90

# ── Stage 6c: N-1c D-L1 (train.parquet Consensus Anchors + Edit-Mass Plausibility + 2-Step, Ranks 2-25) ──
ENABLE_N1C_DL1 = True         # Rollback flag: set False to preserve exact v26/v27 (0.494 LB) submission
N1C_DL1_LAM = 0.35            # D-L1 network consensus blend weight
N1C_DL1_LIB_K = 5             # Known-structure train.parquet consensus anchors kept per query
N1C_DL1_BUDGET_S = 1800.0     # Max wall-clock budget for D-L1 train library + 2-step reranking
N1C_DL1_SESSION_S = 8.2 * 3600  # Hard session guard before Stage 7/7b/7c & 9h Kaggle GPU limit

# ── Stage 7b / 7c: P5 Tail -> FR 3-25 (omerfarukmerey 0.500 LB order; rollback flips back to FR -> P5) ──
RUN_FR325_AFTER_P5 = True     # True (v29): P5 Tail -> FR 3-25 so FRNet scores newly inserted P5 candidates
ENABLE_P5_TAIL = True         # Rollback flag: set False to disable P5 Tail Engine-1 recall expansion
P5_TAIL_BUDGET_S = 5400.0     # Max wall-clock budget for Engine 1 P5 rerun + atomic merge
P5_TAIL_SESSION_S = 8.0 * 3600  # Hard session guard leaving time for FR 3-25, APRIOR, UNIQ, and E180X
ENABLE_FR325 = True           # Rollback flag: set False to disable FR 3-25 fragment re-ranking
FR325_W = 3.0                 # Blend weight on within-list FRNet z-scores (key = -rank + W * z)
FR325_BUDGET_S = 2400.0       # Max wall-clock budget for FR 3-25 fragment featurization & scoring
FR325_SESSION_S = 8.2 * 3600  # Hard session guard before APRIOR/UNIQ/E180X and 9h Kaggle GPU limit

# ── Stage 8a: APRIOR Empirical Adduct-Pattern Prior (goodpjw2008 / omerfarukmerey 0.500 LB, Ranks 2-25) ──
ENABLE_APRIOR = True
APRIOR_LAM = 0.5
APRIOR_GAMMA = 1.5
APRIOR_KEEP1 = True           # Strictly lock Rank-1 (validated 0.500 LB; moving Rank-1 without shield dropped to 0.459)
APRIOR_PROTECT = True
APRIOR_PROTECT_LIB = 0.90
APRIOR_N_TRAIN = 60000
APRIOR_TREES = 300
APRIOR_BUDGET_S = 1500.0
APRIOR_SESSION_S = 8.65 * 3600

# ── Stage 8b: UNIQ 1.1 Test-Set Structure Uniqueness (goodpjw2008 / omerfarukmerey 0.500 LB) ──
ENABLE_UNIQ = True
UNIQ_TAU_OWN = 0.60
UNIQ_DELTA = 0.05
UNIQ_SINK = True
UNIQ_TAU_SINK = 0.85
UNIQ_DELTA_SINK = 0.10
UNIQ_MIN_MATCH = 4
UNIQ_MAX_REFS = 48
UNIQ_ROUNDS = 3
UNIQ_FP = True
UNIQ_DELTA_FP = 0.0
UNIQ_FP_TOP = 3
UNIQ_BUDGET_S = 1800.0
UNIQ_FP_BUDGET_S = 1200.0
UNIQ_SESSION_S = 8.75 * 3600

# ── Stage 8c: NPX Learned Natural-Product Likeness (kozykappa 0.505 LB) ──
ENABLE_NPX = True
NPX_RANK1 = True
NPX_LAM = 0.35
NPX_GAMMA = 1.5
NPX_CLIP = 4.0
NPX_LEAD_MAX = 0.02
NPX_ALT_MIN = 0.60
NPX_ALT_DEPTH = 5
NPX_N_TRAIN = 25000
NPX_BUDGET_S = 1200.0
NPX_SESSION_S = 8.72 * 3600

# ── Stage 8d: E180X Synthetic-Library Non-NP Demotion (goodpjw2008 0.499 LB) ──
ENABLE_E180X = True
E180X_TIER_B = True
E180X_BUDGET_S = 900.0
E180X_SESSION_S = 8.80 * 3600

if V29_PARITY_ROLLBACK:
    ENABLE_NPX = False

if V28_PARITY_ROLLBACK:
    EXTLIB_TIER2_TAU = None
    RUN_FR325_AFTER_P5 = False
    FR325_SESSION_S = 8.4 * 3600
    P5_TAIL_SESSION_S = 8.6 * 3600
    ENABLE_APRIOR = False
    ENABLE_UNIQ = False
    ENABLE_NPX = False
    ENABLE_E180X = False