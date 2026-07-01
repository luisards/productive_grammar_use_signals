#!/usr/bin/env python3
"""
Task-Level Evidence Encoding Analysis
======================================
Primary analysis for the AISLA pilot paper.

Research question: How should behavioral evidence be encoded to estimate
a learner's knowledge state in a graph-based domain model?

The six sub-questions are about parameterizing the update function:
  Q1. Realization → schema (breadth as proxy)
  Q2. Independent vs. scaffolded weight
  Q3. Non-target evidence: negative or neutral?
  Q4. Breadth contribution
  Q5. Cross-context realization (acknowledged as future work)
  Q6. Probe prediction — which encoding best predicts spontaneous production?

Analysis A (main): Task-level prediction
  Unit:    learner × task (20 learners × 19 predictable tasks ≈ 380 obs.)
  Outcome: independent target production during this task (binary)
           — at least one turn classified as independent_sustained or
             independent_initiated
  Features: cumulative/recency-weighted evidence from all prior tasks,
            computed at task boundaries
  Models:  M0–M6 with LOUO-CV

Analysis B (validation): Probe task prediction
  Unit:    learner × construction (20 learners × 2 constructions = 40 obs.)
  Outcome: independent target use on the post-probe task
  Features: full treatment-phase evidence profile (tasks 3–18)
  Method:  single-feature AUCs or correlations

Models:
  M0: Intercept only
  M1: Binary cumulative  — C_k = proportion of prior turns with target
  M2: Binary recency      — R_k = exponentially-weighted binary trace
  M3: Typed cumulative    — proportions for 4 evidence types (avoidance ref.)
  M4: Typed recency       — recency-weighted proportions
  M5: Typed cum. + breadth
  M6: Typed rec. + breadth
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             balanced_accuracy_score, log_loss)
import matplotlib.pyplot as plt
import re
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 150

# Paths are resolved relative to this script so it can be run from anywhere.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
OUTPUT_DIR = BASE_DIR / 'outputs'
OUTPUT_DIR.mkdir(exist_ok=True)

# =========================================================================
# Shared helpers
# =========================================================================
PP_STOP = {'a', 'an', 'the', 'to', 'no', 'not', 'i', 'you', 'we', 'they',
           'my', 'your', 'been', 'some', 'any', 'also', 'already', 'never',
           'ever', 'just', 'recently', 'it'}
PC_STOP = {'thing', 'nothing', 'something', 'anything', 'everything',
           'morning', 'evening', 'during', 'king', 'ring', 'bring',
           'spring', 'string', 'sting', 'being', 'going'}

def extract_verbs(text, template_id, pp_templates, pc_templates):
    verbs = set()
    if template_id in pp_templates:
        for m in re.finditer(r"(?:have|has|haven't|hasn't|'ve)\s+(\w+)",
                             text.lower()):
            v = m.group(1)
            if v not in PP_STOP:
                verbs.add(v)
    elif template_id in pc_templates:
        for m in re.finditer(r'\b(\w+ing)\b', text.lower()):
            v = m.group(1)
            if v not in PC_STOP:
                verbs.add(v)
    return verbs


DECAY = 0.85
PP_TEMPLATES = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
PC_TEMPLATES = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
ALL_TEMPLATES = sorted(PP_TEMPLATES + PC_TEMPLATES)

EVIDENCE_TYPES = ['independent_sustained', 'independent_initiated',
                  'scaffolded', 'engaged_nontarget', 'avoidance']
MODELED_CATEGORIES = ['independent_sustained', 'independent_initiated',
                      'scaffolded', 'engaged_nontarget']

results_text = []
def log(msg=""):
    print(msg)
    results_text.append(msg)


# =========================================================================
# 1. Data Loading
# =========================================================================
df = pd.read_csv(DATA_DIR / 'message_with_uptake.tsv', sep='\t')
for col in ['hasTarget', 'isRecast', 'tip', 'isUptake', 'isTipUptake']:
    df[col] = df[col].map({True: True, False: False, 'True': True,
                           'False': False, 't': True, 'f': False})
df['create_timestamp'] = pd.to_datetime(df['create_timestamp'])
df = df.sort_values(['task_id', 'create_timestamp']).reset_index(drop=True)

user_df = df[df['sender'] == 'User'].copy()
task_counts = user_df.groupby('user_id')['template_id'].nunique()
complete_users = sorted(task_counts[task_counts >= 20].index)

udf = user_df[user_df['user_id'].isin(complete_users)].copy()
template_order = {t: i + 1 for i, t in enumerate(ALL_TEMPLATES)}
udf['task_order'] = udf['template_id'].map(template_order)


# =========================================================================
# 2. Evidence-Type Classification (per turn)
# =========================================================================
evidence_records = []

for uid in complete_users:
    u_tasks = udf[udf['user_id'] == uid]['task_id'].unique()

    for tid in sorted(u_tasks):
        task_all = df[df['task_id'] == tid].sort_values('create_timestamp')
        task_user = task_all[task_all['sender'] == 'User'].reset_index(drop=True)
        template_id = task_all['template_id'].iloc[0]
        task_ord = template_order.get(template_id, 0)

        prev_user_had_target = False

        for msg_idx in range(len(task_user)):
            row = task_user.iloc[msg_idx]
            content = str(row['content']) if pd.notna(row['content']) else ''
            word_count = len(content.split()) if content.strip() else 0
            has_target = bool(row['hasTarget'])
            is_uptake = bool(row.get('isUptake', False))
            is_tip_uptake = bool(row.get('isTipUptake', False))

            if has_target and (is_uptake or is_tip_uptake):
                evidence_type = 'scaffolded'
            elif has_target and prev_user_had_target:
                evidence_type = 'independent_sustained'
            elif has_target and not prev_user_had_target:
                evidence_type = 'independent_initiated'
            elif not has_target and word_count > 2:
                evidence_type = 'engaged_nontarget'
            else:
                evidence_type = 'avoidance'

            verbs = extract_verbs(content, template_id,
                                  PP_TEMPLATES, PC_TEMPLATES) if has_target else set()

            evidence_records.append({
                'user_id': uid,
                'task_id': tid,
                'template_id': template_id,
                'task_order': task_ord,
                'msg_idx_in_task': msg_idx,
                'create_timestamp': row['create_timestamp'],
                'has_target': has_target,
                'evidence_type': evidence_type,
                'word_count': word_count,
                'verbs': verbs,
            })

            prev_user_had_target = has_target

edf = pd.DataFrame(evidence_records)


# =========================================================================
# 3. Build Task-Level Prediction Dataset (Analysis A)
# =========================================================================
# For each learner, process tasks in template order.
# At the boundary after task k, snapshot cumulative/recency accumulators.
# These features predict the outcome of task k+1.
# Outcome: did the learner produce the target independently during task k+1?

def build_task_level_dataset(evidence_df, users, lam):
    rows = []

    for uid in users:
        u_turns = evidence_df[evidence_df['user_id'] == uid].sort_values(
            ['task_order', 'create_timestamp']).reset_index(drop=True)

        task_orders = sorted(u_turns['task_order'].unique())
        if len(task_orders) < 2:
            continue

        # Accumulators
        cum_total = 0
        cum_target = 0
        cum_counts = {k: 0 for k in EVIDENCE_TYPES}
        all_verbs = set()

        rw_target = 0.0
        rw_total_weight = 0.0
        rw_counts = {k: 0.0 for k in EVIDENCE_TYPES}

        for task_idx in range(len(task_orders)):
            t_ord = task_orders[task_idx]
            task_turns = u_turns[u_turns['task_order'] == t_ord]
            template_id = task_turns['template_id'].iloc[0]

            # Outcome for THIS task (used when predicting from prior evidence)
            has_independent = ((task_turns['evidence_type'] == 'independent_sustained') |
                               (task_turns['evidence_type'] == 'independent_initiated')).any()

            # If this isn't the first task, record a prediction row
            # (features = state BEFORE this task, outcome = this task)
            if task_idx > 0:
                total_turns_seen = cum_total
                if total_turns_seen == 0:
                    C_k = 0.0
                    R_k = 0.0
                    E_cum = {k: 0.0 for k in MODELED_CATEGORIES}
                    E_rw = {k: 0.0 for k in MODELED_CATEGORIES}
                else:
                    C_k = cum_target / total_turns_seen
                    R_k = rw_target / rw_total_weight if rw_total_weight > 0 else 0.0
                    E_cum = {k: cum_counts[k] / total_turns_seen
                             for k in MODELED_CATEGORIES}
                    rw_denom = sum(rw_counts.values())
                    E_rw = {k: rw_counts[k] / rw_denom if rw_denom > 0 else 0.0
                            for k in MODELED_CATEGORIES}

                breadth = len(all_verbs)

                row_dict = {
                    'user_id': uid,
                    'task_order': t_ord,
                    'template_id': template_id,
                    'construction': 'PP' if template_id in PP_TEMPLATES else 'PC',
                    'is_probe': t_ord in [1, 2, 19, 20],
                    'total_turns_seen': total_turns_seen,
                    'tasks_completed': task_idx,
                    'y': int(has_independent),
                    'C_k': C_k,
                    'R_k': R_k,
                    'breadth': breadth,
                }
                for k in MODELED_CATEGORIES:
                    row_dict[f'E_cum_{k}'] = E_cum[k]
                    row_dict[f'E_rw_{k}'] = E_rw[k]

                rows.append(row_dict)

            # Now update accumulators with this task's turns
            for _, turn in task_turns.iterrows():
                b_t = int(turn['has_target'])
                e_t = turn['evidence_type']

                cum_target += b_t
                cum_counts[e_t] += 1
                cum_total += 1
                all_verbs |= turn['verbs']

                rw_target = rw_target * lam + b_t
                rw_total_weight = rw_total_weight * lam + 1.0
                for k in EVIDENCE_TYPES:
                    rw_counts[k] *= lam
                rw_counts[e_t] += 1.0

    return pd.DataFrame(rows)


tdf = build_task_level_dataset(edf, complete_users, DECAY)


# =========================================================================
# 4. Report Dataset
# =========================================================================
log("=" * 70)
log("  TASK-LEVEL EVIDENCE ENCODING ANALYSIS")
log("  Primary analysis: predicting independent production per task")
log("=" * 70)

log(f"\nLearners: {len(complete_users)}")
log(f"Total learner turns (across all tasks): {len(edf)}")
log(f"Prediction observations (learner × task, tasks 2–20): {len(tdf)}")
log(f"\nOutcome: independent target production during task")
log(f"  y = 1 (independent production): {tdf['y'].sum()} "
    f"({tdf['y'].mean()*100:.1f}%)")
log(f"  y = 0 (no independent production): {(1-tdf['y']).sum():.0f} "
    f"({(1-tdf['y'].mean())*100:.1f}%)")

log(f"\nEvidence type distribution (all turns):")
type_counts = edf['evidence_type'].value_counts()
for etype in EVIDENCE_TYPES:
    n = type_counts.get(etype, 0)
    pct = n / len(edf) * 100
    log(f"  {etype:<25} {n:>5}  ({pct:.1f}%)")
log(f"  {'TOTAL':<25} {len(edf):>5}")

# Task-level outcome distribution by task position
log(f"\nIndependent production rate by task position:")
for t in sorted(tdf['task_order'].unique()):
    subset = tdf[tdf['task_order'] == t]
    rate = subset['y'].mean() * 100
    n = len(subset)
    construction = 'PP' if subset['template_id'].iloc[0] in PP_TEMPLATES else 'PC'
    probe = ' [PROBE]' if t in [1, 2, 19, 20] else ''
    log(f"  Task {t:>2} ({construction}){probe}: {rate:.1f}% (n={n})")


# =========================================================================
# 5. Analysis A: Model Fitting with LOUO-CV
# =========================================================================
log(f"\n{'='*70}")
log("  ANALYSIS A: TASK-LEVEL MODEL COMPARISON (LOUO-CV)")
log(f"{'='*70}")
log(f"\n  Decay parameter λ = {DECAY}")
log(f"  Reference category: avoidance (dropped from typed models)")
log(f"  Regularization: L2, C = 1.0")
log(f"  Outcome: independent production (not via scaffold)")

y = tdf['y'].values
groups = tdf['user_id'].values
logo = LeaveOneGroupOut()

cum_feats = [f'E_cum_{k}' for k in MODELED_CATEGORIES]
rw_feats = [f'E_rw_{k}' for k in MODELED_CATEGORIES]

model_specs = [
    ('M0: Intercept only',          []),
    ('M1: Binary cumulative',       ['C_k']),
    ('M2: Binary recency',          ['R_k']),
    ('M3: Typed cumulative',        cum_feats),
    ('M4: Typed recency',           rw_feats),
    ('M5: Typed cum. + breadth',    cum_feats + ['breadth']),
    ('M6: Typed rec. + breadth',    rw_feats + ['breadth']),
]

model_results = {}

header = f"\n  {'Model':<28} {'AUC':>7} {'Acc':>7} {'BAcc':>7} {'LogLoss':>8} {'k':>3}"
log(header)
log("  " + "-" * (len(header) - 3))

for name, features in model_specs:
    y_prob = np.zeros(len(y), dtype=float)
    y_pred = np.zeros(len(y), dtype=int)

    if len(features) == 0:
        global_base = y.mean()
        y_prob[:] = global_base
        y_pred[:] = int(global_base >= 0.5)
    else:
        X = tdf[features].values
        for train_idx, test_idx in logo.split(X, y, groups):
            model = LogisticRegression(max_iter=2000, solver='lbfgs',
                                       C=1.0, penalty='l2')
            model.fit(X[train_idx], y[train_idx])
            y_pred[test_idx] = model.predict(X[test_idx])
            y_prob[test_idx] = model.predict_proba(X[test_idx])[:, 1]

    y_prob_clipped = np.clip(y_prob, 1e-7, 1 - 1e-7)

    acc = accuracy_score(y, y_pred)
    bacc = balanced_accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_prob)
    ll = log_loss(y, y_prob_clipped)

    model_results[name] = {
        'auc': auc, 'acc': acc, 'bacc': bacc, 'logloss': ll,
        'features': features, 'y_prob': y_prob, 'y_pred': y_pred,
    }

    log(f"  {name:<28} {auc:.3f}  {acc:.3f}  {bacc:.3f}  {ll:>7.4f}  {len(features):>2}")


# =========================================================================
# 6. Full-Sample Coefficients
# =========================================================================
log(f"\n{'='*70}")
log("  COEFFICIENT ESTIMATES (FULL SAMPLE)")
log(f"{'='*70}")
log(f"  Reference category: avoidance")
log(f"  All coefficients relative to a history of avoidance.\n")

for name, features in model_specs:
    if len(features) == 0:
        continue
    X = tdf[features].values
    full_model = LogisticRegression(max_iter=2000, solver='lbfgs',
                                    C=1.0, penalty='l2')
    full_model.fit(X, y)

    log(f"  --- {name} ---")
    log(f"  {'Feature':<33} {'β':>8} {'OR':>8}")
    log(f"  " + "-" * 53)

    coefs = dict(zip(features, full_model.coef_[0]))
    model_results[name]['coefs'] = coefs
    model_results[name]['intercept'] = full_model.intercept_[0]

    for feat, coef in sorted(coefs.items(), key=lambda x: x[1], reverse=True):
        log(f"    {feat:<31} {coef:>+8.3f} {np.exp(coef):>8.2f}")
    log(f"    {'(intercept)':<31} {full_model.intercept_[0]:>+8.3f}")
    log("")


# =========================================================================
# 7. Evidence Hierarchy (M4 and M6)
# =========================================================================
log(f"{'='*70}")
log("  EVIDENCE HIERARCHY")
log(f"{'='*70}\n")

interp_map = {
    'E_rw_independent_sustained': 'Continuation of prior target use',
    'E_rw_independent_initiated': 'Spontaneous target / self-repair',
    'E_rw_scaffolded':            'Target production via recast or tip',
    'E_rw_engaged_nontarget':     'Substantive response without target',
    'E_cum_independent_sustained': 'Continuation of prior target use',
    'E_cum_independent_initiated': 'Spontaneous target / self-repair',
    'E_cum_scaffolded':            'Target production via recast or tip',
    'E_cum_engaged_nontarget':     'Substantive response without target',
    'breadth':                     'Unique verb forms in target constr.',
}

for mname in ['M4: Typed recency', 'M6: Typed rec. + breadth']:
    if 'coefs' not in model_results[mname]:
        continue
    m_coefs = model_results[mname]['coefs']
    m_auc = model_results[mname]['auc']
    log(f"  --- {mname} (AUC = {m_auc:.3f}) ---\n")
    log(f"  {'Rank':>4}  {'Feature':<28} {'β':>8} {'OR':>8}  Interpretation")
    log("  " + "-" * 82)
    sorted_c = sorted(m_coefs.items(), key=lambda x: x[1], reverse=True)
    for rank, (feat, coef) in enumerate(sorted_c, 1):
        short = feat.replace('E_rw_', '').replace('E_cum_', '')
        interp = interp_map.get(feat, '')
        log(f"    {rank}.  {short:<28} {coef:>+8.3f} {np.exp(coef):>8.2f}  {interp}")
    log(f"  ref.  {'avoidance':<28} {'0.000':>8} {'1.00':>8}  "
        f"Minimal / off-target response")
    log("")


# =========================================================================
# 8. Key Comparisons (answering sub-questions)
# =========================================================================
log(f"{'='*70}")
log("  KEY COMPARISONS — ADDRESSING RESEARCH SUB-QUESTIONS")
log(f"{'='*70}\n")

names = [n for n, _ in model_specs]
m0 = model_results[names[0]]
m1 = model_results[names[1]]
m2 = model_results[names[2]]
m3 = model_results[names[3]]
m4 = model_results[names[4]]
m5 = model_results[names[5]]
m6 = model_results[names[6]]

log(f"  {'Model':<28} {'AUC':>7}  {'Δ vs M0':>8}  {'Δ vs w/o breadth':>17}")
log("  " + "-" * 65)
log(f"  {names[0]:<28} {m0['auc']:.3f}     {'—':>8}  {'—':>17}")
log(f"  {names[1]:<28} {m1['auc']:.3f}  {m1['auc']-m0['auc']:>+8.3f}  {'—':>17}")
log(f"  {names[2]:<28} {m2['auc']:.3f}  {m2['auc']-m0['auc']:>+8.3f}  {'—':>17}")
log(f"  {names[3]:<28} {m3['auc']:.3f}  {m3['auc']-m0['auc']:>+8.3f}  {'—':>17}")
log(f"  {names[4]:<28} {m4['auc']:.3f}  {m4['auc']-m0['auc']:>+8.3f}  {'—':>17}")
log(f"  {names[5]:<28} {m5['auc']:.3f}  {m5['auc']-m0['auc']:>+8.3f}  "
    f"{m5['auc']-m3['auc']:>+16.3f}")
log(f"  {names[6]:<28} {m6['auc']:.3f}  {m6['auc']-m0['auc']:>+8.3f}  "
    f"{m6['auc']-m4['auc']:>+16.3f}")

log(f"\n  --- Sub-question mapping ---")

log(f"\n  Q2. Independent vs. scaffolded weight:")
for mname in ['M3: Typed cumulative', 'M4: Typed recency']:
    if 'coefs' not in model_results[mname]:
        continue
    coefs = model_results[mname]['coefs']
    indep_coefs = [v for k, v in coefs.items() if 'independent' in k]
    scaff_coef = [v for k, v in coefs.items() if 'scaffolded' in k]
    if indep_coefs and scaff_coef:
        avg_indep = np.mean(indep_coefs)
        log(f"    {mname}: avg(independent) β = {avg_indep:+.3f}, "
            f"scaffolded β = {scaff_coef[0]:+.3f}, "
            f"ratio = {avg_indep/scaff_coef[0]:.2f}x" if scaff_coef[0] != 0
            else f"    {mname}: avg(independent) β = {avg_indep:+.3f}, "
            f"scaffolded β = {scaff_coef[0]:+.3f}")

log(f"\n  Q3. Non-target evidence — negative or neutral?")
for mname in ['M3: Typed cumulative', 'M4: Typed recency']:
    if 'coefs' not in model_results[mname]:
        continue
    coefs = model_results[mname]['coefs']
    eng_key = [k for k in coefs if 'engaged_nontarget' in k]
    if eng_key:
        eng_beta = coefs[eng_key[0]]
        direction = "negative" if eng_beta < -0.1 else "neutral" if abs(eng_beta) <= 0.1 else "positive"
        log(f"    {mname}: engaged_nontarget β = {eng_beta:+.3f} → {direction} "
            f"(relative to avoidance reference)")

log(f"\n  Q4. Breadth contribution:")
log(f"    Cumulative typed → + breadth: ΔAUC = {m5['auc']-m3['auc']:+.4f} "
    f"({'improves' if m5['auc'] > m3['auc'] else 'does not improve'})")
log(f"    Recency typed   → + breadth: ΔAUC = {m6['auc']-m4['auc']:+.4f} "
    f"({'improves' if m6['auc'] > m4['auc'] else 'does not improve'})")
if 'coefs' in m5:
    b_coef = m5['coefs'].get('breadth', 0)
    log(f"    M5 breadth β = {b_coef:+.4f}")
if 'coefs' in m6:
    b_coef = m6['coefs'].get('breadth', 0)
    log(f"    M6 breadth β = {b_coef:+.4f}")

log(f"\n  Binary vs. Typed prediction equivalence:")
log(f"    Binary → Typed (cumulative): ΔAUC = {m3['auc']-m1['auc']:+.4f}")
log(f"    Binary → Typed (recency):    ΔAUC = {m4['auc']-m2['auc']:+.4f}")
log(f"    Cumulative → Recency (binary): ΔAUC = {m2['auc']-m1['auc']:+.4f}")
log(f"    Cumulative → Recency (typed):  ΔAUC = {m4['auc']-m3['auc']:+.4f}")


# =========================================================================
# 9. Lambda Sensitivity
# =========================================================================
log(f"\n{'='*70}")
log("  LAMBDA SENSITIVITY CHECK")
log(f"{'='*70}")
log(f"\n  Half-life in turns: -1/log2(λ)\n")

lambdas = [0.75, 0.80, 0.85, 0.90, 0.95]

log(f"  {'λ':>6} {'half-life':>10} {'AUC(M2)':>9} {'AUC(M4)':>9} {'AUC(M6)':>9}")
log("  " + "-" * 48)

for lam in lambdas:
    half_life = -1.0 / np.log2(lam)

    sdf = build_task_level_dataset(edf, complete_users, lam)
    y_s = sdf['y'].values
    g_s = sdf['user_id'].values

    def cv_auc(feats):
        X_s = sdf[feats].values
        y_prob_s = np.zeros(len(y_s), dtype=float)
        for train_idx, test_idx in logo.split(X_s, y_s, g_s):
            mdl = LogisticRegression(max_iter=2000, solver='lbfgs', C=1.0)
            mdl.fit(X_s[train_idx], y_s[train_idx])
            y_prob_s[test_idx] = mdl.predict_proba(X_s[test_idx])[:, 1]
        return roc_auc_score(y_s, y_prob_s)

    auc_m2 = cv_auc(['R_k'])
    rw_f = [f'E_rw_{k}' for k in MODELED_CATEGORIES]
    auc_m4 = cv_auc(rw_f)
    auc_m6 = cv_auc(rw_f + ['breadth'])

    log(f"  {lam:>6.2f} {half_life:>9.1f}  {auc_m2:>8.3f}  {auc_m4:>8.3f}  {auc_m6:>8.3f}")


# =========================================================================
# 10. Per-User Prediction Quality
# =========================================================================
best_name = max(model_results, key=lambda k: model_results[k]['auc'])
log(f"\n{'='*70}")
log(f"  PER-USER PREDICTION QUALITY ({best_name})")
log(f"{'='*70}\n")

best_prob = model_results[best_name]['y_prob']
best_pred = model_results[best_name]['y_pred']

log(f"  {'User':>6} {'AUC':>7} {'Acc':>7} {'BAcc':>7} {'n':>5} {'Base':>7}")
log("  " + "-" * 42)

user_aucs = {}
for uid in complete_users:
    mask = groups == uid
    y_u = y[mask]
    p_u = best_prob[mask]
    pred_u = best_pred[mask]
    acc_u = accuracy_score(y_u, pred_u)
    bacc_u = balanced_accuracy_score(y_u, pred_u)
    base_u = max(y_u.mean(), 1 - y_u.mean())
    try:
        auc_u = roc_auc_score(y_u, p_u)
    except ValueError:
        auc_u = np.nan
    user_aucs[uid] = auc_u
    auc_str = f"{auc_u:.3f}" if not np.isnan(auc_u) else "  N/A"
    log(f"    {uid:>4}  {auc_str:>5}  {acc_u:.3f}  {bacc_u:.3f}  {len(y_u):>4}  {base_u:.3f}")

auc_vals = [v for v in user_aucs.values() if not np.isnan(v)]
if auc_vals:
    log(f"\n  Per-user AUC: M = {np.mean(auc_vals):.3f}, "
        f"SD = {np.std(auc_vals):.3f}, "
        f"range = [{min(auc_vals):.3f}, {max(auc_vals):.3f}]")


# =========================================================================
# 11. Analysis B: Probe Task Prediction (Validation)
# =========================================================================
log(f"\n{'='*70}")
log("  ANALYSIS B: PROBE TASK PREDICTION (VALIDATION)")
log(f"{'='*70}")
log(f"\n  Unit: learner × construction (20 × 2 = 40)")
log(f"  Outcome: independent target use on post-probe task")
log(f"  Features: treatment-phase evidence profile (tasks 3–18)")
log(f"  Method: single-feature AUCs and correlations\n")

# Build treatment-phase evidence profiles and probe outcomes per construction
probe_rows = []

for uid in complete_users:
    u_turns = edf[edf['user_id'] == uid].sort_values(
        ['task_order', 'create_timestamp']).reset_index(drop=True)

    for construction, post_task_order, pre_task_order in [
        ('PP', 19, 1), ('PC', 20, 2)
    ]:
        # Treatment tasks for this construction (odd = PP, even = PC)
        if construction == 'PP':
            treat_templates = [3, 5, 7, 9, 11, 13, 15, 17]
        else:
            treat_templates = [4, 6, 8, 10, 12, 14, 16, 18]

        treat_orders = [template_order[t] for t in treat_templates]

        treat_turns = u_turns[u_turns['task_order'].isin(treat_orders)]
        post_turns = u_turns[u_turns['task_order'] == post_task_order]
        pre_turns = u_turns[u_turns['task_order'] == pre_task_order]

        if len(treat_turns) == 0 or len(post_turns) == 0:
            continue

        # Outcome: independent production on post-probe
        post_independent = ((post_turns['evidence_type'] == 'independent_sustained') |
                            (post_turns['evidence_type'] == 'independent_initiated')).any()
        # Also compute post-probe target rate (any type)
        post_any_target = post_turns['has_target'].any()

        # Pre-probe independent production
        pre_independent = False
        if len(pre_turns) > 0:
            pre_independent = ((pre_turns['evidence_type'] == 'independent_sustained') |
                               (pre_turns['evidence_type'] == 'independent_initiated')).any()

        # Treatment evidence profile
        n_treat = len(treat_turns)
        treat_counts = treat_turns['evidence_type'].value_counts()

        # Verb breadth from treatment
        treat_verbs = set()
        for _, row in treat_turns[treat_turns['has_target'] == True].iterrows():
            treat_verbs |= row['verbs']

        # Binary target rate
        treat_target_rate = treat_turns['has_target'].mean()

        # Typed rates (avoidance = reference)
        typed_rates = {}
        for etype in EVIDENCE_TYPES:
            typed_rates[etype] = treat_counts.get(etype, 0) / n_treat

        # Independent rate (combined)
        indep_rate = (typed_rates['independent_sustained'] +
                      typed_rates['independent_initiated'])

        probe_rows.append({
            'user_id': uid,
            'construction': construction,
            'y_post_independent': int(post_independent),
            'y_post_any_target': int(post_any_target),
            'y_pre_independent': int(pre_independent),
            'treat_target_rate': treat_target_rate,
            'treat_indep_sustained': typed_rates['independent_sustained'],
            'treat_indep_initiated': typed_rates['independent_initiated'],
            'treat_indep_combined': indep_rate,
            'treat_scaffolded': typed_rates['scaffolded'],
            'treat_engaged_nontarget': typed_rates['engaged_nontarget'],
            'treat_avoidance': typed_rates['avoidance'],
            'treat_breadth': len(treat_verbs),
        })

pdf = pd.DataFrame(probe_rows)

log(f"  Observations: {len(pdf)}")
log(f"  Post-probe independent production rate: "
    f"{pdf['y_post_independent'].mean()*100:.1f}%")
log(f"  Pre-probe independent production rate:  "
    f"{pdf['y_pre_independent'].mean()*100:.1f}%")
log(f"  Post > Pre: {(pdf['y_post_independent'] > pdf['y_pre_independent']).sum()} learner×construction pairs")

# Single-feature AUCs
log(f"\n  --- Single-Feature AUCs for Post-Probe Independent Production ---\n")

y_probe = pdf['y_post_independent'].values
probe_features = [
    ('treat_target_rate',        'Binary target rate'),
    ('treat_indep_combined',     'Independent rate (combined)'),
    ('treat_indep_sustained',    'Independent sustained'),
    ('treat_indep_initiated',    'Independent initiated'),
    ('treat_scaffolded',         'Scaffolded rate'),
    ('treat_engaged_nontarget',  'Engaged non-target rate'),
    ('treat_avoidance',          'Avoidance rate'),
    ('treat_breadth',            'Breadth (unique verbs)'),
]

log(f"  {'Feature':<30} {'AUC':>7} {'ρ':>7} {'p(ρ)':>7}")
log("  " + "-" * 55)

for col, label in probe_features:
    x = pdf[col].values
    try:
        auc_val = roc_auc_score(y_probe, x)
    except ValueError:
        auc_val = np.nan
    # For features expected to be negatively associated, check if AUC < 0.5
    rho, p_rho = stats.spearmanr(x, y_probe)
    sig = "***" if p_rho < 0.01 else "**" if p_rho < 0.05 else "*" if p_rho < 0.1 else ""
    # AUC is direction-sensitive: for negatively-associated features,
    # 1-AUC gives the discriminative power
    directional_auc = auc_val if rho >= 0 else 1 - auc_val
    auc_str = f"{auc_val:.3f}" if not np.isnan(auc_val) else "  N/A"
    log(f"  {label:<30} {auc_str:>7} {rho:>+6.3f}  {p_rho:.3f} {sig}")

# Head-to-head: binary vs. typed encoding
log(f"\n  --- Binary vs. Typed Encoding Head-to-Head ---\n")
auc_binary = roc_auc_score(y_probe, pdf['treat_target_rate'].values)
auc_indep = roc_auc_score(y_probe, pdf['treat_indep_combined'].values)
rho_binary, p_binary = stats.spearmanr(pdf['treat_target_rate'], y_probe)
rho_indep, p_indep = stats.spearmanr(pdf['treat_indep_combined'], y_probe)
rho_scaff, p_scaff = stats.spearmanr(pdf['treat_scaffolded'], y_probe)
rho_avoid, p_avoid = stats.spearmanr(pdf['treat_avoidance'], y_probe)
rho_breadth, p_breadth = stats.spearmanr(pdf['treat_breadth'], y_probe)

log(f"  Binary (target rate):     AUC = {auc_binary:.3f}, ρ = {rho_binary:+.3f} (p={p_binary:.3f})")
log(f"  Independent (combined):   AUC = {auc_indep:.3f}, ρ = {rho_indep:+.3f} (p={p_indep:.3f})")
log(f"  Scaffolded:               ρ = {rho_scaff:+.3f} (p={p_scaff:.3f})")
log(f"  Avoidance:                ρ = {rho_avoid:+.3f} (p={p_avoid:.3f})")
log(f"  Breadth:                  ρ = {rho_breadth:+.3f} (p={p_breadth:.3f})")

equiv = "equivalent" if abs(auc_binary - auc_indep) < 0.02 else (
    "binary better" if auc_binary > auc_indep else "typed better")
log(f"\n  Verdict: {equiv} (ΔAUC = {auc_indep - auc_binary:+.3f})")

# Per-construction breakdown
log(f"\n  --- Per-Construction Results ---\n")
for constr in ['PP', 'PC']:
    sub = pdf[pdf['construction'] == constr]
    y_sub = sub['y_post_independent'].values
    log(f"  {constr} (n={len(sub)}):")
    log(f"    Post-probe independent production: {y_sub.mean()*100:.1f}%")
    log(f"    Pre-probe independent production:  {sub['y_pre_independent'].mean()*100:.1f}%")

    for col, label in probe_features[:3]:
        rho, p_rho = stats.spearmanr(sub[col].values, y_sub)
        sig = "***" if p_rho < 0.01 else "**" if p_rho < 0.05 else "*" if p_rho < 0.1 else ""
        log(f"    {label:<28}: ρ = {rho:+.3f} (p={p_rho:.3f}) {sig}")


# =========================================================================
# 12. Summary — Mapping to Six Questions
# =========================================================================
log(f"\n{'='*70}")
log("  SUMMARY: HOW EACH QUESTION IS ANSWERED")
log(f"{'='*70}\n")

log("Q2. Independent vs. scaffolded weight")
log("     Source: Analysis A coefficients")
if 'coefs' in m4:
    c = m4['coefs']
    indep_avg = np.mean([v for k, v in c.items() if 'independent' in k])
    scaff_val = [v for k, v in c.items() if 'scaffolded' in k]
    if scaff_val:
        log(f"     M4: avg independent β = {indep_avg:+.3f}, scaffolded β = {scaff_val[0]:+.3f}")
        if scaff_val[0] != 0:
            log(f"     Independent evidence is {abs(indep_avg/scaff_val[0]):.1f}× "
                f"the weight of scaffolded for predicting future independent production")
        else:
            log(f"     Scaffolded β ≈ 0: scaffolded evidence contributes negligibly")

log(f"\nQ3. Non-target: negative or neutral?")
log("     Source: Analysis A coefficients")
if 'coefs' in m4:
    c = m4['coefs']
    eng_val = [v for k, v in c.items() if 'engaged_nontarget' in k]
    if eng_val:
        eng = eng_val[0]
        if eng < -0.1:
            log(f"     engaged_nontarget β = {eng:+.3f} → negative evidence "
                f"(worse than avoidance reference = 0)")
        elif eng > 0.1:
            log(f"     engaged_nontarget β = {eng:+.3f} → positive evidence "
                f"(better than avoidance reference = 0)")
        else:
            log(f"     engaged_nontarget β = {eng:+.3f} → approximately neutral")

log(f"\nQ4. Breadth contribution")
log("     Source: Analysis A (M5/M6 vs M3/M4) and Analysis B (breadth as single predictor)")
log(f"     Task-level ΔAUC for breadth: {m5['auc']-m3['auc']:+.4f} (cum.), "
    f"{m6['auc']-m4['auc']:+.4f} (rec.)")
log(f"     Probe-level: breadth ρ = {rho_breadth:+.3f} (p={p_breadth:.3f})")

log(f"\nQ6. Probe prediction")
log("     Source: Analysis B directly")
log(f"     Binary encoding AUC = {auc_binary:.3f}")
log(f"     Independent rate AUC = {auc_indep:.3f}")
log(f"     Encoding comparison: {equiv}")

log(f"\nQ1. Realization → schema")
log("     Partially via breadth; fully needs different task design")
log(f"     Breadth tracks verb diversity within construction type")

log(f"\nQ5. Cross-context realization")
log("     Acknowledged as future work — task structure constrains verb choice")


# =========================================================================
# 13. Figures
# =========================================================================
log(f"\n{'='*70}")
log("  GENERATING FIGURES")
log(f"{'='*70}")

# --- Figure 1: Model Comparison ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Task-Level Prediction: Independent Production per Task',
             fontsize=14, fontweight='bold', y=1.03)

# Panel A: AUC comparison
ax = axes[0]
model_labels = ['M0\nIntercept', 'M1\nBin.\nCum.', 'M2\nBin.\nRec.',
                'M3\nTyped\nCum.', 'M4\nTyped\nRec.',
                'M5\nCum.+\nBreadth', 'M6\nRec.+\nBreadth']
aucs = [model_results[n]['auc'] for n in names]
colors = ['#95a5a6', '#3498db', '#2980b9', '#e67e22', '#d35400',
          '#8e44ad', '#6c3483']
bars = ax.bar(range(7), aucs, color=colors, width=0.65, edgecolor='white',
              linewidth=1.2)
for bar, auc_val in zip(bars, aucs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f'{auc_val:.3f}', ha='center', va='bottom', fontsize=9,
            fontweight='bold')
ax.set_xticks(range(7))
ax.set_xticklabels(model_labels, fontsize=8)
ax.set_ylabel('AUC-ROC')
ax.set_title('A. Model Comparison (LOUO-CV)')
ax.set_ylim(0.45, max(aucs) + 0.05)
ax.axhline(0.5, color='grey', linestyle=':', alpha=0.5, linewidth=0.8)

# Panel B: Coefficient Plot (M4)
ax = axes[1]
if 'coefs' in m4:
    m4_coefs = m4['coefs']
    coef_labels = []
    coef_values = []
    for feat, coef in sorted(m4_coefs.items(), key=lambda x: x[1]):
        coef_labels.append(feat.replace('E_rw_', '').replace('_', '\n'))
        coef_values.append(coef)
    coef_labels.append('avoidance\n(ref.)')
    coef_values.append(0.0)

    bar_colors = ['#27ae60' if v > 0 else '#e74c3c' if v < 0 else '#95a5a6'
                  for v in coef_values]
    ax.barh(range(len(coef_values)), coef_values, color=bar_colors, height=0.6,
            edgecolor='white', linewidth=1.2)
    ax.set_yticks(range(len(coef_labels)))
    ax.set_yticklabels(coef_labels, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('β (log-odds, relative to avoidance)')
    ax.set_title('B. Evidence Hierarchy (M4)')

# Panel C: Calibration Plot
ax = axes[2]
n_bins = 10
bin_edges = np.linspace(0, 1, n_bins + 1)
cal_prob = model_results[best_name]['y_prob']

cal_centers = []
cal_actual = []
cal_counts = []
for i in range(n_bins):
    mask = (cal_prob >= bin_edges[i]) & (cal_prob < bin_edges[i + 1])
    if mask.sum() > 0:
        cal_centers.append((bin_edges[i] + bin_edges[i + 1]) / 2)
        cal_actual.append(y[mask].mean())
        cal_counts.append(mask.sum())

ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Perfect calibration')
ax.scatter(cal_centers, cal_actual,
           s=[max(25, c / 2) for c in cal_counts],
           color='#d35400', edgecolor='white', zorder=3, linewidth=1)
ax.plot(cal_centers, cal_actual, '-', color='#d35400', linewidth=1.5,
        alpha=0.7)
ax.set_xlabel('Predicted P(independent production)')
ax.set_ylabel('Observed independent production rate')
ax.set_title(f'C. Calibration ({best_name.split(":")[0]})')
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'task_fig1_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
log("  Saved: task_fig1_model_comparison.png")


# --- Figure 2: Per-User AUC ---
fig, ax = plt.subplots(figsize=(8, 6))
auc_series = pd.Series(user_aucs).dropna().sort_values()
bar_colors = ['#d35400' if v > 0.5 else '#e74c3c' for v in auc_series.values]
ax.barh(range(len(auc_series)), auc_series.values, color=bar_colors,
        height=0.7, edgecolor='white', linewidth=1)
ax.set_yticks(range(len(auc_series)))
ax.set_yticklabels([f'Learner {uid}' for uid in auc_series.index], fontsize=9)
ax.axvline(0.5, color='black', linestyle='--', linewidth=1, alpha=0.5,
           label='Chance (0.5)')
if auc_vals:
    ax.axvline(np.mean(auc_vals), color='#d35400', linestyle='-', linewidth=2,
               alpha=0.7, label=f'Mean = {np.mean(auc_vals):.3f}')
ax.set_xlabel(f'AUC-ROC ({best_name})')
ax.set_title('Per-User Task-Level Prediction Quality')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'task_fig2_per_user_auc.png', dpi=150, bbox_inches='tight')
plt.close()
log("  Saved: task_fig2_per_user_auc.png")


# --- Figure 3: Probe Validation ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Analysis B: Probe Task Validation',
             fontsize=14, fontweight='bold', y=1.03)

# Panel A: Feature AUCs
ax = axes[0]
feat_labels = []
feat_aucs = []
for col, label in probe_features:
    x = pdf[col].values
    try:
        a = roc_auc_score(y_probe, x)
    except ValueError:
        continue
    rho_dir, _ = stats.spearmanr(x, y_probe)
    dir_auc = a if rho_dir >= 0 else 1 - a
    feat_labels.append(label.replace(' rate', '').replace(' (unique verbs)', ''))
    feat_aucs.append(dir_auc)

sorted_idx = np.argsort(feat_aucs)
feat_labels = [feat_labels[i] for i in sorted_idx]
feat_aucs = [feat_aucs[i] for i in sorted_idx]
bar_colors = ['#27ae60' if a > 0.5 else '#e74c3c' for a in feat_aucs]
ax.barh(range(len(feat_aucs)), feat_aucs, color=bar_colors, height=0.6,
        edgecolor='white', linewidth=1.2)
ax.set_yticks(range(len(feat_labels)))
ax.set_yticklabels(feat_labels, fontsize=9)
ax.axvline(0.5, color='black', linestyle='--', alpha=0.5)
ax.set_xlabel('Directional AUC')
ax.set_title('A. Single-Feature Predictive Power')
ax.set_xlim(0.3, 1.0)

# Panel B: Binary vs Typed scatter
ax = axes[1]
for constr, marker, color in [('PP', 'o', '#e67e22'), ('PC', 's', '#2980b9')]:
    sub = pdf[pdf['construction'] == constr]
    pos = sub[sub['y_post_independent'] == 1]
    neg = sub[sub['y_post_independent'] == 0]
    ax.scatter(pos['treat_target_rate'], pos['treat_indep_combined'],
               marker=marker, color=color, s=80, edgecolor='white',
               zorder=3, label=f'{constr} indep.')
    ax.scatter(neg['treat_target_rate'], neg['treat_indep_combined'],
               marker=marker, color=color, s=80, edgecolor='white',
               zorder=3, alpha=0.3, label=f'{constr} no indep.')
ax.set_xlabel('Binary target rate (treatment)')
ax.set_ylabel('Independent production rate (treatment)')
ax.set_title('B. Binary vs. Typed Encoding')
ax.legend(fontsize=7, ncol=2)

# Panel C: Breadth vs outcome
ax = axes[2]
for constr, marker, color in [('PP', 'o', '#e67e22'), ('PC', 's', '#2980b9')]:
    sub = pdf[pdf['construction'] == constr]
    pos = sub[sub['y_post_independent'] == 1]
    neg = sub[sub['y_post_independent'] == 0]
    ax.scatter(pos['treat_breadth'], [1.05 + np.random.uniform(-0.05, 0.05)
               for _ in range(len(pos))],
               marker=marker, color=color, s=60, edgecolor='white', zorder=3,
               label=f'{constr} indep.')
    ax.scatter(neg['treat_breadth'], [0.0 + np.random.uniform(-0.05, 0.05)
               for _ in range(len(neg))],
               marker=marker, color=color, s=60, edgecolor='white', zorder=3,
               alpha=0.4, label=f'{constr} no indep.')
ax.set_xlabel('Treatment breadth (unique verb forms)')
ax.set_ylabel('Post-probe independent production')
ax.set_yticks([0, 1])
ax.set_yticklabels(['No', 'Yes'])
ax.set_title('C. Breadth vs. Probe Outcome')
ax.legend(fontsize=7, ncol=2)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'task_fig3_probe_validation.png', dpi=150, bbox_inches='tight')
plt.close()
log("  Saved: task_fig3_probe_validation.png")


# =========================================================================
# Save
# =========================================================================
with open(OUTPUT_DIR / 'task_level_prediction_results.txt', 'w') as f:
    f.write('\n'.join(results_text))
log(f"\n  Results saved to: outputs/task_level_prediction_results.txt")

tdf.to_csv(OUTPUT_DIR / 'task_level_prediction_data.csv', index=False)
log("  Dataset saved to: outputs/task_level_prediction_data.csv")

pdf.to_csv(OUTPUT_DIR / 'probe_validation_data.csv', index=False)
log("  Probe data saved to: outputs/probe_validation_data.csv")

log(f"\n{'='*70}")
log("  DONE")
log(f"{'='*70}")
