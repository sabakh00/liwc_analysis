"""
2×3 Repeated Measures ANOVA: Condition (music/no_music) × Phase (early/mid/late)

Runs on:
  1. LSM scores          — subject = pair (n=10)
  2. LIWC: affiliation   — subject = participant (n=20)
  3. LIWC: Social        — subject = participant (n=20)

The key test is the condition×phase interaction.
Main effects are reported but are secondary.

Usage:
    source venv/bin/activate
    python3 run_anova.py
"""

import pandas as pd
import numpy as np
import pingouin as pg
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, warnings

warnings.filterwarnings('ignore')

LIWC_FILE   = "liwc_ready/LIWC-22 Results - all_utterances_for_liwc - LIWC Analysis.csv"
LSM_FILE    = "analysis_output/lsm_temporal.csv"
OUTPUT_DIR  = "analysis_output"
PHASE_ORDER = ['early', 'mid', 'late']
LIWC_CATS   = ['affiliation', 'Social']


# ── helpers ────────────────────────────────────────────────────────────────

def stars(p):
    if p < .001: return '***'
    if p < .01:  return '**'
    if p < .05:  return '*'
    if p < .10:  return '†'
    return 'n.s.'


def print_anova(label, aov):
    print(f"\n  {label}")
    print(f"  {'Source':<22} {'F':>7} {'df1':>4} {'df2':>6} {'p':>8}  {'ηp²':>6}  Sig")
    print(f"  {'-'*62}")
    for _, r in aov.iterrows():
        source = r['Source']
        if source == 'Error': continue
        F    = r.get('F', np.nan)
        ddof1 = r.get('ddof1', np.nan)
        ddof2 = r.get('ddof2', np.nan)
        p    = r.get('p_unc', np.nan)
        eta  = r.get('ng2', np.nan)
        sig  = stars(p) if not np.isnan(p) else ''
        print(f"  {source:<22} {F:>7.3f} {ddof1:>4.0f} {ddof2:>6.1f} "
              f"{p:>8.4f}  {eta:>6.3f}  {sig}")


def check_balance(df, subject_col, within_cols, label):
    """Warn if any subject is missing a condition×phase combination."""
    expected = pd.MultiIndex.from_product(
        [df[c].unique() for c in within_cols], names=within_cols)
    missing = []
    for subj in df[subject_col].unique():
        sub = df[df[subject_col] == subj].set_index(within_cols).index
        absent = expected.difference(sub)
        if len(absent):
            missing.append((subj, list(absent)))
    if missing:
        print(f"  WARNING ({label}): missing cells for {len(missing)} subjects:")
        for s, cells in missing:
            print(f"    {s}: {cells}")
        return False
    return True


# ── LSM ANOVA ──────────────────────────────────────────────────────────────

def run_lsm_anova():
    lsm = pd.read_csv(LSM_FILE)
    lsm['phase'] = pd.Categorical(lsm['phase'], categories=PHASE_ORDER, ordered=True)

    print(f"\n{'='*65}")
    print("LSM: 2×3 REPEATED MEASURES ANOVA")
    print(f"  Subject = pair (n={lsm['pair_id'].nunique()})")
    print(f"  Within  = condition × phase")
    print(f"{'='*65}")

    check_balance(lsm, 'pair_id', ['condition', 'phase'], 'LSM')

    aov = pg.rm_anova(data=lsm, dv='lsm',
                      within=['condition', 'phase'],
                      subject='pair_id',
                      detailed=True)
    print_anova("LSM score", aov)
    aov.to_csv(os.path.join(OUTPUT_DIR, 'anova_lsm.csv'), index=False)

    return lsm, aov


# ── LIWC ANOVA ─────────────────────────────────────────────────────────────

def run_liwc_anova():
    df = pd.read_csv(LIWC_FILE)
    df = df[df['speaker'].isin(['P1', 'P2'])].copy()
    df['subject'] = df['pair_id'] + '_' + df['speaker']
    df['phase'] = pd.Categorical(df['phase'], categories=PHASE_ORDER, ordered=True)

    # Aggregate to one score per subject×condition×phase
    agg = (df.groupby(['subject', 'condition', 'phase'])[LIWC_CATS]
             .mean()
             .reset_index())

    print(f"\n{'='*65}")
    print("LIWC: 2×3 REPEATED MEASURES ANOVA")
    print(f"  Subject = participant (n={agg['subject'].nunique()})")
    print(f"  Within  = condition × phase")
    print(f"{'='*65}")

    results = {}
    for cat in LIWC_CATS:
        sub = agg[['subject', 'condition', 'phase', cat]].dropna()
        balanced = check_balance(sub, 'subject', ['condition', 'phase'], cat)
        if not balanced:
            # drop subjects with missing cells
            counts = sub.groupby('subject').size()
            full   = counts[counts == 6].index
            sub    = sub[sub['subject'].isin(full)]
            print(f"  Dropped to n={sub['subject'].nunique()} complete subjects for {cat}")

        aov = pg.rm_anova(data=sub, dv=cat,
                          within=['condition', 'phase'],
                          subject='subject',
                          detailed=True)
        print_anova(cat, aov)
        aov.to_csv(os.path.join(OUTPUT_DIR, f'anova_{cat}.csv'), index=False)
        results[cat] = (sub, aov)

    return results


# ── plots ──────────────────────────────────────────────────────────────────

def plot_interaction(data, dv, subject_col, title, filename,
                     ylim=None, ylabel=None):
    """
    Interaction plot: phase on x-axis, separate lines for each condition.
    Individual subject trajectories in the background.
    """
    colors = {'music': '#2ecc71', 'no_music': '#95a5a6'}

    fig, ax = plt.subplots(figsize=(6, 4))

    # individual lines
    for subj in data[subject_col].unique():
        for cond in ['music', 'no_music']:
            sub = (data[(data[subject_col] == subj) & (data['condition'] == cond)]
                   .set_index('phase')[dv]
                   .reindex(PHASE_ORDER))
            ax.plot(PHASE_ORDER, sub, color=colors[cond],
                    alpha=0.15, linewidth=1)

    # group means ± SE
    for cond in ['music', 'no_music']:
        sub  = data[data['condition'] == cond]
        means = sub.groupby('phase')[dv].mean().reindex(PHASE_ORDER)
        sems  = sub.groupby('phase')[dv].sem().reindex(PHASE_ORDER)
        ax.errorbar(PHASE_ORDER, means, yerr=sems,
                    color=colors[cond], linewidth=2.5, marker='o',
                    markersize=7, capsize=5,
                    label=cond.replace('_', ' ').title())

    ax.set_xlabel('Session Phase', fontsize=10)
    ax.set_ylabel(ylabel or dv, fontsize=10)
    ax.set_title(title, fontsize=11)
    if ylim: ax.set_ylim(ylim)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_summary_interactions(lsm_data, liwc_results):
    """3-panel figure: LSM + affiliation + Social."""
    fig = plt.figure(figsize=(14, 4))
    gs  = gridspec.GridSpec(1, 3, figure=fig)
    colors = {'music': '#2ecc71', 'no_music': '#95a5a6'}

    datasets = [
        (lsm_data,               'lsm',         'pair_id', 'LSM Score',         (0.5, 1.0)),
        (liwc_results['affiliation'][0], 'affiliation', 'subject',  'Affiliation (%)',    None),
        (liwc_results['Social'][0],      'Social',      'subject',  'Social Language (%)', None),
    ]

    for i, (data, dv, subj_col, ylabel, ylim) in enumerate(datasets):
        ax = fig.add_subplot(gs[i])
        for cond in ['music', 'no_music']:
            sub   = data[data['condition'] == cond]
            means = sub.groupby('phase')[dv].mean().reindex(PHASE_ORDER)
            sems  = sub.groupby('phase')[dv].sem().reindex(PHASE_ORDER)
            ax.errorbar(PHASE_ORDER, means, yerr=sems,
                        color=colors[cond], linewidth=2.5, marker='o',
                        markersize=7, capsize=5,
                        label=cond.replace('_', ' ').title())
        ax.set_title(ylabel, fontsize=10)
        ax.set_xlabel('Phase', fontsize=9)
        if ylim: ax.set_ylim(ylim)
        if i == 0: ax.set_ylabel('Score', fontsize=9)
        if i == 2: ax.legend(fontsize=8)

    fig.suptitle('Condition × Phase Interactions\n'
                 '(mean ± SE; green = music, grey = no music)', fontsize=11)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'interaction_summary.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


# ── main ───────────────────────────────────────────────────────────────────

def main():
    lsm_data, lsm_aov = run_lsm_anova()
    liwc_results       = run_liwc_anova()

    print(f"\n{'='*65}")
    print("INTERACTION SUMMARY")
    print(f"{'='*65}")
    print(f"  {'Outcome':<18} {'F(2,18)':>10}  {'p':>8}  {'ηp²':>6}  Sig")
    print(f"  {'-'*50}")
    all_aovs = [('LSM', lsm_aov)] + [(cat, res[1]) for cat, res in liwc_results.items()]
    for label, aov in all_aovs:
        row = aov[aov['Source'].str.contains('condition.*phase|phase.*condition',
                                              case=False, regex=True)]
        if row.empty:
            row = aov[aov['Source'] == 'condition * phase']
        if row.empty:
            print(f"  {label:<18}  (interaction row not found)")
            continue
        r = row.iloc[0]
        F   = r.get('F', np.nan)
        df1 = r.get('ddof1', np.nan)
        df2 = r.get('ddof2', np.nan)
        p   = r.get('p_unc', np.nan)
        eta = r.get('ng2', np.nan)
        print(f"  {label:<18} F({df1:.0f},{df2:.1f})={F:>6.3f}  "
              f"p={p:.4f}  ηp²={eta:.3f}  {stars(p)}")

    # individual interaction plots
    plot_interaction(lsm_data, 'lsm', 'pair_id',
                     'LSM: Condition × Phase', 'anova_lsm_interaction.png',
                     ylim=(0.5, 1.0), ylabel='LSM Score')
    for cat in LIWC_CATS:
        sub_data, _ = liwc_results[cat]
        plot_interaction(sub_data, cat, 'subject',
                         f'{cat}: Condition × Phase',
                         f'anova_{cat}_interaction.png',
                         ylabel=f'{cat} (%)')

    plot_summary_interactions(lsm_data, liwc_results)

    print(f"\nAll outputs in {OUTPUT_DIR}/")


if __name__ == '__main__':
    main()
