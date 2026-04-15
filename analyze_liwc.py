"""
LIWC Analysis: Music vs No-Music in Pair Programming
=====================================================
Runs paired t-tests on key LIWC categories, computes effect sizes,
and produces publication-ready plots.

Usage:
    source venv/bin/activate
    python3 analyze_liwc.py
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
import os

warnings.filterwarnings('ignore')

LIWC_FILE = "liwc_ready/LIWC-22 Results - all_utterances_for_liwc - LIWC Analysis.csv"
OUTPUT_DIR = "analysis_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# LIWC categories of interest, grouped by theme
CATEGORIES = {
    "Affect & Emotion": ["Tone", "emo_pos", "emo_neg", "emo_anx", "emo_anger", "emo_sad"],
    "Cognition":        ["cogproc", "insight", "cause", "discrep", "tentat", "certitude"],
    "Social":           ["Social", "comm", "prosocial", "conflict"],
    "Style Dimensions": ["Analytic", "Clout", "Authentic"],
    "Drives":           ["affiliation", "achieve", "power"],
}
ALL_CATS = [c for cats in CATEGORIES.values() for c in cats]


def cohens_d(a, b):
    """Paired Cohen's d."""
    diff = a - b
    return diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0


def load_and_aggregate(path):
    df = pd.read_csv(path)

    # Drop any non-participant speakers (e.g. 'Manakn' in Pair4)
    df = df[df['speaker'].isin(['P1', 'P2'])].copy()

    # Aggregate: mean LIWC scores per participant per condition
    agg = (df.groupby(['pair_id', 'speaker', 'condition'])[ALL_CATS]
             .mean()
             .reset_index())
    return df, agg


def paired_tests(agg):
    """
    Paired t-test: for each pair+speaker, compare music vs no_music.
    Returns a DataFrame with t, p, Cohen's d, and significance stars.
    """
    music    = agg[agg['condition'] == 'music'].set_index(['pair_id', 'speaker'])
    no_music = agg[agg['condition'] == 'no_music'].set_index(['pair_id', 'speaker'])

    # Keep only participants present in both conditions
    common = music.index.intersection(no_music.index)
    music    = music.loc[common]
    no_music = no_music.loc[common]

    rows = []
    for cat in ALL_CATS:
        t, p = stats.ttest_rel(music[cat], no_music[cat])
        d = cohens_d(music[cat], no_music[cat])
        stars = ('***' if p < .001 else '**' if p < .01 else '*' if p < .05
                 else '†' if p < .10 else '')
        rows.append({
            'category': cat,
            'music_mean': music[cat].mean(),
            'no_music_mean': no_music[cat].mean(),
            'diff': music[cat].mean() - no_music[cat].mean(),
            't': t,
            'p': p,
            'd': d,
            'sig': stars,
            'n': len(common),
        })

    return pd.DataFrame(rows)


def print_results(results):
    print(f"\n{'='*70}")
    print("PAIRED T-TEST RESULTS: Music vs No-Music")
    print(f"(n = {results['n'].iloc[0]} participant×condition pairs)")
    print(f"{'='*70}")
    print(f"{'Category':<18} {'Music':>8} {'NoMusic':>8} {'Diff':>7} "
          f"{'t':>6} {'p':>7} {'d':>6}  Sig")
    print('-'*70)

    for group, cats in CATEGORIES.items():
        print(f"\n  {group}")
        sub = results[results['category'].isin(cats)]
        for _, r in sub.iterrows():
            print(f"  {r['category']:<16} {r['music_mean']:>8.2f} "
                  f"{r['no_music_mean']:>8.2f} {r['diff']:>+7.2f} "
                  f"{r['t']:>6.2f} {r['p']:>7.4f} {r['d']:>+6.3f}  {r['sig']}")

    print(f"\n  Significance: *** p<.001  ** p<.01  * p<.05  † p<.10")


def plot_effect_sizes(results):
    """Forest plot of Cohen's d for all categories."""
    fig, ax = plt.subplots(figsize=(8, 9))

    y_pos = list(range(len(results)))[::-1]
    colors = ['#e74c3c' if p < .05 else '#3498db' if p < .10 else '#bdc3c7'
              for p in results['p']]

    ax.barh(y_pos, results['d'], color=colors, height=0.6, edgecolor='white')
    ax.axvline(0, color='black', linewidth=0.8)
    ax.axvline(0.2,  color='gray', linewidth=0.5, linestyle='--', alpha=0.5)
    ax.axvline(-0.2, color='gray', linewidth=0.5, linestyle='--', alpha=0.5)
    ax.axvline(0.5,  color='gray', linewidth=0.5, linestyle=':',  alpha=0.5)
    ax.axvline(-0.5, color='gray', linewidth=0.5, linestyle=':',  alpha=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['category']} {r['sig']}"
                        for _, r in results.iterrows()], fontsize=9)
    ax.set_xlabel("Cohen's d  (positive = higher with music)", fontsize=10)
    ax.set_title("Effect of Music on LIWC Language Dimensions\n"
                 "(paired, per participant across conditions)", fontsize=11)

    red_patch   = mpatches.Patch(color='#e74c3c', label='p < .05')
    blue_patch  = mpatches.Patch(color='#3498db', label='p < .10')
    gray_patch  = mpatches.Patch(color='#bdc3c7', label='n.s.')
    ax.legend(handles=[red_patch, blue_patch, gray_patch],
              loc='lower right', fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'effect_sizes.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nSaved: {path}")


def plot_condition_means(agg):
    """Bar charts for key categories, music vs no-music."""
    key_cats = ['Tone', 'emo_pos', 'emo_neg', 'cogproc', 'tentat',
                'Analytic', 'Clout', 'Authentic', 'Social', 'comm']

    music_vals    = agg[agg['condition'] == 'music'][key_cats].mean()
    no_music_vals = agg[agg['condition'] == 'no_music'][key_cats].mean()
    music_se      = agg[agg['condition'] == 'music'][key_cats].sem()
    no_music_se   = agg[agg['condition'] == 'no_music'][key_cats].sem()

    x = np.arange(len(key_cats))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width/2, music_vals,    width, yerr=music_se,    label='Music',
           color='#2ecc71', capsize=4, error_kw={'linewidth':1})
    ax.bar(x + width/2, no_music_vals, width, yerr=no_music_se, label='No Music',
           color='#95a5a6', capsize=4, error_kw={'linewidth':1})

    ax.set_xticks(x)
    ax.set_xticklabels(key_cats, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('Mean LIWC Score (± SE)', fontsize=10)
    ax.set_title('Key LIWC Categories: Music vs No-Music\n'
                 '(aggregated per participant per condition)', fontsize=11)
    ax.legend()
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, 'condition_means.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_by_role(df):
    """Compare music vs no-music within Driver and Navigator roles."""
    has_role = df[df['role'].notna() & (df['role'].str.strip() != '')].copy()
    has_role['role'] = has_role['role'].str.strip()
    cats = ['Tone', 'cogproc', 'Clout', 'Social', 'tentat']

    fig, axes = plt.subplots(1, len(cats), figsize=(14, 4), sharey=False)

    for ax, cat in zip(axes, cats):
        for color, role in zip(['#e67e22', '#9b59b6'], ['Driver', 'Navigator']):
            sub = has_role[has_role['role'] == role]
            means = sub.groupby('condition')[cat].mean()
            sems  = sub.groupby('condition')[cat].sem()
            ax.bar([0 if role == 'Driver' else 1],
                   [means.get('music', 0)],
                   width=0.35, color=color, alpha=0.9, label=f'{role} Music')
            ax.bar([0.4 if role == 'Driver' else 1.4],
                   [means.get('no_music', 0)],
                   width=0.35, color=color, alpha=0.4, label=f'{role} No Music')
        ax.set_title(cat, fontsize=9)
        ax.set_xticks([0.2, 1.2])
        ax.set_xticklabels(['Driver', 'Navigator'], fontsize=8)

    handles = [
        mpatches.Patch(color='#e67e22', alpha=0.9, label='Driver, Music'),
        mpatches.Patch(color='#e67e22', alpha=0.4, label='Driver, No Music'),
        mpatches.Patch(color='#9b59b6', alpha=0.9, label='Navigator, Music'),
        mpatches.Patch(color='#9b59b6', alpha=0.4, label='Navigator, No Music'),
    ]
    fig.legend(handles=handles, loc='upper right', fontsize=7, ncol=2)
    fig.suptitle('LIWC Scores by Role and Condition', fontsize=11)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, 'by_role.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_temporal(df):
    """Tone and cogproc across early/mid/late phases, per condition."""
    cats = ['Tone', 'cogproc', 'tentat', 'Social']
    phase_order = ['early', 'mid', 'late']

    fig, axes = plt.subplots(1, len(cats), figsize=(14, 4))

    for ax, cat in zip(axes, cats):
        for color, cond in zip(['#2ecc71', '#95a5a6'], ['music', 'no_music']):
            sub = df[df['condition'] == cond]
            means = sub.groupby('phase')[cat].mean().reindex(phase_order)
            sems  = sub.groupby('phase')[cat].sem().reindex(phase_order)
            ax.errorbar(phase_order, means, yerr=sems,
                        color=color, marker='o', label=cond.replace('_', ' '),
                        capsize=4, linewidth=2)
        ax.set_title(cat, fontsize=9)
        ax.set_xlabel('Phase', fontsize=8)

    axes[0].set_ylabel('Mean LIWC Score', fontsize=9)
    axes[-1].legend(fontsize=8)
    fig.suptitle('Temporal Trajectory: LIWC Scores Across Session Phases', fontsize=11)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, 'temporal.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def save_results_csv(results):
    path = os.path.join(OUTPUT_DIR, 'paired_ttests.csv')
    results.to_csv(path, index=False, float_format='%.4f')
    print(f"Saved: {path}")


ROLE_CATS = ['affiliation', 'Social', 'insight']


def paired_tests_by_role(df):
    """
    For each role (Driver, Navigator), aggregate LIWC scores per
    participant×condition, then run paired t-tests for ROLE_CATS.
    Only uses role-coded utterances.
    """
    role_df = df[df['role'].notna() & (df['role'].str.strip() != '')].copy()
    role_df['role'] = role_df['role'].str.strip()

    rows = []
    for role in ['Driver', 'Navigator']:
        sub = role_df[role_df['role'] == role]
        agg = (sub.groupby(['pair_id', 'speaker', 'condition'])[ROLE_CATS]
                  .mean()
                  .reset_index())

        music    = agg[agg['condition'] == 'music'].set_index(['pair_id', 'speaker'])
        no_music = agg[agg['condition'] == 'no_music'].set_index(['pair_id', 'speaker'])
        common   = music.index.intersection(no_music.index)
        music, no_music = music.loc[common], no_music.loc[common]

        for cat in ROLE_CATS:
            if len(common) < 2:
                continue
            t, p = stats.ttest_rel(music[cat], no_music[cat])
            d = cohens_d(music[cat], no_music[cat])
            stars = ('***' if p < .001 else '**' if p < .01 else '*' if p < .05
                     else '†' if p < .10 else '')
            rows.append({
                'role': role,
                'category': cat,
                'music_mean': music[cat].mean(),
                'no_music_mean': no_music[cat].mean(),
                'diff': music[cat].mean() - no_music[cat].mean(),
                't': t, 'p': p, 'd': d, 'sig': stars,
                'n': len(common),
            })

    return pd.DataFrame(rows)


def print_role_results(role_results):
    print(f"\n{'='*70}")
    print("ROLE-STRATIFIED ANALYSIS: Music vs No-Music")
    print("(role-coded utterances only, aggregated per participant per condition)")
    print(f"{'='*70}")

    for role in ['Driver', 'Navigator']:
        sub = role_results[role_results['role'] == role]
        n = sub['n'].iloc[0] if len(sub) else 0
        print(f"\n  {role}  (n={n} participant×condition pairs)")
        print(f"  {'Category':<14} {'Music':>8} {'NoMusic':>8} {'Diff':>7} "
              f"{'t':>6} {'p':>7} {'d':>6}  Sig")
        print(f"  {'-'*62}")
        for _, r in sub.iterrows():
            print(f"  {r['category']:<14} {r['music_mean']:>8.2f} "
                  f"{r['no_music_mean']:>8.2f} {r['diff']:>+7.2f} "
                  f"{r['t']:>6.2f} {r['p']:>7.4f} {r['d']:>+6.3f}  {r['sig']}")

    print(f"\n  Significance: *** p<.001  ** p<.01  * p<.05  † p<.10")


def plot_role_comparison(role_results):
    """
    For each of the 3 categories, side-by-side bars: Driver vs Navigator,
    music vs no-music. Error bars from the role-coded utterance distributions.
    """
    fig, axes = plt.subplots(1, len(ROLE_CATS), figsize=(12, 5), sharey=False)

    role_colors = {'Driver': '#e67e22', 'Navigator': '#9b59b6'}
    x = np.array([0, 1])
    width = 0.35

    for ax, cat in zip(axes, ROLE_CATS):
        for i, role in enumerate(['Driver', 'Navigator']):
            r = role_results[(role_results['role'] == role) &
                             (role_results['category'] == cat)].iloc[0]
            offset = (i - 0.5) * width * 2.2
            ax.bar(x[0] + offset, r['music_mean'],    width=width,
                   color=role_colors[role], alpha=1.0,
                   label=role if cat == ROLE_CATS[0] else '')
            ax.bar(x[1] + offset, r['no_music_mean'], width=width,
                   color=role_colors[role], alpha=0.45)
            # annotate significance
            sig_label = r['sig'] if r['sig'] else 'n.s.'
            ax.text(x[0] + offset,
                    max(r['music_mean'], r['no_music_mean']) * 1.06,
                    sig_label, ha='center', fontsize=9,
                    color=role_colors[role])

        ax.set_title(cat, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(['Music', 'No Music'], fontsize=9)
        ax.set_ylabel('Mean LIWC %' if cat == ROLE_CATS[0] else '')

    handles = [mpatches.Patch(color=c, label=r)
               for r, c in role_colors.items()]
    fig.legend(handles=handles, loc='upper right', fontsize=9)
    fig.suptitle('Music vs No-Music by Role\n'
                 '(role-coded utterances only; significance within each role)',
                 fontsize=11)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'role_stratified.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def main():
    print(f"Loading: {LIWC_FILE}")
    df, agg = load_and_aggregate(LIWC_FILE)
    print(f"  {len(df)} utterances | {agg['pair_id'].nunique()} pairs | "
          f"{len(agg)} participant×condition units")

    results = paired_tests(agg)
    print_results(results)
    save_results_csv(results)

    # Role-stratified analysis
    role_results = paired_tests_by_role(df)
    print_role_results(role_results)
    role_results.to_csv(os.path.join(OUTPUT_DIR, 'role_stratified_ttests.csv'),
                        index=False, float_format='%.4f')

    try:
        import matplotlib
        plot_effect_sizes(results)
        plot_condition_means(agg)
        plot_by_role(df)
        plot_temporal(df)
        plot_role_comparison(role_results)
        print(f"\nAll plots saved to {OUTPUT_DIR}/")
    except ImportError:
        print("\nNote: install matplotlib to generate plots  (pip install matplotlib)")


if __name__ == '__main__':
    main()
