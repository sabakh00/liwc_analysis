"""
LSM Analysis: Music vs No-Music in Pair Programming
=====================================================
Computes pairwise Linguistic Style Matching (LSM) for each pair×condition
using the LIWC-22 CLI via pyliwc, then runs a paired t-test comparing
LSM scores between music and no-music conditions.

Also runs temporal LSM (early/mid/late) to check for convergence over time.

Usage:
    source venv/bin/activate
    python3 run_lsm.py
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import subprocess
import tempfile
import os

LIWC_FILE  = "liwc_ready/LIWC-22 Results - all_utterances_for_liwc - LIWC Analysis.csv"
LIWC_CLI   = "/Applications/LIWC-22.app/Contents/MacOS/LIWC-22-cli"
OUTPUT_DIR = "analysis_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def cohens_d(a, b):
    diff = a - b
    return diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0


def load_data(path):
    df = pd.read_csv(path)
    df = df[df['speaker'].isin(['P1', 'P2'])].copy()
    df['text'] = df['text'].fillna('').astype(str)
    return df


def build_lsm_input(df, group_cols):
    """
    Concatenate utterances per group×speaker, return DataFrame with
    GroupID, PersonID, Text — the format analyze_lsm expects.
    """
    df = df.copy()
    df['GroupID'] = df[group_cols].apply(
        lambda r: '|'.join(r.astype(str)), axis=1)
    rows = (df.groupby(['GroupID', 'speaker'])['text']
              .apply(lambda x: ' '.join(x))
              .reset_index()
              .rename(columns={'speaker': 'PersonID', 'text': 'Text'}))
    return rows[['GroupID', 'PersonID', 'Text']]


def run_lsm(lsm_input, label):
    """Call LIWC-22 CLI directly, return group-level pairwise LSM DataFrame."""
    print(f"  Running LIWC CLI for {label} ({lsm_input['GroupID'].nunique()} groups)...")
    with tempfile.TemporaryDirectory() as tmpdir:
        input_csv = os.path.join(tmpdir, 'input.csv')
        out_dir   = os.path.join(tmpdir, 'out')
        os.makedirs(out_dir)
        lsm_input.to_csv(input_csv, index=False)

        cmd = [
            LIWC_CLI, '--mode', 'lsm',
            '--input', input_csv,
            '--output', out_dir,
            '--output-format', 'csv',
            '--calculate-lsm', '2',   # group only
            '--group-column',  '1',   # GroupID
            '--person-column', '2',   # PersonID
            '--text-column',   '3',   # Text
            '--output-type',   '2',   # pairwise
            '--omit-speakers-word-count', '10',
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print("LIWC CLI error:", result.stderr)
            return None

        out_file = os.path.join(out_dir, 'LSM-Group-Pairwise.csv')
        if not os.path.exists(out_file):
            print("No output file produced. STDOUT:", result.stdout)
            return None
        return pd.read_csv(out_file)


def parse_group_lsm(group_df, group_cols):
    """
    Split GroupID back into original columns, keep the LSM score.
    LIWC output column for group LSM is typically 'LSM'.
    """
    lsm_col = [c for c in group_df.columns if 'lsm' in c.lower()]
    if not lsm_col:
        print("  WARNING: could not find LSM column. Columns:", group_df.columns.tolist())
        return None
    lsm_col = lsm_col[0]

    group_df = group_df.copy()
    split = group_df['GroupID'].str.split('|', expand=True)
    for i, col in enumerate(group_cols):
        group_df[col] = split[i]
    group_df['lsm'] = pd.to_numeric(group_df[lsm_col], errors='coerce')
    return group_df[group_cols + ['lsm']]


def paired_lsm_test(lsm_df):
    """Paired t-test: music vs no_music LSM, one value per pair."""
    music    = lsm_df[lsm_df['condition'] == 'music'].set_index('pair_id')['lsm']
    no_music = lsm_df[lsm_df['condition'] == 'no_music'].set_index('pair_id')['lsm']
    common   = music.index.intersection(no_music.index)
    m, nm    = music.loc[common], no_music.loc[common]
    t, p     = stats.ttest_rel(m, nm)
    d        = cohens_d(m, nm)
    return t, p, d, m, nm, common


def print_lsm_results(t, p, d, music_vals, no_music_vals):
    sig = ('***' if p < .001 else '**' if p < .01 else '*' if p < .05
           else '†' if p < .10 else 'n.s.')
    print(f"\n{'='*55}")
    print("LSM: Music vs No-Music  (paired, one score per pair)")
    print(f"{'='*55}")
    print(f"  Music     mean={music_vals.mean():.4f}  SD={music_vals.std():.4f}")
    print(f"  No-music  mean={no_music_vals.mean():.4f}  SD={no_music_vals.std():.4f}")
    print(f"  Diff      {music_vals.mean()-no_music_vals.mean():+.4f}")
    print(f"  t={t:.3f}  p={p:.4f}  d={d:+.3f}  {sig}")
    print(f"  n={len(music_vals)} pairs")


def plot_lsm_condition(lsm_df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Bar chart
    ax = axes[0]
    means = lsm_df.groupby('condition')['lsm'].mean()
    sems  = lsm_df.groupby('condition')['lsm'].sem()
    colors = {'music': '#2ecc71', 'no_music': '#95a5a6'}
    for i, cond in enumerate(['music', 'no_music']):
        ax.bar(i, means[cond], yerr=sems[cond], color=colors[cond],
               capsize=6, width=0.5, label=cond.replace('_', ' '))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Music', 'No Music'])
    ax.set_ylabel('Mean LSM Score')
    ax.set_title('LSM by Condition (± SE)')
    ax.set_ylim(0, 1)

    # Paired lines
    ax = axes[1]
    music    = lsm_df[lsm_df['condition'] == 'music'].set_index('pair_id')['lsm']
    no_music = lsm_df[lsm_df['condition'] == 'no_music'].set_index('pair_id')['lsm']
    common   = music.index.intersection(no_music.index)
    for pair in common:
        color = '#2ecc71' if music[pair] > no_music[pair] else '#e74c3c'
        ax.plot([0, 1], [music[pair], no_music[pair]],
                color=color, alpha=0.6, linewidth=1.5, marker='o', markersize=4)
    ax.plot([0, 1], [music.loc[common].mean(), no_music.loc[common].mean()],
            color='black', linewidth=2.5, marker='o', markersize=6, label='Mean')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Music', 'No Music'])
    ax.set_ylabel('LSM Score')
    ax.set_title('Paired LSM per Pair\n(green=higher with music, red=lower)')
    ax.set_ylim(0, 1)

    fig.suptitle('Linguistic Style Matching: Music vs No-Music', fontsize=12)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'lsm_condition.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_lsm_temporal(temporal_df):
    phase_order = ['early', 'mid', 'late']
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {'music': '#2ecc71', 'no_music': '#95a5a6'}

    for cond in ['music', 'no_music']:
        sub = temporal_df[temporal_df['condition'] == cond]
        means = sub.groupby('phase')['lsm'].mean().reindex(phase_order)
        sems  = sub.groupby('phase')['lsm'].sem().reindex(phase_order)
        ax.errorbar(phase_order, means, yerr=sems,
                    color=colors[cond], marker='o', linewidth=2,
                    capsize=4, label=cond.replace('_', ' '))

    ax.set_ylabel('Mean LSM Score')
    ax.set_title('Temporal LSM: Linguistic Convergence Over Session\n'
                 '(early / mid / late thirds)')
    ax.set_ylim(0, 1)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'lsm_temporal.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")


def main():
    print(f"Loading: {LIWC_FILE}")
    df = load_data(LIWC_FILE)
    print(f"  {len(df)} utterances, {df['pair_id'].nunique()} pairs\n")

    # ── Overall LSM (one score per pair×condition) ─────────────────────────
    print("── Overall LSM ──────────────────────────────────────────")
    lsm_input = build_lsm_input(df, ['pair_id', 'condition'])
    group_df  = run_lsm(lsm_input, "overall")
    if group_df is None:
        print("ERROR: no output from LIWC CLI"); return

    lsm_df = parse_group_lsm(group_df, ['pair_id', 'condition'])
    print(lsm_df.to_string(index=False))
    lsm_df.to_csv(os.path.join(OUTPUT_DIR, 'lsm_overall.csv'), index=False)

    t, p, d, m, nm, common = paired_lsm_test(lsm_df)
    print_lsm_results(t, p, d, m, nm)
    plot_lsm_condition(lsm_df)

    # ── Temporal LSM (early/mid/late) ──────────────────────────────────────
    print("\n── Temporal LSM ─────────────────────────────────────────")
    lsm_input_t = build_lsm_input(df, ['pair_id', 'condition', 'phase'])
    group_df_t  = run_lsm(lsm_input_t, "temporal")

    if group_df_t is not None:
        temporal_df = parse_group_lsm(group_df_t, ['pair_id', 'condition', 'phase'])
        temporal_df.to_csv(os.path.join(OUTPUT_DIR, 'lsm_temporal.csv'), index=False)

        phase_order = ['early', 'mid', 'late']
        print("\n  Mean LSM by condition × phase:")
        pivot = (temporal_df.groupby(['condition', 'phase'])['lsm']
                             .mean()
                             .unstack('phase')
                             .reindex(columns=phase_order))
        print(pivot.round(4).to_string())
        plot_lsm_temporal(temporal_df)

    print(f"\nDone. Outputs in {OUTPUT_DIR}/")


if __name__ == '__main__':
    main()
