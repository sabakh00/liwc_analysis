"""
Preprocessing script for LIWC analysis of pair programming transcripts.

Produces:
1. A single CSV for LIWC GUI (point at the 'text' column)
2. Per-speaker text files for pyliwc LSM computation
3. Per-speaker per-phase text files for temporal LSM

Usage:
    # Single file:
    python preprocess_for_liwc.py --single_file path/to/Pair6.csv --output_dir ./liwc_ready
    
    # All pairs in a directory:
    python preprocess_for_liwc.py --input_dir path/to/transcripts/ --output_dir ./liwc_ready
"""

import pandas as pd
import os
import re
import argparse
from pathlib import Path


def parse_timecode(tc_str):
    """Convert HH:MM:SS:FF to seconds."""
    try:
        parts = str(tc_str).strip().split(':')
        if len(parts) == 4:
            h, m, s, f = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            return h * 3600 + m * 60 + s + f / 30.0
        return 0
    except:
        return 0


def extract_condition(segment_str):
    segment = str(segment_str).strip().lower()
    if 'without music' in segment:
        return 'no_music'
    elif 'with music' in segment:
        return 'music'
    return 'unknown'


def extract_task_number(segment_str):
    match = re.search(r'task\s*(\d+)', str(segment_str).lower())
    return int(match.group(1)) if match else 0


def extract_pair_id(filename):
    match = re.search(r'[Pp]air\s*(\d+)', filename)
    return f"Pair{match.group(1)}" if match else Path(filename).stem


def add_phase_column(df):
    """Add early/mid/late phase labels within each pair+condition group."""
    df = df.copy()
    df['phase'] = ''
    
    for (pair_id, condition), idx in df.groupby(['pair_id', 'condition']).groups.items():
        n = len(idx)
        if n < 3:
            df.loc[idx, 'phase'] = 'early'
        else:
            third = n // 3
            labels = (['early'] * third +
                      ['mid'] * third +
                      ['late'] * (n - 2 * third))
            df.loc[idx, 'phase'] = labels
    
    return df


def preprocess_transcript(filepath):
    """Process a single transcript CSV."""
    filename = os.path.basename(filepath)
    pair_id = extract_pair_id(filename)
    
    df = pd.read_csv(filepath)
    
    # Rename columns
    rename_map = {
        'Timecode In': 'timecode_in',
        'Timecode Out': 'timecode_out',
        'Segment': 'segment',
        'ID': 'speaker',
        'Subtitle': 'text',
        'Role': 'role',
        'Leadership Style': 'leadership_style',
        'Knowledge Transfer': 'knowledge_transfer',
        'Task Management': 'task_management',
        'Creativity': 'creativity',
    }
    col_map = {}
    for col in df.columns:
        stripped = col.strip()
        if stripped in rename_map:
            col_map[col] = rename_map[stripped]
    df = df.rename(columns=col_map)
    
    # Add metadata
    df['pair_id'] = pair_id
    df['condition'] = df['segment'].apply(extract_condition)
    df['task_num'] = df['segment'].apply(extract_task_number)
    df['time_seconds'] = df['timecode_in'].apply(parse_timecode)
    
    # Filter out researcher
    researcher_names = ['saba', 'researcher', 'experimenter']
    is_researcher = df['speaker'].str.strip().str.lower().isin(researcher_names)
    n_researcher = is_researcher.sum()
    df = df[~is_researcher].copy()
    
    # Filter unknown conditions and empty text
    df = df[df['condition'] != 'unknown'].copy()
    df = df.dropna(subset=['text']).copy()
    df = df[df['text'].str.strip() != ''].copy()
    
    print(f"  {pair_id}: {n_researcher} researcher rows removed, "
          f"{len(df)} participant utterances remain")
    print(f"    Music: {(df['condition']=='music').sum()} | "
          f"No music: {(df['condition']=='no_music').sum()}")
    
    return df


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess transcripts for LIWC analysis')
    parser.add_argument('--input_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='./liwc_ready')
    parser.add_argument('--single_file', type=str, default=None)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process files
    all_dfs = []
    if args.single_file:
        all_dfs.append(preprocess_transcript(args.single_file))
    elif args.input_dir:
        csv_files = sorted(Path(args.input_dir).glob('*.csv'))
        print(f"Found {len(csv_files)} CSV files\n")
        for f in csv_files:
            all_dfs.append(preprocess_transcript(str(f)))
    else:
        print("Error: provide --single_file or --input_dir")
        return
    
    df = pd.concat(all_dfs, ignore_index=True)
    
    # Add phase labels
    df = add_phase_column(df)
    
    # Add utterance IDs
    df['utterance_id'] = range(1, len(df) + 1)
    
    # ================================================================
    # SUMMARY
    # ================================================================
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total utterances: {len(df)}")
    print(f"Pairs: {df['pair_id'].nunique()} ({', '.join(sorted(df['pair_id'].unique()))})")
    print(f"Speakers: {df['speaker'].nunique()}")
    
    for cond in ['music', 'no_music']:
        subset = df[df['condition'] == cond]
        wc = subset['text'].str.split().str.len()
        print(f"\n  {cond}: {len(subset)} utterances, "
              f"mean {wc.mean():.1f} words/utterance, "
              f"total {wc.sum()} words")
    
    # Role coverage
    has_role = df['role'].notna() & (df['role'].str.strip() != '')
    print(f"\nRole coded: {has_role.sum()}/{len(df)} utterances "
          f"({has_role.mean()*100:.0f}%)")
    if has_role.any():
        for role in sorted(df.loc[has_role, 'role'].str.strip().unique()):
            print(f"  {role}: {(df['role'].str.strip() == role).sum()}")
    
    # Short utterance warning
    wc_all = df['text'].str.split().str.len()
    short = (wc_all < 3).sum()
    print(f"\nUtterances <3 words: {short} ({short/len(df)*100:.0f}%) — "
          f"normal for conversation, LIWC handles this fine")
    
    # ================================================================
    # OUTPUT 1: Single CSV for LIWC GUI
    # ================================================================
    out_cols = ['utterance_id', 'pair_id', 'speaker', 'condition', 'task_num',
                'role', 'phase', 'time_seconds', 'text',
                'leadership_style', 'knowledge_transfer',
                'task_management', 'creativity']
    out_cols = [c for c in out_cols if c in df.columns]
    
    csv_path = os.path.join(args.output_dir, 'all_utterances_for_liwc.csv')
    df[out_cols].to_csv(csv_path, index=False)
    print(f"\n{'='*60}")
    print(f"OUTPUT FILES")
    print(f"{'='*60}")
    print(f"\n1. LIWC GUI input: {csv_path}")
    print(f"   -> Open in LIWC-22, select 'text' column, run analysis")
    
    # ================================================================
    # OUTPUT 2: Per-speaker text files for LSM
    # ================================================================
    lsm_dir = os.path.join(args.output_dir, 'lsm_files')
    for (pair_id, condition), group in df.groupby(['pair_id', 'condition']):
        for speaker, sg in group.groupby('speaker'):
            d = os.path.join(lsm_dir, pair_id, condition)
            os.makedirs(d, exist_ok=True)
            text = ' '.join(sg['text'].astype(str).tolist())
            with open(os.path.join(d, f'{speaker}.txt'), 'w') as f:
                f.write(text)
    
    print(f"\n2. LSM text files: {lsm_dir}/")
    print(f"   -> Use with pyliwc for pairwise Linguistic Style Matching")
    
    # ================================================================
    # OUTPUT 3: Per-speaker per-phase text files for temporal LSM
    # ================================================================
    temp_dir = os.path.join(args.output_dir, 'temporal_lsm_files')
    for (pair_id, condition, phase), group in df.groupby(
            ['pair_id', 'condition', 'phase']):
        for speaker, sg in group.groupby('speaker'):
            d = os.path.join(temp_dir, pair_id, condition, phase)
            os.makedirs(d, exist_ok=True)
            text = ' '.join(sg['text'].astype(str).tolist())
            with open(os.path.join(d, f'{speaker}.txt'), 'w') as f:
                f.write(text)
    
    print(f"\n3. Temporal LSM files: {temp_dir}/")
    print(f"   -> For tracking convergence across early/mid/late phases")
    
    # ================================================================
    # NEXT STEPS
    # ================================================================
    print(f"\n{'='*60}")
    print("NEXT STEPS")
    print(f"{'='*60}")
    print("""
Step 1: LIWC GUI
   Open LIWC-22 -> Import 'all_utterances_for_liwc.csv'
   Select 'text' as analysis column -> Run -> Save output CSV

Step 2: Load LIWC output in Python
   import pandas as pd
   df = pd.read_csv('liwc_output.csv')
   # Now you have ~118 LIWC scores per utterance + all your metadata

Step 3: Condition comparisons
   # Aggregate per participant per condition, then paired t-tests
   # Key LIWC categories to compare:
   #   - Tone (emotional tone), emo_pos, emo_neg
   #   - cogproc (cognitive processes), insight, cause, tentat
   #   - social, comm (communication)
   #   - Analytic, Clout, Authentic

Step 4: LSM (pyliwc)
   from pyliwc import Liwc
   # Compute pairwise LSM from the lsm_files/ directory

Step 5: Correlate with self-report
   # Merge LIWC aggregates with NASA-TLX, PANAS, FSS scores
""")


if __name__ == '__main__':
    main()
