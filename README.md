# LIWC Preprocessing Pipeline for Pair Programming Transcripts

Preprocessing script that converts coded pair programming transcript CSVs into LIWC-ready formats for psycholinguistic analysis.

## What This Does

Takes your behavioral-coded transcript CSVs (from Zoom VTT → CSV conversion) and produces three outputs:

1. **`all_utterances_for_liwc.csv`** — Single CSV for the LIWC-22 GUI. One row per utterance with all metadata preserved (pair ID, speaker, condition, role, phase, behavioral codes).

2. **`lsm_files/`** — Per-speaker text files organized by pair and condition. Used for Linguistic Style Matching (LSM) computation with `pyliwc`.

3. **`temporal_lsm_files/`** — Same as above but split into early/mid/late thirds within each session. Used for tracking linguistic convergence over time.

The script automatically:
- Filters out researcher utterances (Saba)
- Extracts music/no-music condition from the Segment column
- Parses timecodes to seconds
- Assigns session phase labels (early/mid/late)
- Preserves all behavioral coding columns (Leadership Style, Knowledge Transfer, Task Management, Creativity, Role)

## Requirements

```
pip install pandas
```

## Usage

### Single file (for testing)
```bash
python preprocess_for_liwc.py --single_file path/to/Transcripts_-_Pair6-coded.csv --output_dir ./liwc_ready
```

### All pairs at once
```bash
python preprocess_for_liwc.py --input_dir path/to/all_transcript_csvs/ --output_dir ./liwc_ready
```

**Note:** The script extracts pair IDs from filenames (e.g., `Pair6` from `Transcripts_-_Pair6-coded__1_.csv`). Make sure your CSV filenames contain `PairN` somewhere.

## Expected Input Format

CSV with these columns:

| Column | Description |
|--------|-------------|
| Timecode In | Start time (HH:MM:SS:FF) |
| Timecode Out | End time (HH:MM:SS:FF) |
| Segment | Task and condition label, e.g., `Task 1 (With Music)` |
| ID | Speaker name (Saba, P1, P2, etc.) |
| Subtitle | Utterance text |
| Leadership Style | Behavioral code (optional) |
| Knowledge Transfer | Behavioral code (optional) |
| Task Management | Behavioral code (optional) |
| Creativity | Behavioral code (optional) |
| Role | Driver / Navigator (optional) |

## Output Structure

```
liwc_ready/
├── all_utterances_for_liwc.csv          # → Feed to LIWC-22 GUI
├── lsm_files/                           # → Feed to pyliwc LSM
│   ├── Pair1/
│   │   ├── music/
│   │   │   ├── P1.txt
│   │   │   └── P2.txt
│   │   └── no_music/
│   │       ├── P1.txt
│   │       └── P2.txt
│   ├── Pair2/
│   │   └── ...
│   └── ...
└── temporal_lsm_files/                  # → Feed to pyliwc temporal LSM
    ├── Pair1/
    │   ├── music/
    │   │   ├── early/
    │   │   │   ├── P1.txt
    │   │   │   └── P2.txt
    │   │   ├── mid/
    │   │   │   └── ...
    │   │   └── late/
    │   │       └── ...
    │   └── no_music/
    │       └── ...
    └── ...
```

## Workflow

### Step 1: Preprocess
```bash
python preprocess_for_liwc.py --input_dir ./transcripts/ --output_dir ./liwc_ready
```

Review the summary output — check utterance counts per condition, role coverage, and any imbalances.

### Step 2: Run LIWC-22 GUI
1. Open LIWC-22
2. Go to LIWC Analysis
3. Import `all_utterances_for_liwc.csv`
4. Select **`text`** as the column to analyze
5. Run analysis
6. Save the output CSV (LIWC appends ~118 category score columns to each row)

### Step 3: Statistical Analysis in Python
```python
import pandas as pd
from scipy import stats

# Load LIWC output
df = pd.read_csv('liwc_output.csv')

# Aggregate per participant per condition
# (average LIWC scores across all utterances for each participant in each condition)
agg = df.groupby(['pair_id', 'speaker', 'condition']).agg({
    'Tone': 'mean',
    'emo_pos': 'mean',
    'emo_neg': 'mean',
    'cogproc': 'mean',
    'tentat': 'mean',
    'social': 'mean',
    'Analytic': 'mean',
    'Clout': 'mean',
    'Authentic': 'mean',
    # add other categories of interest
}).reset_index()

# Pivot for paired comparison
music = agg[agg['condition'] == 'music'].set_index(['pair_id', 'speaker'])
no_music = agg[agg['condition'] == 'no_music'].set_index(['pair_id', 'speaker'])

# Paired t-test example: emotional tone
t, p = stats.ttest_rel(music['Tone'], no_music['Tone'])
d = (music['Tone'] - no_music['Tone']).mean() / (music['Tone'] - no_music['Tone']).std()
print(f"Tone: t={t:.3f}, p={p:.4f}, d={d:.3f}")
```

### Step 4: LSM Analysis with pyliwc
```python
from pyliwc import Liwc

liwc = Liwc('LIWC-22-cli')  # path to your LIWC CLI executable

# Compute LSM for one pair under music condition
lsm_result = liwc.lsm(
    './liwc_ready/lsm_files/Pair1/music/',
    pairwise=True
)
print(lsm_result)

# Compare LSM scores across conditions for all pairs
# Higher LSM = more linguistic alignment between partners
```

### Step 5: Correlate with Self-Report Measures
```python
# Merge LIWC aggregates with your NASA-TLX, PANAS, FSS data
survey = pd.read_csv('survey_data.csv')  # your existing survey data
merged = pd.merge(agg, survey, on=['pair_id', 'speaker', 'condition'])

# Example: does LIWC cognitive process language correlate with NASA-TLX?
r, p = stats.pearsonr(merged['cogproc'], merged['nasa_tlx_mental'])
print(f"Cognitive processes vs NASA-TLX mental demand: r={r:.3f}, p={p:.4f}")
```

## Key LIWC-22 Categories for This Study

| Category | LIWC Variable | Why It Matters |
|----------|--------------|----------------|
| Emotional Tone | `Tone` | Overall positive/negative tone — triangulates with PANAS |
| Positive Emotion | `emo_pos` | Maps to PANAS positive affect |
| Negative Emotion | `emo_neg` | Maps to PANAS negative affect |
| Cognitive Processes | `cogproc` | Thinking/reasoning language — triangulates with NASA-TLX |
| Tentativeness | `tentat` | Hedging ("maybe", "perhaps") — proxy for uncertainty/cognitive load |
| Insight | `insight` | Understanding language ("think", "know", "consider") |
| Social Processes | `social` | Collaborative language — maps to team dynamics |
| Communication | `comm` | Talk/share/listen words — collaboration quality |
| Analytical Thinking | `Analytic` | Formal, logical, hierarchical thinking style |
| Clout | `Clout` | Confidence/leadership in language |
| Authenticity | `Authentic` | Personal, honest, disclosing language |
| Drives | `drives` | Motivation-related language |

## Notes

- **Short utterances** ("Okay", "Yeah") are common in conversation. LIWC handles these at the utterance level, and they get combined into longer texts for LSM analysis.
- **Role column** is not coded for every utterance (~66% coverage in Pair6). Filter to coded utterances only for role-based analysis.
- **Condition imbalance** (e.g., 62 music vs. 101 no-music in Pair6) is fine because LIWC uses proportions, not raw counts. But check this across all pairs.
- **Phase labels** (early/mid/late) are assigned by splitting each condition's utterances into equal thirds by order. This is a rough temporal proxy — you could also split by timestamp if you want time-based rather than utterance-count-based phases.
