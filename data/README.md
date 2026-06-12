# data/

This folder contains all data used in the OrthoNet project, organized into four subfolders representing different stages of the data pipeline: `raw/` → `processed/` → `embeddings/` and `ablation/`.

## Folder Structure

```
data/
├── raw/                # Original datasets (read-only source data)
├── processed/          # Cleaned and merged trial-level data
├── embeddings/         # Pre-trained embedding tensors (not tracked by Git)
└── ablation/           # Averaged entropy from ablation models
```

## raw/

Original datasets as obtained from their respective sources. These files are not modified by any script in the pipeline.

### CLD_chineselexicaldatabase/

The Chinese Lexical Database (CLD), which serves as the training corpus. Contains ~40,000 words with character-level frequency information.

- `chineselexicaldatabase2.1.csv` — Full database in CSV format
- `chineselexicaldatabase2.1.txt` — Full database in text format

### huang2021/

Behavioral data from Huang et al. (2021), the primary test set (~200 characters, 64 participants). TOP is measured via self-report before answer exposure.

- `huanglxwc_tip_of_pen.xlsx` — Main experimental data (trial-level responses, TOP states, writing latencies)
- `huanglxwc_tip_of_pen.txt` — Text version of the main data
- `huanglxwc_tip_of_pen_partial_recall.xlsx` — Partial orthographic access data
- `huang_tip_of_pen_character-id.xlsx` — Character identifiers and lexical properties

### wang2020/

Behavioral data from Wang et al. (2020). The full dataset covers ~1,600 characters; a ~200-character subset ("Wang Small") overlapping with Huang serves as the secondary test set.

- `1.Latency & Duration & ACC.xlsx` — Writing latency, duration, and accuracy data
- `Database.xlsx` — Full character database with lexical properties
- `2.SUBTLEX-CH-CHR & SUBTLEX-CH-WF.xlsx` — Character and word frequency norms
- `3.Age of Acquisition.xlsx` — AoA ratings
- `6.Phonogram & Sound Radical Order.xlsx` — Phonogram status and radical order
- `7.Spelling Regularity.xlsx` — Spelling regularity ratings
- `9.Number of Strokes & Number of Radical.xlsx` — Structural complexity measures
- `11.Context Word Familiarity.xlsx` — Familiarity ratings for context words used in dictation

### SUBTLEX-CH/

SUBTLEX-CH frequency norms derived from Chinese film subtitles.

- `SUBTLEX-CH-CHR.xlsx` — Character-level frequency
- `SUBTLEX-CH-WF.xlsx` — Word-level frequency

## processed/

Cleaned data files produced by `preprocessing/before_training/` scripts (01–06) and by analysis scripts that merge model outputs with trial data.

### Core pipeline outputs (from preprocessing)

- **`tokens_CLD.csv`** — Token-level training data extracted from the CLD. Each row is one character within one word. Columns: `word` (the word), `frequency` (word frequency), `char` (the target character), `pinyin` (pinyin pronunciation), `position` (character position within the word). ~106,844 rows.
- **`tokens_CLD_clean.csv`** — Cleaned version of `tokens_CLD.csv` after filtering.
- **`word_centric_dict.json`** — Word-level dictionary mapping each word to its characters, pinyin, and frequency. Used as the lookup structure during training and evaluation.
- **`huang_trials.csv`** — Trial-level data for the Huang dataset, with lexical covariates merged. Used for mixed-effects modeling.
- **`wang_small_trials.csv`** — Trial-level data for the Wang Small subset (~200 characters).
- **`wang_full_trials.csv`** — Trial-level data for the full Wang dataset (~1,600 characters).
- **`type_frequency.csv`** — Character type frequency (number of distinct words containing each character in the CLD).

### Files with model outputs merged

These files are produced by analysis scripts that merge model entropy (and optionally crowdedness) into the trial-level data.

- **`*_with_entropy.csv`** — Trial data with model entropy appended (for huang, wang_small, wang_full).
- **`*_with_entropy_crowdedness.csv`** — Trial data with both entropy and crowdedness measures appended.

## embeddings/

**Not tracked by Git** (~969 MB). Regenerate by running `preprocessing/before_training/03_get_meaning_embeddings.py` and `04_get_pinyin_embeddings.py`.

- **`word_meaning_embeddings.pt`** — Semantic embeddings (768-dimensional) extracted from Chinese RoBERTa. Each word's embedding is the contextual representation of the target character within that word.
- **`word_pinyin_embeddings.pt`** — Phonological embeddings (768-dimensional) extracted from ChineseBERT's pinyin encoder. Normalized with `scale_K`.

## ablation/

Averaged entropy values from ablation models (10 seeds, hidden=22, epoch=11). Produced by `preprocessing/after_training/average_ablation_entropy.py`.

- **`full_hidden22_ep11.csv`** — Entropy from the full model (meaning + sound inputs).
- **`meaning_hidden22_ep11.csv`** — Entropy from the meaning-only model (sound input zeroed out).
- **`sound_hidden22_ep11.csv`** — Entropy from the sound-only model (meaning input zeroed out).

## Data Flow Summary

```
raw/CLD          → [01_extract_CLD_tokens.py]     → processed/tokens_CLD.csv
                  → [02_build_word_dict.py]         → processed/word_centric_dict.json
                  → [03_get_meaning_embeddings.py]  → embeddings/word_meaning_embeddings.pt
                  → [04_get_pinyin_embeddings.py]   → embeddings/word_pinyin_embeddings.pt

raw/huang2021    → [05_prep_huang_trials.py]       → processed/huang_trials.csv
raw/wang2020     → [06_prep_wang_trials.py]        → processed/wang_small_trials.csv
                                                      processed/wang_full_trials.csv

Model training   → [average_ablation_entropy.py]   → ablation/*.csv
```