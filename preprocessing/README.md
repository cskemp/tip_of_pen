# preprocessing/

Scripts for preparing data before and after model training. The `before_training/` pipeline transforms raw datasets into the inputs required by OrthoNet. The `after_training/` script processes model outputs for the ablation analysis.

## before_training/

Run these scripts in numbered order (01–06). Each script reads from `data/raw/` or outputs of earlier scripts, and writes to `data/processed/` or `data/embeddings/`.

### Pipeline

| Script | Input | Output | Description |
|--------|-------|--------|-------------|
| `01_extract_CLD_tokens.py` | `data/raw/CLD_chineselexicaldatabase/` | `data/processed/tokens_CLD.csv` | Extracts token-level training data from the Chinese Lexical Database. Each row represents one character within one word, with columns for word, frequency, character, pinyin, and position. Frequency-weighted: words appear proportionally to their corpus frequency (~106,844 total token rows). |
| `02_build_word_dict.py` | `data/processed/tokens_CLD.csv` | `data/processed/word_centric_dict.json` | Builds a nested dictionary (word → characters → pinyin/frequency) used as the lookup structure during model training and evaluation. |
| `03_get_meaning_embeddings.py` | `data/processed/word_centric_dict.json` | `data/embeddings/word_meaning_embeddings.pt` | Extracts 768-dimensional semantic embeddings from Chinese RoBERTa (Hugging Face). For each word, the target character's contextual representation is extracted, so the same character has different embeddings depending on the word context. |
| `04_get_pinyin_embeddings.py` | `data/processed/word_centric_dict.json` | `data/embeddings/word_pinyin_embeddings.pt` | Extracts 768-dimensional phonological embeddings from ChineseBERT's pinyin encoder. Normalized with `scale_K`. |
| `05_prep_huang_trials.py` | `data/raw/huang2021/` | `data/processed/huang_trials.csv` | Prepares trial-level data for the Huang et al. (2021) dataset. Merges lexical covariates (frequency, AoA, stroke count, regularity, etc.) with trial-level responses (TOP states, writing latencies). |
| `06_prep_wang_trials.py` | `data/raw/wang2020/` | `data/processed/wang_small_trials.csv`, `data/processed/wang_full_trials.csv` | Prepares trial-level data for the Wang et al. (2020) dataset. Produces two files: Wang Small (~200-character subset overlapping with Huang) and Wang Full (~1,600 characters). |

### Dependencies

- Python 3
- PyTorch
- Transformers (Hugging Face): for Chinese RoBERTa (`hfl/chinese-roberta-wwm-ext`) and ChineseBERT pinyin encoder
- Pandas, NumPy

### Notes

- Scripts 03 and 04 require a GPU for efficient embedding extraction (but can run on CPU).
- The embedding files (`*.pt`) are ~969 MB total and are not tracked by Git. They only need to be generated once.
- Scripts 05 and 06 merge data from multiple Excel files in the raw data folders and compute derived variables needed for the mixed-effects models.

## after_training/

| Script | Input | Output | Description |
|--------|-------|--------|-------------|
| `average_ablation_entropy.py` | `models/ablation_10-random-seeds/checkpoint/` | `data/ablation/full_hidden22_ep11.csv`, `data/ablation/meaning_hidden22_ep11.csv`, `data/ablation/sound_hidden22_ep11.csv` | Averages character-level entropy across 10 random seeds for the full model (meaning + sound), meaning-only, and sound-only ablation variants. Uses the optimal hyperparameters (hidden=22, epoch=11). |

### Notes

- This script must be run after model training and evaluation are complete (Stage 2 in the main README).
- The output CSV files are small (~7 MB total) and are tracked by Git.