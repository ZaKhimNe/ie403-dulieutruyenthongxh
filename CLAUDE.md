# Claude Code Instructions

This document provides context for AI assistants working with this codebase.

## Project Overview

**IE403 - SemEval 2027 Task 8 (StereoQueerEval), Subtask B**

A Vietnamese university project for hate speech classification in LGBTQIA+ YouTube comments.
- **Task**: Classify comments into 3 classes: `no`, `yes_explicit`, `yes_implicit`
- **Languages**: EN, IT, NL (training), FA (zero-shot evaluation only)
- **Metric**: macro-F1 score per language

## Repository Structure

```
src/                          # Core Python modules
  data.py                     # Data loading, fold handling, input construction
  metrics.py                  # Scoring (macro-F1, matches official BTC script)
  baseline_tfidf.py           # E0: TF-IDF + LogisticRegression baseline
  train_transformer.py        # E1-E4: Fine-tune transformers (5-fold CV); --augment adds aug.csv rows to train folds only
  augment.py                  # Builds data/processed/aug.csv (back-translation, EDA, identity-swap counterfactuals); gitignored output
  summarize.py                # Aggregate results into summary tables
  analysis/                   # Analysis scripts, run as python src/analysis/<name>.py
    analyze_results.py        # Detailed error analysis -> results/analysis/
    error_analysis.py         # Per-config error analysis -> analysis_local/ (never commit)
    plot_results.py           # Plots from results/runs
    van_gan_nhan.py           # Van: D1/D2 annotation, class weights
    vy_*.py                   # Vy: video labels, log-odds, TF-IDF rows, M0/M4
    tho_train_transformer.py  # Tho: training variant that also logs training dynamics (data map) and --class_weight

notebooks/                    # Jupyter notebooks (outputs auto-stripped)
  01_eda.ipynb               # Exploratory data analysis
  02_chuan_bi_du_lieu.ipynb  # Data preprocessing & fold creation
  03_train_colab.ipynb       # Google Colab training harness

data/                         # Data directory (mostly gitignored)
  folds.csv                   # 5-fold split (committed, source of truth)
  processed/                  # train.csv, fa_dev.csv (gitignored)
  raw/                        # Original TSV files (gitignored)

results/                      # Experiment results
  runs/                       # JSON files with run metadata and scores
  preds/                      # Prediction CSV files (ID, label)
  probs/                      # Probability scores
  analysis/                   # Analysis outputs
  members/{tho,van,vy}/       # Per-member outputs (IDs + numbers only)

evaluation/                   # Official BTC scoring script (read-only)
tests/                        # Test suite
docs/                         # Team notes (IE403_context.md)
local/                        # Local-only, gitignored: data zips, annotation xlsx, report docx/pdf
```

## Data Handling Rules

**CRITICAL: Data cannot be committed to the repository (BTC rules)**

- NEVER commit: `*.tsv`, `*.zip`, `*.xlsx`, raw comments, or files in `data/raw/` or `data/processed/`
- CAN commit: code, `data/folds.csv`, files in `results/` (ID + predictions + scores only)
- Notebooks with real comment output must have output stripped (use `nbstripout`)

## Key Constants

- **Labels**: `no=0`, `yes_implicit=1`, `yes_explicit=2`
- **Train languages**: `EN`, `IT`, `NL`
- **Contexts**: `none`, `ctx_title`, `ctx_title_desc`
- **Default model**: `FacebookAI/xlm-roberta-large`
- **Folds**: 5-fold cross-validation, split by video (seed 83, sklearn 1.8.0)

## Experiment Rules

1. Each experiment changes only ONE thing from the default configuration
2. Screening on folds 0,1; winning config runs all 5 folds
3. Keep changes only if improvement > 1 standard deviation
4. FA (Persian) is for reference only - too small (100 samples) for decisions
5. Seeds: 42, 43, 44 (3 runs per fold)

## Running Experiments

```bash
# E0: TF-IDF baseline (~2 min, no GPU needed)
python src/baseline_tfidf.py --context none --member <name>

# E1-E4: Transformers (needs GPU, ~15-20 min per fold on T4)
python src/train_transformer.py --exp_id E1 --member <name> --folds 0,1 --fp16

# View results
python src/summarize.py --exp E1 --folds 0,1

# Run tests
pytest tests/ -v
```

## Testing

Tests are in `tests/` directory. Key test files:
- `test_metrics.py`: Tests for scoring functions (must match official BTC script)
- `test_data.py`: Tests for data loading utilities
- `test_augment.py`: Augmentation picking per fold (no leakage, class balance, determinism), identity swap, sentence-level back-translation (synthetic data only)

The scoring tests include randomized comparison against the official evaluation script.

## Code Style

- Language: Python 3.9+
- Comments and docstrings: Vietnamese (project is by Vietnamese team)
- Dependencies: pandas, numpy, scikit-learn, torch, transformers

## Common Tasks

### Adding a new experiment
1. Create a new exp_id (E5, E6, etc.)
2. Run with `--folds 0,1` for screening
3. If improvement > 1 SD, run with `--folds 0,1,2,3,4`
4. Submit results via PR to `main` branch

### Modifying scoring logic
- Edit `src/metrics.py`
- Run `python src/metrics.py` to verify against official script
- Run `pytest tests/test_metrics.py` to ensure all tests pass

### Data preprocessing changes
- Edit `notebooks/02_chuan_bi_du_lieu.ipynb`
- Do NOT change `data/folds.csv` (breaks comparability)
