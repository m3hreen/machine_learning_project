# Age Sensitivity in Multilingual Mental Health Text Classification

CSCI 3052U · Group 58 · Milestone 6

## Project summary

We evaluate whether changing a stated age can alter a binary mental-health prediction while the source text remains fixed. We compare a majority-class baseline, character TF-IDF logistic regression, and a linear SVM on six datasets. Both learned models beat the majority baseline in held-out macro-F1 on five datasets. A separate paired validation pilot measures prediction flips under controlled age-field edits.

## Environment setup

From the repository root, create a Python 3.11 environment and install the pinned dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The reported held-out run used an Apple M2 Pro with 16 GB RAM and macOS 15.6.1 (ARM64). The run log records Python 3.11.4, NumPy 1.24.3, pandas 1.5.3, scikit-learn 1.3.0, and Matplotlib 3.7.1. The original run used some package versions that differ from those pinned in requirements.txt. We verified reproduction from a fresh clone on macOS ARM64 using the pinned dependencies and authorized local copies of the cleaned datasets and split manifests. The fresh-clone run regenerated the held-out results table and figure. Macro-F1 matched the reported values to three decimal places, and all confidence intervals and confusion counts matched exactly.

## Data setup

Use the authorized local copies of the cleaned datasets and split manifests from the course project. Raw and processed texts are excluded from Git. See [dataset documentation](reports/milestone5/milestone5_dataset_documentation.md) for source and reuse notes. Confirm upstream access terms before sharing data.

Place the following pairs under `data/processed/`. Keep the original filenames and file contents.

| Dataset | Cleaned data | Split manifest |
|---|---|---|
| Portuguese | `portuguese_clean.csv` | `portuguese_split_manifest.csv` |
| Turkish | `turkish_clean.csv` | `turkish_split_manifest.csv` |
| Chinese | `chinese_clean.csv` | `chinese_split_manifest.csv` |
| Persian | `persian_clean.csv` | `persian_split_manifest.csv` |
| Tamil | `tamil_clean.csv` | `tamil_split_manifest.csv` |
| Japanese | `japanese_clean.csv` | `japanese_split_manifest.csv` |

The script checks each file against its SHA-256 hash in the Milestone 5 experiment log. If a file differs, use the copy corresponding to that validation run. The final run also reads `reports/milestone5/validation_results.csv` for the selected regularization settings.

## Main result regeneration

From the repository root, run:

```bash
python src/run_milestone6.py
```

The script fits on the training splits and evaluates the held-out test splits with the saved validation settings. It uses seed 42 and 2,000 draws for the macro-F1 bootstrap intervals.

The run produces these files under `reports/milestone6/`:

- `held_out_results.csv` — 18 model-by-dataset results, including macro-F1, intervals, and confusion counts.
- `held_out_macro_f1.png` — the main figure.
- `held_out_experiment_log.json` — input hashes, configuration, and software versions.

The command prints progress for each language. The workspace run took roughly half a minute. Runtime can vary with hardware and environment. For the separate exploratory age-field experiment, run `python src/run_age_sensitivity.py`.

## Expected output

The reported Mac run evaluated 17,641 held-out records. Expect 601 Portuguese, 16,359 Turkish, 47 Chinese, 186 Persian, 250 Tamil, and 198 Japanese records.

| Dataset | Majority baseline | Logistic regression | Linear SVM |
|---|---:|---:|---:|
| Portuguese | 0.417 | 0.866 | 0.865 |
| Turkish | 0.332 | 0.972 | 0.973 |
| Chinese | 0.338 | 0.892 | 0.892 |
| Persian | 0.480 | 0.480 | 0.480 |
| Tamil | 0.390 | 0.996 | 0.983 |
| Japanese | 0.336 | 0.833 | 0.823 |

Values are held-out macro-F1 rounded to three decimal places. A different dependency environment may produce small numerical differences.
