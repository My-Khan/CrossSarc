# Data

No tweet data is stored in this repository.

## Source

The parallel native Urdu / Roman Urdu dataset builds on the Urdu Sarcastic Tweets dataset (UST) of Khan et al.:

> S. Khan, I. Qasim, W. Khan, A. Khan, J. A. Khan, A. Qahmash, and Y. Y. Ghadi, "An automated approach to identify sarcasm in low-resource language," *PLOS ONE*, 19(12): e0307186, 2024.

The file used in the experiments, `SarcasmDT.csv`, is hosted on Kaggle at `wahabkhan333/sarcasmdt`:

```bash
pip install kagglehub
python -c "import kagglehub; print(kagglehub.dataset_download('wahabkhan333/sarcasmdt'))"
```

Copy `SarcasmDT.csv` into this folder (`data/SarcasmDT.csv`).

## Format

| Column | Type | Description |
|---|---|---|
| `urdu_text` | string | Tweet in native (Perso-Arabic) script |
| `roman_urdu_translation` | string | Manually transliterated Roman Urdu version |
| `is_sarcastic` | 0/1 | 1 = sarcastic |

## Preprocessing

`src/crosssarc/data.py` strips whitespace, drops rows with an empty text field or an invalid label, removes exact duplicates on the (native, Roman) pair, and makes a stratified 80/10/10 split with `random_state=42`. Emojis, hashtags and punctuation are kept.
