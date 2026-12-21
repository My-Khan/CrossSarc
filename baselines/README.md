# Baselines (E1–E5)

The four baseline encoders were fine-tuned with Hugging Face `Trainer` under five script conditions:

| Model | Hugging Face ID |
|---|---|
| mBERT | `bert-base-multilingual-cased` |
| MuRIL | `google/muril-base-cased` |
| XLM-R | `xlm-roberta-base` |
| XLM-T | `cardiffnlp/twitter-xlm-roberta-base` |

Settings (paper, Table 12): max length 128, batch size 16, learning rate 2e-5, weight decay 0.01, AdamW, linear schedule, at most 5 epochs, early stopping with patience 2 on validation F1, FP16, seed 42. Classification head: one dense layer on the pooled output.

**TODO before release:** add the baseline training notebook or script that produced Tables 13–15. Only the mBERT E1 outputs (metrics, history, per-example predictions and figures) are currently included, in `results/mbert_E1/`. The per-condition F1 values for all baselines are in `results/paper_tables/`.

<!-- Confirm the Hugging Face model IDs above match the checkpoints actually used. -->
