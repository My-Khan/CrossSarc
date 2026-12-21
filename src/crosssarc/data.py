"""Data loading, cleaning and the stratified 80/10/10 split.

Expected CSV columns: ``urdu_text``, ``roman_urdu_translation``, ``is_sarcastic``.
Unlike the original notebooks, there is no synthetic-data fallback: a missing file
raises an error so that results can never silently come from placeholder data.
"""
import csv
import os

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

REQUIRED_COLUMNS = {"urdu_text", "roman_urdu_translation", "is_sarcastic"}


def read_csv_robust(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. See data/README.md for how to obtain SarcasmDT.csv.")
    try:
        df = pd.read_csv(path, engine="python", on_bad_lines="skip", quoting=csv.QUOTE_NONE)
    except Exception:
        df = pd.read_csv(path, engine="python", on_bad_lines="skip")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return df


def clean_data(df):
    df = df.copy()
    df["urdu_text"] = df["urdu_text"].astype(str).str.strip()
    df["roman_urdu_translation"] = df["roman_urdu_translation"].astype(str).str.strip()
    df["is_sarcastic"] = pd.to_numeric(df["is_sarcastic"], errors="coerce")
    df = df.dropna(subset=["urdu_text", "roman_urdu_translation", "is_sarcastic"])
    df = df[(df["urdu_text"].str.len() > 0) & (df["roman_urdu_translation"].str.len() > 0)]
    df["is_sarcastic"] = df["is_sarcastic"].astype(int)
    df = df[df["is_sarcastic"].isin([0, 1])]
    df = df.drop_duplicates(subset=["urdu_text", "roman_urdu_translation"]).reset_index(drop=True)
    return df


def split_data(df, seed=42):
    train_df, temp_df = train_test_split(df, test_size=0.20, random_state=seed, stratify=df["is_sarcastic"])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed, stratify=temp_df["is_sarcastic"])
    return (train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True))


class CrossSarcDataset(Dataset):
    def __init__(self, urdu_texts, roman_texts, labels, tokenizer, max_len=128):
        self.urdu_texts = list(urdu_texts)
        self.roman_texts = list(roman_texts)
        self.labels = list(labels)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc_u = self.tok(str(self.urdu_texts[idx]), truncation=True, padding="max_length",
                         max_length=self.max_len, return_tensors="pt")
        enc_r = self.tok(str(self.roman_texts[idx]), truncation=True, padding="max_length",
                         max_length=self.max_len, return_tensors="pt")
        return {
            "urdu_input_ids": enc_u["input_ids"].squeeze(0),
            "urdu_attention_mask": enc_u["attention_mask"].squeeze(0),
            "roman_input_ids": enc_r["input_ids"].squeeze(0),
            "roman_attention_mask": enc_r["attention_mask"].squeeze(0),
            "labels": torch.tensor(int(self.labels[idx]), dtype=torch.long),
        }
