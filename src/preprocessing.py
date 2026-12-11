"""
Data preprocessing and dataset splitting pipeline replicating:
Richard et al. (2023), "Emotion Recognition Model using Product Review
from Indonesia Marketplace" (COSITE 2023, IEEE).

Ported from Replikasi_Paper_IndoBERT_PRDECT_ID.ipynb (Sections 1, 3, and 4):
  1. Tokenization
  2. Data Normalization (filtered Kamus Alay + e-commerce slang overrides)
  3. Data Cleaning (regex for URLs, non-ASCII, numeric reduplication,
     non-alphabetic symbols, character elongation, and extra whitespace)
  4. Undersampling to balance classes (matching minority class count)
  5. Stratified split into train / valid / test (80% / 10% / 10%)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

CONFIG = {
    "seed": 42,
    "model_name": "indobenchmark/indobert-base-p1",
    "learning_rate": 3e-6,
    "batch_size": 32,
    "epochs": 4,
    "max_length": 256,
    "train_ratio": 0.80,
    "val_ratio": 0.10,
    "test_ratio": 0.10,
}

# Consistent label order matching Table VI and Fig. 5 in the paper
LABEL_LIST = ["Sadness", "Anger", "Love", "Fear", "Happy"]
DISPLAY_LABELS = ["sadness", "anger", "love", "fear", "happiness"]
LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}

LEXICON_URL = (
    "https://raw.githubusercontent.com/nasalsabila/kamus-alay/master/"
    "colloquial-indonesian-lexicon.csv"
)

# Kata valid / domain e-commerce yang tidak boleh diubah oleh Kamus Alay
SLANG_BLOCKLIST = {
    "cd", "so", "to", "in", "it", "ps", "si", "minta", "kaya", "dah", "yah", "gw",
    "original", "ori", "fast", "packing", "recommended", "seller", "sellernya",
    "penjualnya", "respon", "ongkir", "retur", "ok", "oke", "good", "bad", "best",
}

SLANG_OVERRIDES: Dict[str, str] = {
    "yg": "yang", "ga": "tidak", "gak": "tidak", "gk": "tidak", "ngga": "tidak", "nggak": "tidak", "tdk": "tidak",
    "tp": "tapi", "tpi": "tapi", "jg": "juga", "jga": "juga", "dgn": "dengan", "dg": "dengan",
    "utk": "untuk", "tuk": "untuk", "krn": "karena", "krna": "karena", "karna": "karena",
    "sdh": "sudah", "udh": "sudah", "udah": "sudah", "uda": "sudah", "blm": "belum", "blom": "belum",
    "bgt": "banget", "bngt": "banget", "klo": "kalau", "kl": "kalau", "kalo": "kalau",
    "brg": "barang", "brng": "barang", "brgnya": "barangnya", "bgs": "bagus", "bgus": "bagus",
    "cepet": "cepat", "cpt": "cepat", "sampe": "sampai", "nyampe": "sampai", "smpe": "sampai",
    "dtg": "datang", "dtng": "datang", "dateng": "datang", "pake": "pakai", "pke": "pakai", "dipake": "dipakai",
    "bs": "bisa", "bsa": "bisa", "pdhl": "padahal", "bkn": "bukan", "cm": "cuma", "cma": "cuma", "cuman": "cuma",
    "dpt": "dapat", "dapet": "dapat", "pesen": "pesan", "psn": "pesan", "krm": "kirim",
    "bnyk": "banyak", "byk": "banyak", "hrg": "harga", "hrga": "harga", "prdk": "produk",
    "kwalitas": "kualitas", "komplen": "komplain", "komplin": "komplain", "seler": "seller",
    "makasih": "terima kasih", "makasi": "terima kasih", "trims": "terima kasih", "mksh": "terima kasih",
    "trimakasih": "terima kasih", "tq": "terima kasih", "thx": "terima kasih",
    "mantab": "mantap", "mantep": "mantap", "mantul": "mantap betul",
    "rekomen": "rekomendasi", "recomend": "rekomendasi", "recomended": "rekomendasi",
    "nyesel": "menyesal", "nyesal": "menyesal", "gabisa": "tidak bisa", "gakbisa": "tidak bisa",
    "gatau": "tidak tahu", "gtau": "tidak tahu", "bener": "benar", "bnr": "benar",
    "smoga": "semoga", "smg": "semoga", "aja": "saja", "lg": "lagi", "jd": "jadi", "jgn": "jangan",
    "dr": "dari", "dlm": "dalam", "sy": "saya", "aq": "aku", "gt": "begitu", "gtu": "begitu",
    "tokped": "tokopedia", "sdkt": "sedikit", "dikit": "sedikit", "org": "orang", "skali": "sekali",
    "paking": "packing",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
NON_ASCII_RE = re.compile(r"[^\x00-\x7F]+")
REDUPLICATION_RE = re.compile(r"\b([a-z]+)2\b")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
ELONGATION_RE = re.compile(r"(.)\1{2,}")
WHITESPACE_RE = re.compile(r"\s+")


def ensure_lexicon(lexicon_path: str | Path) -> Path:
    """Ensure the Kamus Alay CSV exists locally, downloading it if missing."""
    path = Path(lexicon_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(LEXICON_URL, timeout=60)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    return path


def build_slang_map(lexicon_path: str | Path) -> Dict[str, str]:
    """Load filtered Kamus Alay slang dictionary and merge e-commerce overrides."""
    path = ensure_lexicon(lexicon_path)
    slang_df = pd.read_csv(path).dropna(subset=["slang", "formal"])
    base_map = (
        slang_df.groupby("slang")["formal"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    slang_map = {
        str(k).strip().lower(): str(v).strip().lower()
        for k, v in base_map.items()
        if len(str(k).strip()) > 1 and str(k).strip().lower() not in SLANG_BLOCKLIST
    }
    slang_map.update(SLANG_OVERRIDES)
    return slang_map


def preprocess_text(text: str, slang_map: Dict[str, str]) -> str:
    """Pre-process a single Indonesian product review following Section III.C."""
    if not isinstance(text, str):
        return ""
    s = text.lower()
    s = URL_RE.sub(" ", s)
    s = NON_ASCII_RE.sub(" ", s)
    s = REDUPLICATION_RE.sub(r"\1 \1", s)
    s = NON_ALPHA_RE.sub(" ", s)

    tokens = []
    for tok in s.split():
        if tok in slang_map:
            tokens.append(slang_map[tok])
        else:
            c2 = ELONGATION_RE.sub(r"\1\1", tok)
            c1 = ELONGATION_RE.sub(r"\1", tok)
            tokens.append(slang_map.get(c2, slang_map.get(c1, c1)))

    return WHITESPACE_RE.sub(" ", " ".join(tokens)).strip()


def split_dataset(
    data: pd.DataFrame,
    seed: int = CONFIG["seed"],
    train_ratio: float = CONFIG["train_ratio"],
    val_ratio: float = CONFIG["val_ratio"],
    test_ratio: float = CONFIG["test_ratio"],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Undersample classes to minority count and split stratified 80/10/10."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    min_count = int(data["Emotion"].value_counts().min())
    balanced_df = (
        pd.concat(
            [g.sample(n=min_count, random_state=seed) for _, g in data.groupby("Emotion", sort=True)],
            ignore_index=True,
        )
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    train_df, temp_df = train_test_split(
        balanced_df,
        test_size=(1.0 - train_ratio),
        stratify=balanced_df["label"],
        random_state=seed,
    )
    rel_test = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test,
        stratify=temp_df["label"],
        random_state=seed,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def load_and_prepare_dataset(
    csv_path: str | Path,
    lexicon_path: str | Path,
    seed: int = CONFIG["seed"],
    train_ratio: float = CONFIG["train_ratio"],
    val_ratio: float = CONFIG["val_ratio"],
    test_ratio: float = CONFIG["test_ratio"],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Load PRDECT-ID dataset, apply text preprocessing, and produce balanced splits."""
    raw_df = pd.read_csv(csv_path)
    df = raw_df[["Customer Review", "Emotion"]].dropna().copy()
    df["label"] = df["Emotion"].map(LABEL2ID)
    assert df["label"].isna().sum() == 0, f"Unknown emotions found: {df['Emotion'].unique()}"
    df["label"] = df["label"].astype(int)

    slang_map = build_slang_map(lexicon_path)
    df["clean_text"] = df["Customer Review"].apply(lambda x: preprocess_text(x, slang_map))

    empty_mask = df["clean_text"].str.len() == 0
    if empty_mask.any():
        df.loc[empty_mask, "clean_text"] = (
            df.loc[empty_mask, "Customer Review"].str.lower().str.strip()
        )

    train_df, val_df, test_df = split_dataset(
        df,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    return df.reset_index(drop=True), train_df, val_df, test_df, slang_map


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    df, train_df, val_df, test_df, slang_map = load_and_prepare_dataset(
        csv_path=root / "PRDECT-ID Dataset.csv",
        lexicon_path=root / "data" / "colloquial-indonesian-lexicon.csv",
        seed=CONFIG["seed"],
    )
    print(f"Entri kamus slang aktif: {len(slang_map):,}")
    print(f"Full dataset shape     : {df.shape}")
    print(df["Emotion"].value_counts())
    print("\nContoh hasil preprocessing:")
    for emo in ["Anger", "Fear", "Love"]:
        row = df[df["Emotion"] == emo].sample(1, random_state=CONFIG["seed"]).iloc[0]
        print(f"[{emo}] RAW  : {row['Customer Review']}")
        print(f"[{emo}] CLEAN: {row['clean_text']}\n")

    print(f"Train : {len(train_df):4d} | {train_df['Emotion'].value_counts().to_dict()}")
    print(f"Valid : {len(val_df):4d} | {val_df['Emotion'].value_counts().to_dict()}")
    print(f"Test  : {len(test_df):4d} | {test_df['Emotion'].value_counts().to_dict()}")
