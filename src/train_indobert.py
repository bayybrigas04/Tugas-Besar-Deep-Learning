"""
Fine-Tuned IndoBERT-base-p1 Replication for:
Richard et al. (2023), "Emotion Recognition Model using Product Review
from Indonesia Marketplace" (COSITE 2023, IEEE).

Ported from Replikasi_Paper_IndoBERT_PRDECT_ID.ipynb (Sections 1 & 6 — Tables IV & V):
  - Pre-trained model : indobenchmark/indobert-base-p1
  - Optimizer         : Adam
  - Learning rate     : 3e-6
  - Batch size        : 32
  - Epochs            : 4
  - Max length        : 256
  - Seed              : 42 (deterministic cuDNN)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from src.preprocessing import CONFIG, ID2LABEL, LABEL2ID, LABEL_LIST, load_and_prepare_dataset
except ImportError:
    from preprocessing import CONFIG, ID2LABEL, LABEL2ID, LABEL_LIST, load_and_prepare_dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ReviewDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int]) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {"text": self.texts[idx], "label": self.labels[idx]}


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        texts = [item["text"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        return encoded

    return collate


@torch.no_grad()
def evaluate_model(model, dataloader: DataLoader, device: torch.device) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for batch in dataloader:
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        outputs = model(**inputs, labels=labels)
        total_loss += outputs.loss.item() * labels.size(0)
        all_preds.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    label_indices = list(range(len(LABEL_LIST)))
    return {
        "loss": round(total_loss / len(all_labels), 4),
        "accuracy": round(float(accuracy_score(all_labels, all_preds)), 4),
        "precision_macro": round(
            float(precision_score(all_labels, all_preds, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(all_labels, all_preds, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(all_labels, all_preds, average="macro", zero_division=0)), 4
        ),
        "classification_report": classification_report(
            all_labels,
            all_preds,
            labels=label_indices,
            target_names=LABEL_LIST,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            all_labels, all_preds, labels=label_indices
        ).tolist(),
    }


def train_indobert(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    device: torch.device,
    model_name: str = CONFIG["model_name"],
    learning_rate: float = CONFIG["learning_rate"],
    batch_size: int = CONFIG["batch_size"],
    epochs: int = CONFIG["epochs"],
    max_length: int = CONFIG["max_length"],
    seed: int = CONFIG["seed"],
) -> Tuple[Dict[str, object], AutoModelForSequenceClassification, AutoTokenizer]:
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    collate_fn = make_collate_fn(tokenizer, max_length)
    g = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        ReviewDataset(tr_df["clean_text"].tolist(), tr_df["label"].tolist()),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=g,
    )
    val_loader = DataLoader(
        ReviewDataset(va_df["clean_text"].tolist(), va_df["label"].tolist()),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        ReviewDataset(te_df["clean_text"].tolist(), te_df["label"].tolist()),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = []
    best_val_f1, best_epoch, best_state = -1.0, 0, None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        total_train_loss = 0.0
        tr_preds: List[int] = []
        tr_labels: List[int] = []

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            optimizer.zero_grad()
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            outputs = model(**inputs, labels=labels)
            outputs.loss.backward()
            optimizer.step()

            total_train_loss += outputs.loss.item() * labels.size(0)
            tr_preds.extend(torch.argmax(outputs.logits.detach(), dim=-1).cpu().tolist())
            tr_labels.extend(labels.cpu().tolist())

        train_loss = total_train_loss / len(tr_labels)
        train_acc = float(accuracy_score(tr_labels, tr_preds))
        train_f1 = float(f1_score(tr_labels, tr_preds, average="macro", zero_division=0))
        val_metrics = evaluate_model(model, val_loader, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_acc, 4),
                "train_f1_macro": round(train_f1, 4),
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_macro": val_metrics["f1_macro"],
            }
        )

        print(
            f"Epoch {epoch}/{epochs} ({time.time() - ep_t0:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val F1: {val_metrics['f1_macro']:.4f}"
        )

        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_val = evaluate_model(model, val_loader, device)
    best_test = evaluate_model(model, test_loader, device)

    result = {
        "config": {
            "model_name": model_name,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epochs": epochs,
            "max_length": max_length,
            "seed": seed,
            "train_size": len(tr_df),
            "val_size": len(va_df),
            "test_size": len(te_df),
        },
        "history": history,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "best_test": best_test,
        "total_time_sec": round(time.time() - t0, 1),
    }
    return result, model, tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune IndoBERT-base-p1 on PRDECT-ID")
    parser.add_argument("--model-name", type=str, default=CONFIG["model_name"])
    parser.add_argument("--lr", type=float, default=CONFIG["learning_rate"])
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    parser.add_argument("--max-length", type=int, default=CONFIG["max_length"])
    parser.add_argument("--seed", type=int, default=CONFIG["seed"])
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--save-name", type=str, default="indobert_base_p1_lr3e6_bs32_ep4")
    parser.add_argument("--output-prefix", type=str, default="indobert_replication")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""
    print(f"Device : {device}{gpu_info}")
    print(
        f"Config : lr={args.lr}, bs={args.batch_size}, epochs={args.epochs}, "
        f"max_length={args.max_length}, seed={args.seed}"
    )

    _, train_df, val_df, test_df, _ = load_and_prepare_dataset(
        csv_path=root / "PRDECT-ID Dataset.csv",
        lexicon_path=root / "data" / "colloquial-indonesian-lexicon.csv",
        seed=args.seed,
    )
    print(f"Split  : train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    indobert_result, best_model, tokenizer = train_indobert(
        train_df,
        val_df,
        test_df,
        device=device,
        model_name=args.model_name,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_length=args.max_length,
        seed=args.seed,
    )

    print(
        f"\n>>> Selesai ({indobert_result['total_time_sec']}s) | "
        f"Best Epoch = {indobert_result['best_epoch']} | "
        f"Val Macro F1 = {indobert_result['best_val']['f1_macro']:.4f} | "
        f"Test Macro F1 = {indobert_result['best_test']['f1_macro']:.4f}"
    )

    if args.save_model:
        save_dir = root / "models" / args.save_name
        save_dir.mkdir(parents=True, exist_ok=True)
        best_model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        print(f"Saved best model checkpoint (epoch {indobert_result['best_epoch']}) to {save_dir}")

    out_path = results_dir / f"{args.output_prefix}.json"
    out_path.write_text(json.dumps(indobert_result, indent=2), encoding="utf-8")
    print(f"Saved IndoBERT results to {out_path}")


if __name__ == "__main__":
    main()
