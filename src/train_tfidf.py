"""
Baseline TF-IDF Replication for:
Richard et al. (2023), "Emotion Recognition Model using Product Review
from Indonesia Marketplace" (COSITE 2023, IEEE).

Ported from Replikasi_Paper_IndoBERT_PRDECT_ID.ipynb (Section 5 — Table III):
  - max_features: [50000, 100000, 150000]
  - ngram_range : [(1,1), (1,2), (1,3), (1,4), (1,5)]
  - Classifiers : MultinomialNB, LogisticRegression, LinearSVC
  - Best configuration selected strictly by Validation Macro F1, then evaluated on Test Set.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

try:
    from src.preprocessing import CONFIG, LABEL_LIST, load_and_prepare_dataset
except ImportError:
    from preprocessing import CONFIG, LABEL_LIST, load_and_prepare_dataset

MAX_FEATURES_LIST = [50000, 100000, 150000]
NGRAM_RANGES = [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)]


def run_tfidf_grid(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = CONFIG["seed"],
    text_col: str = "clean_text",
) -> dict:
    """Run Table III TF-IDF grid search across classifiers and select best by Validation F1."""
    classifiers = {
        "MultinomialNB": lambda: MultinomialNB(),
        "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=seed),
        "LinearSVC": lambda: LinearSVC(random_state=seed),
    }

    tfidf_results = {}
    for clf_name, clf_factory in classifiers.items():
        val_grid, test_grid = {}, {}
        best_val_f1, best_cfg, best_test_preds = -1.0, None, None

        for ng in NGRAM_RANGES:
            ng_key = f"{ng[0]}:{ng[1]}"
            val_grid[ng_key], test_grid[ng_key] = {}, {}

            for mf in MAX_FEATURES_LIST:
                vec = TfidfVectorizer(max_features=mf, ngram_range=ng)
                X_tr = vec.fit_transform(train_df[text_col])
                X_va = vec.transform(val_df[text_col])
                X_te = vec.transform(test_df[text_col])

                clf = clf_factory().fit(X_tr, train_df["label"])
                val_preds = clf.predict(X_va)
                test_preds = clf.predict(X_te)

                val_f1 = float(f1_score(val_df["label"], val_preds, average="macro"))
                test_f1 = float(f1_score(test_df["label"], test_preds, average="macro"))

                val_grid[ng_key][str(mf)] = round(val_f1, 4)
                test_grid[ng_key][str(mf)] = round(test_f1, 4)

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_cfg = {
                        "ngram_range": ng_key,
                        "max_features": mf,
                        "val_f1_macro": round(val_f1, 4),
                        "test_f1_macro": round(test_f1, 4),
                        "test_accuracy": round(float(accuracy_score(test_df["label"], test_preds)), 4),
                    }
                    best_test_preds = test_preds

        report_dict = classification_report(
            test_df["label"],
            best_test_preds,
            labels=list(range(len(LABEL_LIST))),
            target_names=LABEL_LIST,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(
            test_df["label"], best_test_preds, labels=list(range(len(LABEL_LIST)))
        ).tolist()

        tfidf_results[clf_name] = {
            "val_grid": val_grid,
            "test_grid": test_grid,
            "best_config": best_cfg,
            "best_test_report": report_dict,
            "best_test_confusion_matrix": cm,
        }

    return tfidf_results


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)

    _, train_df, val_df, test_df, _ = load_and_prepare_dataset(
        csv_path=root / "PRDECT-ID Dataset.csv",
        lexicon_path=root / "data" / "colloquial-indonesian-lexicon.csv",
        seed=CONFIG["seed"],
    )

    print(f"Dataset split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    tfidf_results = run_tfidf_grid(train_df, val_df, test_df, seed=CONFIG["seed"])

    for clf_name, res in tfidf_results.items():
        print(f"\n=== TF-IDF + {clf_name} (Validation F1 — Format Table III) ===")
        print(pd.DataFrame(res["val_grid"]).T.to_string())
        print("Best (by Val F1):", res["best_config"])

    best_tfidf_clf = max(
        tfidf_results, key=lambda k: tfidf_results[k]["best_config"]["val_f1_macro"]
    )
    best_tfidf_cfg = tfidf_results[best_tfidf_clf]["best_config"]
    print(
        f"\n>>> Baseline TF-IDF terbaik: {best_tfidf_clf} "
        f"({best_tfidf_cfg['ngram_range']}, mf={best_tfidf_cfg['max_features']}) | "
        f"Val F1 = {best_tfidf_cfg['val_f1_macro']:.4f} | "
        f"Test F1 = {best_tfidf_cfg['test_f1_macro']:.4f}"
    )

    out_json = results_dir / "tfidf_results.json"
    out_json.write_text(json.dumps(tfidf_results, indent=2), encoding="utf-8")
    pd.DataFrame(tfidf_results[best_tfidf_clf]["val_grid"]).T.to_csv(
        results_dir / "tfidf_table3_val.csv"
    )
    pd.DataFrame(tfidf_results[best_tfidf_clf]["test_grid"]).T.to_csv(
        results_dir / "tfidf_table3_test.csv"
    )
    print(f"Saved TF-IDF results to {out_json}")


if __name__ == "__main__":
    main()
