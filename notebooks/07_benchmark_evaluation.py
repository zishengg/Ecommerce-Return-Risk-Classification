import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split


def sample():
    if any(Path("data/processed", f).exists() for f in ("benchmark_to_label.csv", "benchmark_key.csv")):
        raise FileExistsError("Initial benchmark exists. Use compare or archive both files first.")
    SEED = 11
    CLASSES = ["Low Risk", "Product Defect Risk", "Mismatch Risk", "Shipping Issue Risk"]

    b = joblib.load("models/best_model_v2.joblib")
    model, tfidf = b["model"], b["tfidf"]
    imputer, scaler = b["imputer"], b["scaler"]
    le, num_cols = b["label_encoder"], b["numeric_columns"]

    df = pd.read_csv("data/processed/reviews_final.csv", low_memory=False)
    df = df.dropna(subset=["label"]).reset_index(drop=True)
    df["lemma_text"] = df["lemma_text"].fillna("").astype(str)
    df["verified_purchase"] = (df["verified_purchase"].astype(str).str.strip().str.lower()
                               .isin(["true", "1", "yes"]).astype(int))
    df["is_electronics"] = (df["category"].astype(str)
                            .str.contains("electronics", case=False, na=False).astype(int))
    is_res = df["label"].astype(str).str.strip().str.lower() == "residual"

    # Rebuild the same held-out test split as in training (Residual excluded)
    lab = df[~is_res].reset_index(drop=True)
    y = le.transform(lab["label"].astype(str))
    _, idx_test = train_test_split(np.arange(len(lab)), test_size=0.20,
                                   random_state=42, stratify=y)
    test = lab.iloc[idx_test]

    # Pool 1: 15 held-out test reviews per class. Pool 2: 40 Residual reviews.
    parts = []
    for c in CLASSES:
        sub = test[test["label"] == c]
        parts.append(sub.sample(min(15, len(sub)), random_state=SEED))
    pool1 = pd.concat(parts).copy()
    pool1["pool"] = "test split"
    pool1["rule_label"] = pool1["label"]
    pool2 = df[is_res].sample(40, random_state=SEED).copy()
    pool2["pool"] = "Residual"
    pool2["rule_label"] = "No rule match"

    s = pd.concat([pool1, pool2]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["id"] = np.arange(1, len(s) + 1)

    num = s[num_cols].apply(pd.to_numeric, errors="coerce")
    X = hstack([tfidf.transform(s["lemma_text"]),
                csr_matrix(scaler.transform(imputer.transform(num)))]).tocsr()
    proba = model.predict_proba(X)
    s["model_pred"] = le.inverse_transform(proba.argmax(axis=1))
    s["confidence"] = proba.max(axis=1).round(3)

    for i, label in enumerate(le.classes_):
        s["prob_" + label] = proba[:, i]
    cols = ["prob_" + label for label in le.classes_]
    to_label = s[["id", "category", "review"]].copy()
    to_label["human_label"] = ""
    to_label.to_csv("data/processed/benchmark_to_label.csv", index=False)
    s[["id", "pool", "rule_label", "model_pred", "confidence"] + cols].to_csv(
        "data/processed/benchmark_key.csv", index=False)

    print("Reviews to label:", len(to_label))
    print("Open data/processed/benchmark_to_label.csv and fill the human_label column.")
    print("Allowed values: Low Risk, Product Defect Risk, Shipping Issue Risk, Mismatch Risk, Other")
    print("Do NOT open benchmark_key.csv until you have finished labelling.")


def compare():
    Path("outputs").mkdir(exist_ok=True)

    lab = pd.read_csv("data/processed/benchmark_to_label.csv")
    key = pd.read_csv("data/processed/benchmark_key.csv")
    df = lab.merge(key, on="id", validate="one_to_one")

    if len(df) != 100 or len(lab) != len(df) or len(key) != len(df):
        raise ValueError("Expected 100 matching IDs.")

    RISK = ["Product Defect Risk", "Shipping Issue Risk", "Mismatch Risk"]
    VALID = set(RISK + ["Low Risk", "Other"])

    df["human_label"] = df["human_label"].astype(str).str.strip()

    bad = df[~df["human_label"].isin(VALID)]

    if len(bad):
        print("Fix human_label for these ids:", bad["id"].tolist())
        raise SystemExit(1)

    df["rule_correct"] = df["rule_label"] == df["human_label"]
    df["model_correct"] = df["model_pred"] == df["human_label"]
    df["high_confidence"] = df["confidence"] >= 0.7

    rows = []

    for pool, group in [
        ("test split", "Test-split reviews"),
        ("Residual", "Residual reviews")
    ]:
        subset = df[df["pool"] == pool]
        confident = subset[subset["high_confidence"]]

        methods = [
            ("Keyword rules",
             subset if pool == "test split" else subset.iloc[:0],
             "rule_correct"),
            ("Model (all predictions)", subset, "model_correct"),
            ("Model (confidence >= 0.7)", confident, "model_correct")
        ]

        for method, covered, correct in methods:
            rows.append({
                "Group": group,
                "Method": method,
                "Reviews": len(subset),
                "Covered": len(covered),
                "Matches human label": int(covered[correct].sum())
            })

    out = pd.DataFrame(rows)

    out["Accuracy where covered"] = (
        out["Matches human label"] /
        out["Covered"].where(out["Covered"] > 0)
    ).round(2)

    print(out.to_string(index=False))
    out.to_csv("outputs/benchmark_results.csv", index=False)

    r = df[df["pool"] == "Residual"]
    hr = r[r["human_label"].isin(RISK)]

    print("\nResidual reviews judged risky:", len(hr))
    print("Flagged as risky:", int(hr["model_pred"].isin(RISK).sum()))
    print("Correct risk class:", int(hr["model_correct"].sum()))
    print("Flagged by keyword rules: 0")

    for pool in ["test split", "Residual"]:
        subset = df[df["pool"] == pool]

        print(f"\n--- {pool}: Confusion Matrix ---")
        print(pd.crosstab(
            subset["human_label"],
            subset["model_pred"],
            margins=True
        ).to_string())

        print(f"\n--- {pool}: Prediction Distribution ---")
        print(subset["model_pred"].value_counts())

        print(f"\n--- {pool}: Reference Label Distribution ---")
        print(subset["human_label"].value_counts())

    df.to_csv("outputs/benchmark_detailed.csv", index=False)

    df[~df["model_correct"]].to_csv(
        "outputs/benchmark_errors.csv", index=False
    )

    print("\nBenchmark results saved to outputs/")


if __name__ == "__main__":
    actions = {"sample": sample, "compare": compare}
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
