import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

bundle = joblib.load("models/best_model_v2.joblib")
model, tfidf = bundle["model"], bundle["tfidf"]
imputer, scaler = bundle["imputer"], bundle["scaler"]
le, num_cols = bundle["label_encoder"], bundle["numeric_columns"]

df = pd.read_csv("data/processed/reviews_final.csv", low_memory=False)
df = df[df["label"].astype(str).str.strip().str.lower() == "residual"].copy()
print("Residual reviews:", len(df))

df["lemma_text"] = df["lemma_text"].fillna("").astype(str)
df["verified_purchase"] = (df["verified_purchase"].astype(str).str.strip().str.lower()
                           .isin(["true", "1", "yes"]).astype(int))
df["is_electronics"] = (df["category"].astype(str)
                        .str.contains("electronics", case=False, na=False).astype(int))
num = df[num_cols].apply(pd.to_numeric, errors="coerce")

X = hstack([tfidf.transform(df["lemma_text"]),
            csr_matrix(scaler.transform(imputer.transform(num)))]).tocsr()

proba = model.predict_proba(X)
df["predicted"] = le.inverse_transform(proba.argmax(axis=1))
df["confidence"] = proba.max(axis=1).round(3)
df["confident"] = df["confidence"] >= 0.7


# Secondary screening; keep original probabilities and classifications
risk_idx = np.flatnonzero(le.classes_ != "Low Risk")
scores = proba.copy()
scores[:, risk_idx] *= 5
adjusted_idx = scores.argmax(axis=1)
df["adjusted_prediction"] = le.inverse_transform(adjusted_idx)
df["adjusted_confidence"] = proba[np.arange(len(df)), adjusted_idx]
df["risk_flag"] = ((df["adjusted_prediction"] != "Low Risk")
                   & ~((df["predicted"] != "Low Risk") & (df["confidence"] >= 0.7)))
df["potential_risk"] = df["adjusted_prediction"].where(df["risk_flag"], "")


print("\nWhat the model predicts for Residual reviews:")
print(df["predicted"].value_counts())
print()
print(pd.crosstab(df["category"], df["predicted"]))
print("\nConfident predictions (0.7 or above):", int(df["confident"].sum()))
print(df[df["confident"]]["predicted"].value_counts())

keep = [c for c in ["category", "product_name", "parent_asin", "review", "rating",
                    "predicted", "confidence", "confident", "adjusted_prediction",
                     "adjusted_confidence", "risk_flag", "potential_risk"] if c in df.columns]
df[keep].to_csv("data/processed/residual_predictions_v2.csv", index=False)

parts = []
for lab in df["predicted"].unique():
    if lab == "Low Risk":
        continue
    sub = df[df["predicted"] == lab]
    parts.append(sub.sample(min(20, len(sub)), random_state=5))
pd.concat(parts or [df.iloc[:0]])[["category", "predicted", "confidence", "review"]].to_csv(
    "data/processed/residual_check_v2.csv", index=False)
print("\nSaved residual_predictions_v2.csv and residual_check_v2.csv")
print("Additional potential risk flags:", int(df["risk_flag"].sum()))
print(df.loc[df["risk_flag"], "potential_risk"].value_counts())
