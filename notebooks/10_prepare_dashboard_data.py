import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

THRESH = 0.7

bundle = joblib.load("models/best_model_v2.joblib")
model, tfidf = bundle["model"], bundle["tfidf"]
imputer, scaler = bundle["imputer"], bundle["scaler"]
le, num_cols = bundle["label_encoder"], bundle["numeric_columns"]

df = pd.read_csv("data/processed/reviews_final.csv", low_memory=False)
print("Reviews:", len(df))

# Same inputs as in training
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

# Final risk: keyword label if there is one, otherwise a confident model prediction
is_res = df["label"].astype(str).str.strip().str.lower() == "residual"
confident = df["confidence"] >= THRESH
df["final_risk"] = np.where(~is_res, df["label"],
                            np.where(confident, df["predicted"], "Unclassified"))
df["source"] = np.where(~is_res, "Keyword rules",
                        np.where(confident, "ML model", "Unclassified"))

# Secondary screening; keep original probabilities and classifications
risk_idx = np.flatnonzero(le.classes_ != "Low Risk")
scores = proba.copy()
scores[:, risk_idx] *= 5
adjusted_idx = scores.argmax(axis=1)
df["adjusted_prediction"] = le.inverse_transform(adjusted_idx)
df["adjusted_confidence"] = proba[np.arange(len(df)), adjusted_idx]
df["risk_flag"] = (is_res & (df["adjusted_prediction"] != "Low Risk")
                   & ~((df["predicted"] != "Low Risk") & (df["confidence"] >= 0.7)))
df["potential_risk"] = df["adjusted_prediction"].where(df["risk_flag"], "")

if "product_name" not in df.columns:
    df["product_name"] = np.nan
df["review"] = df["review"].astype(str).str.slice(0, 400)

keep = ["category", "parent_asin", "product_name", "review", "rating",
        "label", "predicted", "confidence", "final_risk", "source",
        "adjusted_prediction", "adjusted_confidence", "risk_flag", "potential_risk"]
df[keep].to_csv("data/processed/dashboard_data.csv", index=False)

print(df["final_risk"].value_counts())
print(df["source"].value_counts())
print("Saved data/processed/dashboard_data.csv")
print("Additional potential risk flags:", int(df["risk_flag"].sum()))
print(df.loc[df["risk_flag"], "potential_risk"].value_counts())
