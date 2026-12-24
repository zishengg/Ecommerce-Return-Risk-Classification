import os
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, f1_score, accuracy_score
from xgboost import XGBClassifier

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/processed/reviews_final.csv", low_memory=False)
df = df[df["label"].astype(str).str.strip().str.lower() != "residual"].copy()
df = df.dropna(subset=["label"]).reset_index(drop=True)


df["lemma_text"] = df["lemma_text"].fillna("").astype(str)
df["verified_purchase"] = (df["verified_purchase"].astype(str).str.strip().str.lower()
                           .isin(["true", "1", "yes"]).astype(int))
df["is_electronics"] = (df["category"].astype(str)
                        .str.contains("electronics", case=False, na=False).astype(int))
num_cols = ["review_length", "helpful_vote", "verified_purchase", "is_electronics"]
num = df[num_cols].apply(pd.to_numeric, errors="coerce")

le = LabelEncoder()
y = le.fit_transform(df["label"].astype(str))

Xt_tr, Xt_te, Xn_tr, Xn_te, y_train, y_test = train_test_split(
    df["lemma_text"], num, y, test_size=0.20, random_state=42, stratify=y)

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
Xn_tr = scaler.fit_transform(imputer.fit_transform(Xn_tr))
Xn_te = scaler.transform(imputer.transform(Xn_te))

tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=5)
X_train = hstack([tfidf.fit_transform(Xt_tr), csr_matrix(Xn_tr)]).tocsr()
X_test = hstack([tfidf.transform(Xt_te), csr_matrix(Xn_te)]).tocsr()

i_tr, i_val = train_test_split(np.arange(len(y_train)), test_size=0.15,
                               stratify=y_train, random_state=1)

w_balanced = compute_sample_weight("balanced", y_train)
weights = {"balanced": w_balanced, "sqrt_balanced": np.sqrt(w_balanced)}

def make_model(cfg):
    if cfg["model"] == "LR":
        return LogisticRegression(C=cfg["C"], max_iter=500)
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                         tree_method="hist", objective="multi:softprob",
                         num_class=len(le.classes_), eval_metric="mlogloss",
                         n_jobs=-1, random_state=42)

configs = []
for C in [0.5, 1, 3, 10]:
    for w in ["balanced", "sqrt_balanced"]:
        configs.append({"model": "LR", "C": C, "weights": w})
configs.append({"model": "XGB", "C": None, "weights": "sqrt_balanced"})

rows = []
for cfg in configs:
    m = make_model(cfg)
    m.fit(X_train[i_tr], y_train[i_tr], sample_weight=weights[cfg["weights"]][i_tr])
    f1 = f1_score(y_train[i_val], m.predict(X_train[i_val]), average="macro")
    rows.append({**cfg, "val_macro_f1": round(f1, 4)})
    print(cfg, "validation macro F1:", round(f1, 4))

tuning = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
tuning.to_csv("outputs/tuning_results.csv", index=False)
print("\n=== Tuning results (validation set) ===")
print(tuning.to_string(index=False))

best = tuning.iloc[0].to_dict()
print("\nBest setting:", best)
model = make_model(best)
model.fit(X_train, y_train, sample_weight=weights[best["weights"]])
pred = model.predict(X_test)

print("\n=== Final test result ===")
print(classification_report(y_test, pred, target_names=le.classes_, digits=3, zero_division=0))
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Macro F1:", round(f1_score(y_test, pred, average="macro"), 4))

joblib.dump({"model": model, "tfidf": tfidf, "imputer": imputer, "scaler": scaler,
             "label_encoder": le, "numeric_columns": num_cols,
             "target_column": "label", "text_column": "lemma_text",
             "excluded_features": ["rating", "sentiment"],
             "confidence_threshold": 0.7},
            "models/best_model_v2.joblib")
print("\nSaved models/best_model_v2.joblib")
