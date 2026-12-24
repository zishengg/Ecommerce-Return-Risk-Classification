import os
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import f1_score, accuracy_score
from xgboost import XGBClassifier

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/processed/reviews_final.csv", low_memory=False)
df = df[df["label"].astype(str).str.strip().str.lower() != "residual"].copy()
df = df.dropna(subset=["label"]).reset_index(drop=True)


df["baseline_text"] = df["baseline_text"].fillna("").astype(str)
df["verified_purchase"] = (df["verified_purchase"].astype(str).str.strip().str.lower()
                           .isin(["true", "1", "yes"]).astype(int))
df["is_electronics"] = (df["category"].astype(str)
                        .str.contains("electronics", case=False, na=False).astype(int))
num_cols = ["review_length", "helpful_vote", "verified_purchase", "is_electronics"]
num = df[num_cols].apply(pd.to_numeric, errors="coerce")

le = LabelEncoder()
y = le.fit_transform(df["label"].astype(str))

Xt_tr, Xt_te, Xn_tr, Xn_te, y_train, y_test = train_test_split(
    df["baseline_text"], num, y, test_size=0.20, random_state=42, stratify=y)

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
Xn_tr = scaler.fit_transform(imputer.fit_transform(Xn_tr))
Xn_te = scaler.transform(imputer.transform(Xn_te))

tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=5)
X_train = hstack([tfidf.fit_transform(Xt_tr), csr_matrix(Xn_tr)]).tocsr()
X_test = hstack([tfidf.transform(Xt_te), csr_matrix(Xn_te)]).tocsr()

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        objective="multi:softprob",
        num_class=len(le.classes_),
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42
    )
}

rows = []
for name, model in models.items():
    print("Training", name)
    kwargs = {}
    if name == "XGBoost":
        kwargs["sample_weight"] = compute_sample_weight("balanced", y_train)
    model.fit(X_train, y_train, **kwargs)
    pred = model.predict(X_test)
    rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                 "Macro F1": f1_score(y_test, pred, average="macro"),
                 "Weighted F1": f1_score(y_test, pred, average="weighted")})
results = pd.DataFrame(rows)
results.to_csv("outputs/model_comparison.csv", index=False)
print(results.round(4).to_string(index=False))
