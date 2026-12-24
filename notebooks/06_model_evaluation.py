import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score)

b = joblib.load("models/best_model_v2.joblib")
model, tfidf = b["model"], b["tfidf"]
imputer, scaler = b["imputer"], b["scaler"]
le, num_cols = b["label_encoder"], b["numeric_columns"]

# Rebuild the same test set as in training (same filter, seed, and stratified split)
df = pd.read_csv("data/processed/reviews_final.csv", low_memory=False)
df = df[df["label"].astype(str).str.strip().str.lower() != "residual"]
df = df.dropna(subset=["label"]).reset_index(drop=True)
df["lemma_text"] = df["lemma_text"].fillna("").astype(str)
df["verified_purchase"] = (df["verified_purchase"].astype(str).str.strip().str.lower()
                           .isin(["true", "1", "yes"]).astype(int))
df["is_electronics"] = (df["category"].astype(str)
                        .str.contains("electronics", case=False, na=False).astype(int))
num = df[num_cols].apply(pd.to_numeric, errors="coerce")
y = le.transform(df["label"].astype(str))

_, idx_test = train_test_split(np.arange(len(df)), test_size=0.20,
                               random_state=42, stratify=y)
X_test = hstack([tfidf.transform(df["lemma_text"].iloc[idx_test]),
                 csr_matrix(scaler.transform(imputer.transform(num.iloc[idx_test])))]).tocsr()
y_test = y[idx_test]
pred = model.predict(X_test)

labels = np.arange(len(le.classes_))
print("Test reviews:", len(y_test))
print("Accuracy:", round(accuracy_score(y_test, pred), 4),
      "| Macro F1:", round(f1_score(y_test, pred, average="macro"), 4))

rep = classification_report(y_test, pred, target_names=le.classes_, digits=3,
                            zero_division=0, output_dict=True)
pd.DataFrame(rep).T.round(3).to_csv("outputs/final_classification_report.csv")
print(classification_report(y_test, pred, target_names=le.classes_, digits=3, zero_division=0))

cm = confusion_matrix(y_test, pred, labels=labels)
pd.DataFrame(cm, index=le.classes_, columns=le.classes_).to_csv("outputs/final_confusion_matrix.csv")

# Bootstrap over reviews with the fitted model held fixed.
rng = np.random.default_rng(42)
n = len(y_test)
boot = []
for _ in range(300):
    i = rng.integers(0, n, n)
    f = f1_score(y_test[i], pred[i], labels=labels, average=None, zero_division=0)
    boot.append(list(f) + [f.mean()])
boot = np.array(boot)
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
point = list(f1_score(y_test, pred, labels=labels, average=None)) + [f1_score(y_test, pred, average="macro")]
ci = pd.DataFrame({"metric": list(le.classes_) + ["Macro F1"], "F1": np.round(point, 3),
                   "95% low": lo.round(3), "95% high": hi.round(3)})
print("\nBootstrap 95% confidence intervals:")
print(ci.to_string(index=False))
ci.to_csv("outputs/final_f1_confidence_intervals.csv", index=False)

if not hasattr(model, "feature_importances_"):
    pd.DataFrame(columns=["feature","importance"]).to_csv("outputs/feature_importance_top300.csv", index=False)
else:
    names = np.array(list(tfidf.get_feature_names_out()) + num_cols)
    imp = pd.DataFrame({"feature": names, "importance": model.feature_importances_})
    imp = imp.sort_values("importance", ascending=False)
    imp.head(300).to_csv("outputs/feature_importance_top300.csv", index=False)
