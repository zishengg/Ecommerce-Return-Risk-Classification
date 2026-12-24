import os
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")

os.makedirs("data/processed", exist_ok=True)

files = [
    "data/sample/Electronics_sample.csv",
    "data/sample/Clothing_Shoes_and_Jewelry_sample.csv",
]
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
print("Loaded:", df.shape)

df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")
df["review"] = (df["title"] + ". " + df["text"]).str.strip()

df = df[df["review"].str.len() > 5]
df = df.drop_duplicates(subset=["user_id", "parent_asin", "review"])
print("After removing empty and duplicate reviews:", df.shape)

def clean_text(t):
    t = t.lower()
    t = re.sub(r"<.*?>", " ", t)          # remove HTML tags
    t = re.sub(r"http\S+", " ", t)        # remove links
    t = re.sub(r"[^a-z\s]", " ", t)       # keep letters only
    t = re.sub(r"\s+", " ", t).strip()
    return t

df["clean_text"] = df["review"].apply(clean_text)

stop = set(stopwords.words("english")) - {"no", "not", "nor", "never"}
lemmatiser = WordNetLemmatizer()


def lemmatise(text, ignored):
    return " ".join(lemmatiser.lemmatize(w) for w in text.split() if w not in ignored)


def expand(t):
    t = t.lower().replace("’", "'")
    t = re.sub(r"\bwon't\b", "will not", t)
    t = re.sub(r"\bcan't\b", "can not", t)
    t = re.sub(r"\bcannot\b", "can not", t)
    t = re.sub(r"\bain't\b", "is not", t)
    t = re.sub(r"n't\b", " not", t)
    return t


# Keep contractions split for the baseline and keyword rules.
original_stop = stop - {"t"}
df["baseline_text"] = df["clean_text"].map(lambda t: lemmatise(t, original_stop))
df["lemma_text"] = df["review"].map(lambda t: lemmatise(clean_text(expand(t)), stop))
df["review_length"] = df["clean_text"].str.split().str.len()
df["date"] = pd.to_datetime(df["timestamp"], unit="ms")

df.to_csv("data/processed/reviews_clean.csv", index=False)
print("Saved:", df.shape)
print(df["category"].value_counts())
