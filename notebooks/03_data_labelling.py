import re
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

df = pd.read_csv("data/processed/reviews_clean.csv", low_memory=False)
df["clean_text"] = df["clean_text"].fillna("")

analyser = SentimentIntensityAnalyzer()
df["sentiment"] = df["clean_text"].apply(lambda t: analyser.polarity_scores(t)["compound"])

shipping = [
    # late delivery
    "arrived late", "late delivery", "delivery was late", "arrived after", "took forever",
    "took weeks", "took a month", "took too long", "slow shipping", "shipping was slow",
    "shipping took", "delayed", "came too late", "days late", "weeks late", "week late",
    "month late", "too long to ship", "long to ship", "took a week", "took days",
    "weeks to arrive", "weeks to get", "months to arrive",
    # not received / lost
    "never arrived", "did not arrive", "didn t arrive", "never received", "did not receive",
    "didn t receive", "not delivered", "lost in transit", "got lost", "package was lost",
    "package got lost", "lost package", "never got", "didn t get my", "did not get my",
    "delivered to the wrong", "wrong address", "stolen",
    # damaged or opened in transit
    "damaged in shipping", "damaged during shipping", "arrived damaged", "damaged before",
    "arrived crushed", "package was damaged", "box was damaged", "box was crushed",
    "damaged box", "arrived open", "already opened", "arrived used", "arrived wrinkled",
    "came compressed", "misshapen when arrived", "came damaged", "received damaged",
    "damaged product", "arrived scratched", "arrived dented", "arrived dirty",
    "looked used", "scuffed", "box was open", "box was opened", "seal was broken",
    # wrong or missing items
    "wrong item", "sent wrong", "sent the wrong", "incorrect item", "incorrect merchandise",
    "missing item", "missing items", "missing part", "missing parts", "only received",
    "half my order", "came without", "without the brackets", "item was missing",
    "items were missing", "was missing from", "not in the box",
]

defect = {
    "Electronics": [
        "stopped working", "stop working", "doesn t work", "does not work", "did not work",
        "didn t work", "not working", "dead on arrival", "doa", "broke", "broken",
        "defective", "faulty", "malfunction", "overheat", "won t charge", "will not charge",
        "won t turn", "wouldn t turn", "will not turn on", "battery died", "short circuit",
        "stopped charging", "died", "quit working", "failed", "failure", "worked only",
        "only worked", "worked for a", "dead", "no power", "won t play", "won t work",
        "wouldn t work", "won t connect", "wouldn t connect", "not charging", "doesn t charge",
        "does not charge", "no sound", "no picture", "buzzing", "crackling", "cuts out",
        "disconnects", "keeps disconnecting", "keeps dropping", "not recognized", "went bad",
        "went out", "trash", "junk", "garbage", "useless", "fell out", "came loose",
        "stuck together", "froze", "freezes", "freezing", "unstable", "glitch", "won t pair",
        "sometimes they work", "sometimes work",
    ],
    "Clothing_Shoes_and_Jewelry": [
        "fell apart", "falling apart", "came apart", "coming apart", "ripped", "tore", "torn",
        "a tear", "has a tear", "unraveled", "unravels", "unglued", "came unglued",
        "zipper broke", "zipper broken", "broke", "broken", "defective", "faulty",
        "hole in", "holes in", "fell off", "came off", "cheaply made", "poor quality",
        "poorly made", "stopped working", "faded", "peeling", "metal reaction", "allergic",
        "rash", "turned green", "discolored", "tarnish", "tarnished", "stained", "shrunk",
        "shrank", "pilling", "pills", "fell out", "came loose", "failed", "trash", "junk",
        "garbage", "useless", "went bad", "seams split", "seam split", "split open",
        "stitching came", "stitching came out", "stitching fell",
    ],
}

mismatch = {
    "Electronics": [
        "not as described", "not as advertised", "false advertising", "misleading",
        "different from", "different than", "not compatible", "incompatible", "does not fit",
        "doesn t fit", "did not fit", "didn t fit", "wrong model", "wrong size",
        "wrong manual", "not the same", "looks nothing like", "fake", "counterfeit",
        "not what i expected", "not what i ordered", "smaller than", "larger than",
        "much smaller", "not noise cancelling", "not noise canceling", "not waterproof",
        "not water proof", "does not support", "doesn t support", "does not accept",
        "doesn t accept", "not as pictured", "doesn t match", "does not match",
        "very small", "very large", "too small", "too big", "too short", "too long",
        "not included",
    ],
    "Clothing_Shoes_and_Jewelry": [
        "too small", "too big", "too large", "too tight", "too loose", "too short",
        "too long", "too narrow", "too wide", "too snug", "too baggy", "too thin",
        "runs small", "runs large", "run small", "run large", "fits small", "fits big",
        "does not fit", "doesn t fit", "didn t fit", "did not fit", "poor fit",
        "to big", "to small", "so narrow", "very narrow", "very small", "very large",
        "very big", "very tight", "very short", "bit short", "a little short",
        "really long", "very long", "not true to size", "sizing is off", "sizing way off",
        "inconsistent sizing", "odd sizing", "size chart", "size up", "size down",
        "order a larger", "order larger", "smaller than", "bigger than", "small for",
        "big for", "tight for", "large for", "not as described", "not as pictured",
        "nothing like the picture", "looks nothing like", "not what i expected",
        "different color", "color is different", "color was different", "wrong color",
        "wrong size", "not black", "not the color", "not the same color", "misleading",
        "transparent", "see through", "skimpy", "bulky", "not waterproof",
        "doesn t match", "does not match",
    ],
}

def make_pattern(words):
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b")

ship_pat = make_pattern(shipping)
def_pat = {c: make_pattern(w) for c, w in defect.items()}
mis_pat = {c: make_pattern(w) for c, w in mismatch.items()}

def label_review(row):
    if row["rating"] >= 4 and row["sentiment"] >= -0.5:
        return "Low Risk"
    text, cat = row["clean_text"], row["category"]
    # Priority: Defect > Shipping > Mismatch
    if def_pat[cat].search(text):
        return "Product Defect Risk"
    if ship_pat.search(text):
        return "Shipping Issue Risk"
    if mis_pat[cat].search(text):
        return "Mismatch Risk"
    return "Residual"

df["label"] = df.apply(label_review, axis=1)
print(df["label"].value_counts())
print()
print(pd.crosstab(df["category"], df["label"]))

parts = []
for lab in df["label"].unique():
    sub = df[df["label"] == lab]
    parts.append(sub.sample(min(30, len(sub)), random_state=7))
check = pd.concat(parts)
check[["category", "rating", "sentiment", "label", "review"]].to_csv(
    "data/processed/label_check.csv", index=False)
print("\nSaved label_check.csv for manual checking")

reviews = df.rename(columns={"title": "review_title"})
products = pd.read_csv("data/processed/products.csv", low_memory=False)
products = products.rename(columns={
    "title": "product_name",
    "store": "brand_or_store",
    "price": "product_price",
    "average_rating": "product_avg_rating",
    "rating_number": "product_rating_count",
})

# One row per product (parent_asin + category) so the join does not create duplicates
products = products.drop_duplicates(subset=["parent_asin", "category"])
products = products[["parent_asin", "category", "product_name",
                     "brand_or_store", "product_price",
                     "product_avg_rating", "product_rating_count"]]

df = reviews.merge(products, on=["parent_asin", "category"], how="left", validate="many_to_one")

print("Reviews:", len(df))
print("Reviews with a product name:", df["product_name"].notna().sum(),
      f"({df['product_name'].notna().mean():.1%})")
print("Different products found:", df["parent_asin"].nunique())

first = ["category", "product_name", "parent_asin", "review", "rating",
         "sentiment", "label"]
rest = [c for c in df.columns if c not in first]
df = df[first + rest]
df.to_csv("data/processed/reviews_final.csv", index=False)
