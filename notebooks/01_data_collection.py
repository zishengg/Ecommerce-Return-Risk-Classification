import argparse
import os
import json
import random
import datetime
import requests
import pandas as pd
CATEGORIES = ["Electronics", "Clothing_Shoes_and_Jewelry"]
KEEP_RATE = 0.2
TARGET = 100000


BASE_URL = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
            "/resolve/main/raw/review_categories/{}.jsonl")

def reviews():
    random.seed(42)
    os.makedirs("data/sample", exist_ok=True)

    for category in CATEGORIES:
        print(f"\nStarting {category}...")
        rows = []
        lines_read = 0

        with requests.get(BASE_URL.format(category), stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                lines_read += 1

                if lines_read % 500000 == 0:
                    print(f"  read {lines_read:,} lines, kept {len(rows):,}")

                rec = json.loads(line)
                year = datetime.datetime.fromtimestamp(rec["timestamp"] / 1000).year

                if year in (2022, 2023) and random.random() < KEEP_RATE:
                    rows.append(rec)
                    if len(rows) >= TARGET:
                        break

        df = pd.DataFrame(rows)
        df["category"] = category
        out_path = f"data/sample/{category}_sample.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {out_path} with shape {df.shape}")


def metadata():
    reviews = pd.read_csv("data/processed/reviews_clean.csv", usecols=["parent_asin", "category"])

    BASE = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
            "/resolve/main/raw/meta_categories/meta_{}.jsonl")

    KEEP = ["parent_asin", "title", "main_category", "store", "average_rating", "rating_number", "price"]
    all_products = []

    for cat in CATEGORIES:
        needed = set(reviews.loc[reviews["category"] == cat, "parent_asin"].dropna())
        print(f"\n{cat}: need names for {len(needed):,} products")
        found, n = [], 0

        with requests.get(BASE.format(cat), stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                n += 1
                if n % 200000 == 0:
                    print(f"  read {n:,} products, found {len(found):,}")
                rec = json.loads(line)
                if rec.get("parent_asin") in needed:
                    found.append({k: rec.get(k) for k in KEEP})
                    needed.discard(rec["parent_asin"])
                    if not needed:
                        break

        print(f"  found {len(found):,}, not found {len(needed):,}")
        d = pd.DataFrame(found)
        d["category"] = cat
        all_products.append(d)

    pd.concat(all_products).to_csv("data/processed/products.csv", index=False)
    print("Saved data/processed/products.csv")


if __name__ == "__main__":
    actions = {"reviews": reviews, "metadata": metadata}
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
