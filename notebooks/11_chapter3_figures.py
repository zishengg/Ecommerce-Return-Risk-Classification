from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

output = Path("outputs/figures")
output.mkdir(parents=True, exist_ok=True)


def exploration():
    PATH = "data/processed/reviews_final.csv"


    # Load only the columns needed 
    header = pd.read_csv(PATH, nrows=0).columns
    use = ["category", "rating", "label"]
    use += ["review_length"] if "review_length" in header else ["clean_text"]
    df = pd.read_csv(PATH, usecols=use, low_memory=False)
    if "review_length" not in df.columns:
        df["review_length"] = df["clean_text"].fillna("").astype(str).str.split().str.len()
    df["category"] = df["category"].str.replace("_", " ")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").round().astype("Int64")
    cats = sorted(df["category"].unique())

    print("Reviews:", len(df))
    print(df["category"].value_counts().to_string())

    # 3.3.3 Rating distribution 
    rows = []
    for name, sub in [("All reviews", df)] + [(c, df[df["category"] == c]) for c in cats]:
        counts = sub["rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
        for star, n in counts.items():
            rows.append({"Group": name, "Rating": int(star), "Reviews": int(n),
                         "Percent": round(100 * n / len(sub), 1)})
    rating = pd.DataFrame(rows)
    rating.to_csv("outputs/rating_distribution.csv", index=False)
    print("\n=== Rating distribution (count and percent) ===")
    print(rating.pivot(index="Rating", columns="Group", values=["Reviews", "Percent"]).to_string())

    pct = rating[rating["Group"].isin(cats)].pivot(index="Rating", columns="Group", values="Percent")
    ax = pct.plot(kind="bar", figsize=(8, 4.5), width=0.75, color=["#4C78A8", "#F58518"][:len(cats)])
    ax.set_xlabel("Star rating")
    ax.set_ylabel("Share of reviews (%)")
    ax.set_title("Rating distribution by product category")
    ax.legend(title="", frameon=False)
    plt.xticks(rotation=0)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig("outputs/figures/fig_3_3_rating_distribution.png", dpi=300, facecolor="white")
    plt.close()

    # 3.3.4 Review length (words in clean_text)
    def length_stats(s):
        return pd.Series({
            "Reviews": len(s), "Mean": round(s.mean(), 1), "Median": s.median(),
            "Minimum": s.min(), "Maximum": s.max(),
            "25th percentile": s.quantile(0.25), "75th percentile": s.quantile(0.75),
            "95th percentile": s.quantile(0.95),
            "Share under 6 words (%)": round(100 * (s < 6).mean(), 1)})

    groups = [("All reviews", df["review_length"])] + [(c, df.loc[df["category"] == c, "review_length"]) for c in cats]
    stats = pd.DataFrame({name: length_stats(s) for name, s in groups})
    stats.to_csv("outputs/review_length_stats.csv")
    print("\n=== Review length (words) ===")
    print(stats.to_string())

    by_label = df.groupby("label")["review_length"].agg(["count", "mean", "median"]).round(1)
    print("\n=== Review length by label (words) ===")
    print(by_label.to_string())

    cap = df["review_length"].quantile(0.99)
    bins = np.linspace(0, cap, 41)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c, col in zip(cats, ["#4C78A8", "#F58518"]):
        s = df.loc[df["category"] == c, "review_length"].clip(upper=cap)
        ax.hist(s, bins=bins, weights=np.ones(len(s)) * 100 / len(s), alpha=0.55, label=c, color=col)
    ax.set_xlabel(f"Review length (words, capped at the 99th percentile: {cap:.0f})")
    ax.set_ylabel("Share of reviews (%)")
    ax.set_title("Review length distribution by product category")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig("outputs/figures/fig_3_4_review_length.png", dpi=300, facecolor="white")
    plt.close()

    print("\nSaved: outputs/rating_distribution.csv, outputs/review_length_stats.csv")
    print("Saved: outputs/figures/fig_3_3_rating_distribution.png, fig_3_4_review_length.png")


def preprocessing():
    files = ["data/sample/Electronics_sample.csv",
             "data/sample/Clothing_Shoes_and_Jewelry_sample.csv"]
    raw = pd.concat([pd.read_csv(f, usecols=["title", "text"]) for f in files],
                    ignore_index=True)
    raw["raw_text"] = (raw["title"].fillna("") + ". " + raw["text"].fillna("")).str.strip()

    fin = pd.read_csv("data/processed/reviews_final.csv",
                      usecols=["review", "clean_text", "lemma_text"], low_memory=False)
    for c in ["review", "clean_text", "lemma_text"]:
        fin[c] = fin[c].fillna("").astype(str)

    def stats(series):
        words = series.str.lower().str.split()
        lengths = words.str.len()
        vocab = {w for ws in words for w in ws}
        return len(series), round(lengths.mean(), 1), int(lengths.median()), len(vocab)

    rows = [
        ("Raw reviews (title + text)",) + stats(raw["raw_text"]),
        ("After cleaning (clean_text)",) + stats(fin["clean_text"]),
        ("After stop-word removal + lemmatising (lemma_text)",) + stats(fin["lemma_text"]),
    ]
    table = pd.DataFrame(rows, columns=["Stage", "Reviews", "Avg words", "Median words", "Vocabulary size"])
    print(table.to_string(index=False))
    table.to_csv("outputs/preprocessing_comparison.csv", index=False)

    print("\nReviews removed (empty or duplicate):", len(raw) - len(fin))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    short = ["Raw", "Cleaned", "Lemmatised"]
    colors = ["#9E9E9E", "#4C78A8", "#2E7D32"]
    ax[0].bar(short, table["Avg words"], color=colors)
    ax[0].set_title("Average words per review")
    ax[1].bar(short, table["Vocabulary size"], color=colors)
    ax[1].set_title("Vocabulary size (unique words)")
    plt.tight_layout()
    plt.savefig("outputs/figures/preprocessing_comparison.png", dpi=200, facecolor="white")
    plt.close()


def labelling():
    colors = {'Low Risk': '#4C78A8', 'Residual': '#9D9D9D',
              'Product Defect Risk': '#F58518', 'Mismatch Risk': '#54A24B',
              'Shipping Issue Risk': '#B279A2'}

    # Figure 11: Final label distribution
    labels = list(colors)
    counts = pd.read_csv("data/processed/reviews_final.csv", usecols=["label"]).label.value_counts()
    counts = counts.reindex(labels, fill_value=0).to_numpy()
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(labels, counts, color=[colors[k] for k in labels])
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f'{n:,} ({n/sum(counts):.1%})' for n in counts], padding=5)
    ax.set_xlim(0, max(counts)*1.32)
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.set_xlabel('Number of reviews')
    ax.set_title('Final distribution of review labels')
    fig.tight_layout()
    fig.savefig(output / 'label_distribution.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Figure 12: Label tuning rounds
    history = pd.read_csv("history/label_rounds.csv")
    rounds = history["Round"]
    series = history[labels[1:]].to_dict("list")
    fig, ax = plt.subplots(figsize=(9, 5))
    for (label, values), marker in zip(series.items(), ['o', 's', '^', 'D']):
        ax.plot(rounds, values, marker=marker, color=colors[label], label=label, linewidth=2)
    ax.set_ylim(0, 40000)
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.set_ylabel('Number of reviews')
    ax.set_title('Changes in review label distribution across tuning rounds')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(output / 'label_tuning_rounds.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

if __name__ == "__main__":
    exploration()
    preprocessing()
    labelling()
