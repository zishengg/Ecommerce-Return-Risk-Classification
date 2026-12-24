from sklearn.metrics import ConfusionMatrixDisplay
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd

output = Path("outputs/figures")
output.mkdir(parents=True, exist_ok=True)
VALIDATION = Path("outputs/adjustment_validation")


def development():
    history = pd.read_csv("history/xgboost.csv")
    stages = history["Stage"]
    accuracy = history["Accuracy"]
    macro_f1 = history["Macro F1"]
    x = np.arange(len(stages))
    width = 0.32
    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width/2, accuracy, width, label='Accuracy', color='#4C78A8')
    bars2 = ax.bar(x + width/2, macro_f1, width, label='Macro F1-score', color='#F58518')
    ax.bar_label(bars1, fmt='%.3f', padding=4)
    ax.bar_label(bars2, fmt='%.3f', padding=4)
    ax.set_xticks(x, stages)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Performance score')
    ax.set_title('XGBoost performance across development stages')
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(output / 'xgboost_development.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def performance():
    report = pd.read_csv('outputs/final_classification_report.csv', index_col=0)
    labels = ['Low Risk', 'Product Defect Risk', 'Mismatch Risk', 'Shipping Issue Risk']
    report = report.loc[labels]
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (metric, name, color) in enumerate(zip(['precision', 'recall', 'f1-score'], ['Precision', 'Recall', 'F1-score'], ['#4C78A8', '#F58518', '#54A24B'])):
        bars = ax.bar(x + (i-1)*width, report[metric], width, label=name, color=color)
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
    ax.set_xticks(x, ['Low Risk', 'Product Defect\nRisk', 'Mismatch Risk', 'Shipping Issue\nRisk'])
    ax.set_ylabel('Performance score')
    ax.set_ylim(0, 1.16)
    ax.set_title('Classification performance across return-risk categories')
    ax.legend(loc='upper center', ncol=3, frameon=False)
    fig.tight_layout()


    fig.savefig(output / 'class_performance.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def confusion():
    matrix = pd.read_csv("outputs/final_confusion_matrix.csv", index_col=0)
    cm = matrix.to_numpy()
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    ConfusionMatrixDisplay(cm, display_labels=matrix.columns).plot(
        ax=ax[0], xticks_rotation=30, colorbar=False, values_format="d", cmap="Blues")
    ax[0].set_title("Final model: counts")
    ConfusionMatrixDisplay(cm_norm, display_labels=matrix.columns).plot(
        ax=ax[1], xticks_rotation=30, colorbar=False, values_format=".2f", cmap="Blues")
    ax[1].set_title("Final model: share of each true class")
    plt.tight_layout()
    plt.savefig("outputs/figures/final_confusion_matrix.png", dpi=200)
    plt.close()


def intervals():
    path = Path('outputs/final_f1_confidence_intervals.csv')
    if not path.exists():
        path = Path('outputs/final_f1_confidence_interval.csv')
    df = pd.read_csv(path).set_index('metric').loc[['Macro F1', 'Low Risk', 'Product Defect Risk', 'Mismatch Risk', 'Shipping Issue Risk']].reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, row in df.iterrows():
        v, lo, hi = row['F1'], row['95% low'], row['95% high']
        color = '#F58518' if i == 0 else '#4C78A8'
        ax.errorbar(v, i, xerr=[[v-lo], [hi-v]], fmt='o', color=color, capsize=5, markersize=7, linewidth=2)
        ax.text(v, i-0.18, f'{v:.3f}', ha='center', va='bottom', fontsize=10)
    ax.set_yticks(np.arange(len(df)), df['metric'])
    ax.set_ylim(len(df)-0.5, -0.6)
    ax.set_xlim(min(0.5, df["95% low"].min() - 0.02), 1.01)
    ax.set_xlabel('F1-score')
    ax.set_title('F1-scores with 95% bootstrap confidence intervals')
    ax.grid(axis='x', alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()


    fig.savefig(output / 'f1_confidence_intervals.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def importance():
    imp = pd.read_csv("outputs/feature_importance_top300.csv", keep_default_na=False)
    if imp.empty:
        print("Skipping Figure 17. This model has no tree importances.")
        return
    top = imp.head(20).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["importance"], color="#4C78A8")
    plt.title("Top 20 features (XGBoost importance)")
    plt.tight_layout()
    plt.savefig("outputs/figures/feature_importance.png", dpi=200)
    plt.close()


def benchmark():
    methods = ['Keyword rules', 'Original XGBoost', 'Original XGBoost\nConfidence ≥ 0.7', 'Adjusted screening', 'Adjusted screening\nConfidence ≥ 0.7']
    details = pd.read_csv(VALIDATION / "fresh_comparison_details.csv", usecols=["pool","label","human_label"])
    test = details[details.pool == "test split"]
    rules = (test.label == test.human_label).mean()
    comparison = pd.read_csv(VALIDATION / "fresh_comparison.csv").set_index(["Pool", "Method", "Cutoff"])
    rows = comparison.loc[[("test split", method, cutoff) for method in ("original", "adjusted") for cutoff in (0, .7)]]
    agreement = np.r_[rules, rows["Agreement covered"]] * 100
    coverage = np.r_[1., rows["Coverage"]] * 100
    y = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(9, 5))
    a = ax.barh(y-.18, agreement, .34, color='#4C78A8', label='Agreement')
    b = ax.barh(y+.18, coverage, .34, color='#F58518', label='Coverage')
    for bars in (a,b):
        ax.bar_label(bars, fmt='%.1f%%', padding=4, fontsize=10)
    ax.set_yticks(y, methods)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks(np.arange(0,101,20))
    ax.set_xlabel('Percentage (%)')
    ax.legend(loc='lower center', bbox_to_anchor=(.5,1.01), ncol=2, frameon=False)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x', alpha=.15)
    ax.set_axisbelow(True)
    fig.tight_layout()


    fig.savefig(output / 'benchmark_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


BLUE, ORANGE, GREEN, PURPLE, GREY = "#4c78a8", "#f58518", "#54a24b", "#b279a2", "#9e9e9e"
COLORS = [BLUE, ORANGE, GREEN, PURPLE, GREY]
RISK = ["Low Risk", "Product Defect Risk", "Mismatch Risk", "Shipping Issue Risk"]
SHORT = ["Low Risk", "Product Defect\nRisk", "Mismatch Risk", "Shipping Issue\nRisk"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
})


def save(fig, filename):
    fig.tight_layout(pad=1.5)
    fig.savefig(output / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", output / filename)


def group_bars(ax, labels, first, second, legends, fmt, ylim, ylabel):
    x = np.arange(len(labels))
    w = 0.34
    a = ax.bar(x - w / 2, first, w, color=BLUE, label=legends[0])
    b = ax.bar(x + w / 2, second, w, color=ORANGE, label=legends[1])
    for bars in (a, b):
        ax.bar_label(bars, labels=[fmt(v) for v in bars.datavalues], padding=4, fontsize=10)
    ax.set_xticks(x, labels)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.23)
    ax.legend(loc="upper right", fontsize=10)


def screening():
    # Figure 19: residual predictions before and after confidence filtering.
    pred = pd.read_csv("data/processed/residual_predictions_v2.csv", usecols=["category","predicted","confidence"])
    def counts(frame):
        return frame.predicted.value_counts().reindex(RISK, fill_value=0).to_numpy()

    all_predictions = counts(pred)
    accepted_predictions = counts(pred[pred.confidence >= .7])
    fig, ax = plt.subplots(figsize=(10, 5.1))
    group_bars(ax, SHORT, all_predictions, accepted_predictions,
               ["All predictions", "Confidence ≥ 0.7"],
               lambda v: f"{v:,.0f}", (0, max(all_predictions)*1.25), "Number of reviews")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title("Residual Review Predictions Before and After Confidence Filtering", pad=15)
    save(fig, "fig_19_residual_predictions.png")

    # Figure 20: additional benchmark on 40 Residual reviews, no confidence filter.
    results = pd.read_csv(VALIDATION / "fresh_comparison.csv")
    r = results[(results.Pool == "Residual") & (results.Cutoff == 0)].set_index("Method")
    scores = r.loc[["original","adjusted"], ["Agreement covered","Macro F1 covered","Risk detection rate"]].to_numpy()*100
    fig, ax = plt.subplots(figsize=(9, 5.1))
    group_bars(ax, ["Classification\nagreement", "Macro F1-score", "Risk detection\nrate"],
               *scores,
               ["Original XGBoost", "Adjusted screening (5×)"],
               lambda v: f"{v:.1f}%", (0, 120), "Score (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_title("Original and Adjusted Predictions on the Additional Residual Benchmark", pad=14)
    save(fig, "fig_20_residual_benchmark.png")

    # Figure 21: additional flags are separate from accepted classifications.
    flags = pd.read_csv("data/processed/dashboard_data.csv", usecols=["potential_risk"]).potential_risk
    flags = flags.value_counts().reindex([RISK[2], RISK[1], RISK[3]], fill_value=0).to_numpy()
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    bars = ax.bar(["Mismatch Risk", "Product Defect Risk", "Shipping Issue Risk"],
                  flags, color=[GREEN, ORANGE, PURPLE], width=0.55)
    ax.bar_label(bars, labels=[f"{v:,} ({v/max(1, flags.sum()):.1%})" for v in flags], padding=5)
    ax.set_ylim(0, max(1, max(flags)*1.22))
    ax.set_ylabel("Number of flagged reviews")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", alpha=0.23)
    ax.set_title("Distribution of Additional Potential Risk Flags", pad=14)
    save(fig, "fig_21_potential_risk_flags.png")

    # Figure 22: means from the engineered labels, not final dashboard labels.
    fig, ax = plt.subplots(figsize=(9.3, 5))
    reviews = pd.read_csv("data/processed/reviews_final.csv", usecols=["label", "review_length"])
    lengths = reviews.groupby("label").review_length.mean().loc[RISK + ["Residual"]]
    bars = ax.bar(SHORT + ["Residual"], lengths, color=COLORS, width=0.6)
    ax.bar_label(bars, fmt="%.1f", padding=5)
    ax.set_ylim(0, max(lengths)*1.2)
    ax.set_ylabel("Average review length (words)")
    ax.grid(axis="y", alpha=0.23)
    ax.set_title("Average Review Length by Engineered Risk Label", pad=14)
    save(fig, "fig_22_review_length_by_label.png")

    # Figure 23: normalise within each product category.
    electronics = counts(pred[pred.category == "Electronics"])
    clothing = counts(pred[pred.category == "Clothing_Shoes_and_Jewelry"])
    fig, ax = plt.subplots(figsize=(10, 5.3))
    group_bars(ax, SHORT, electronics / electronics.sum()*100,
               clothing / clothing.sum()*100,
               [f"Electronics (n = {electronics.sum():,})", f"Clothing, Shoes and Jewelry (n = {clothing.sum():,})"],
               lambda v: f"{v:.1f}%", (0, 105), "Share of Residual reviews (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_title("Residual Review Predictions by Product Category", pad=15)
    save(fig, "fig_23_residual_predictions_by_category.png")

    # Figure 24: development benchmark used to select the score multiplier.
    thresholds = pd.read_csv("outputs/threshold_experiment.csv")
    multipliers = sorted(thresholds.Multiplier.unique())
    def curves(pool):
        rows = thresholds[thresholds.Pool == pool].set_index("Multiplier")
        return rows.loc[multipliers, ["Agreement", "Macro F1", "Risk detection"]].to_numpy().T

    holdout, residual = curves("test split"), curves("Residual")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True)
    for ax, data, title in zip(axes, [holdout, residual],
                               ["Holdout benchmark (n = 60)", "Residual benchmark (n = 40)"]):
        for values, color, label in zip(data, [BLUE, ORANGE, GREEN],
                                        ["Agreement", "Macro F1-score", "Risk detection"]):
            ax.plot(multipliers, np.array(values)*100, color=color, marker="o",
                    linewidth=2.2, markersize=5, label=label)
        ax.axvline(5, color=GREY, linestyle="--", linewidth=1.2, alpha=0.8)
        ax.set_xticks(multipliers, [str(x) for x in multipliers], rotation=35)
        ax.set_xlim(0.85, 5.15)
        ax.set_ylim(0, 108)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_xlabel("Risk score multiplication factor")
        ax.set_title(title, fontsize=12)
        ax.grid(axis="y", alpha=0.23)
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("Score (%)")
    fig.suptitle("Effect of Risk Score Multiplication on the Initial Benchmark",
                 fontsize=15, fontweight="bold")
    save(fig, "fig_24_score_multiplier_experiment.png")

    # Figure 25: all 34,566 holdout reviews, before and after confidence filtering.
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.1), sharey=True)
    labels = ["Accuracy", "Macro F1-score", "Risk detection", "Low Risk false\npositive rate", "Coverage"]
    y = np.arange(len(labels))
    summary = pd.read_csv(VALIDATION / "holdout_summary.csv")
    results = summary[summary.Pool == "Full holdout"].set_index(["Cutoff","Method"])
    metrics = ["Accuracy covered","Macro F1 covered","Risk detection all","Low Risk false positive rate all","Coverage"]
    data = [results.loc[[(cut, "Original"), (cut, "Adjusted 5x")], metrics].to_numpy()*100 for cut in (0, .7)]
    for ax, (original, adjusted), title in zip(
            axes, data, ["Without confidence filtering", "Confidence ≥ 0.7"]):
        for offset, values, color, label in [
            (-0.18, original, BLUE, "Original"),
            (0.18, adjusted, ORANGE, "Adjusted (5×)"),
        ]:
            bars = ax.barh(y + offset, values, height=0.32, color=color, label=label)
            ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values],
                         padding=3, fontsize=9)
        ax.set_yticks(y, labels)
        ax.set_xlim(0, 122)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.set_title(title, fontsize=12, pad=12)
        ax.grid(axis="x", alpha=0.23)
        ax.set_xlabel("Score / rate (%)")
    axes[0].invert_yaxis()
    handles, labels_legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=2)
    fig.suptitle("Original and Adjusted Methods on the Full Holdout Test Set",
                 fontsize=15, fontweight="bold")
    save(fig, "fig_25_holdout_screening_comparison.png")

    # Figure 26: reference higher-risk reviews predicted as Low Risk.
    matrix = pd.read_csv("outputs/final_confusion_matrix.csv", index_col=0).loc[RISK[1:]]
    totals = matrix.sum(axis=1).to_numpy()
    missed = matrix["Low Risk"].to_numpy()
    rates = missed/totals*100
    fig, ax = plt.subplots(figsize=(9, 4.7))
    bars = ax.barh(RISK[1:], rates, color=[ORANGE, GREEN, PURPLE], height=0.55)
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{r:.2f}% ({m:,}/{n:,})"
                               for r, m, n in zip(rates, missed, totals)], padding=5)
    ax.set_xlim(0, max(43, max(rates)*1.6))
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xlabel("Share of reference reviews predicted as Low Risk (%)")
    ax.grid(axis="x", alpha=0.23)
    ax.set_title("Higher-Risk Reviews Incorrectly Classified as Low Risk", pad=14)
    save(fig, "fig_26_higher_risk_misclassification.png")

if __name__ == "__main__":
    development()
    performance()
    confusion()
    intervals()
    importance()
    benchmark()
    screening()
