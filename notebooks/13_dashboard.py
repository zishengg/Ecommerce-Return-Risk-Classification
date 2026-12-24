import re
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.sparse import hstack, csr_matrix
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Return Risk Dashboard", layout="wide")

RISK = ["Product Defect Risk", "Shipping Issue Risk", "Mismatch Risk"]
COLORS = {"Low Risk": "#4CAF50", "Product Defect Risk": "#E53935",
          "Shipping Issue Risk": "#FB8C00", "Mismatch Risk": "#8E24AA",
          "Unclassified": "#9E9E9E"}
THRESH = 0.7

@st.cache_data
def performance():
    comp = pd.read_csv("outputs/model_comparison.csv")[["Model", "Accuracy", "Macro F1"]]
    comp["Model"] += " (baseline)"
    history = pd.read_csv("history/xgboost.csv").iloc[1:2]
    comp.loc[len(comp)] = ["Tuned XGBoost (historical)", *history.iloc[0, 1:]]
    report = pd.read_csv("outputs/final_classification_report.csv", index_col=0)
    comp.loc[len(comp)] = ["Final model", report.loc["accuracy", "precision"], report.loc["macro avg", "f1-score"]]
    per = report.loc[["Low Risk"] + RISK].rename_axis("Class").reset_index()
    per.columns = ["Class", "Precision", "Recall", "F1", "Test reviews"]
    per["Test reviews"] = per["Test reviews"].astype(int)
    return comp.round(3), per


EXAMPLES = {
    "(write your own)": "",
    "Defect: stopped working": "It stopped working after two days and the seller refused to give me a refund.",
    "Defect: negation": "The charger doesn't work and it gets very hot.",
    "Mismatch: sizing": "Runs very small, I had to return it for a bigger size.",
    "Shipping: damaged and late": "Arrived damaged and two weeks late.",
    "Low risk: happy": "Great product, fits perfectly and I love it.",
}


@st.cache_data
def load_data():
    d = pd.read_csv("data/processed/dashboard_data.csv")
    d["category"] = d["category"].str.replace("_", " ")
    d["product_name"] = d["product_name"].fillna("(name not found)").astype(str)
    d["is_risky"] = d["final_risk"].isin(RISK)
    d["risk_flag"] = d["risk_flag"].astype(str).str.lower().eq("true")
    return d


@st.cache_resource
def load_model():
    return joblib.load("models/best_model_v2.joblib")


# Clean text and preserve negations
STOP = set(stopwords.words("english")) - {"no", "not", "nor", "never"}
LEM = WordNetLemmatizer()
ANALYSER = SentimentIntensityAnalyzer()


def expand(t):
    t = t.lower().replace("’", "'")
    t = re.sub(r"\bwon't\b", "will not", t)
    t = re.sub(r"\bcan't\b", "can not", t)
    t = re.sub(r"\bcannot\b", "can not", t)
    t = re.sub(r"\bain't\b", "is not", t)
    t = re.sub(r"n't\b", " not", t)
    return t


def prepare(text):
    t = expand(text)
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"http\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    words = t.split()
    lemma = " ".join(LEM.lemmatize(w) for w in words if w not in STOP)
    return lemma, len(words)


def predict_review(text, is_electronics):
    b = load_model()
    lemma, n = prepare(text)
    num = pd.DataFrame([{"review_length": n, "helpful_vote": 0,
                         "verified_purchase": 1,
                         "is_electronics": int(is_electronics)}])[b["numeric_columns"]]
    X = hstack([b["tfidf"].transform([lemma]),
                csr_matrix(b["scaler"].transform(b["imputer"].transform(num)))]).tocsr()
    proba = b["model"].predict_proba(X)[0]
    return dict(zip(b["label_encoder"].classes_, proba))


data = load_data()

st.title("E-commerce Return Risk Dashboard")
st.caption("Risk categories come from keyword rules, reviews the rules could not classify "
           "are filled in by the ML model when its confidence is 0.7 or higher. "
           "Additional screening flags are separate and require manual review.")

# Sidebar filters
st.sidebar.header("Filters")
cats = ["All"] + sorted(data["category"].unique())
cat = st.sidebar.selectbox("Category", cats)
d = data if cat == "All" else data[data["category"] == cat]

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Top risky products", "Model performance", "Review checker"])

# Overview
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews", f"{len(d):,}")
    c2.metric("Risky reviews", f"{d['is_risky'].mean():.1%}")
    c3.metric("Products", f"{d['parent_asin'].nunique():,}")
    c4.metric("Added by ML model", f"{(d['source'] == 'ML model').sum():,}")

    dist = d.groupby(["category", "final_risk"]).size().reset_index(name="reviews")
    dist["share"] = dist["reviews"] / dist.groupby("category")["reviews"].transform("sum")

    left, right = st.columns(2)
    with left:
        fig = px.bar(dist, x="category", y="share", color="final_risk",
                     color_discrete_map=COLORS, title="Share of each risk class")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
    with right:
        risky = dist[dist["final_risk"].isin(RISK)]
        fig = px.bar(risky, x="category", y="reviews", color="final_risk",
                     barmode="group", color_discrete_map=COLORS,
                     title="Risky reviews by type")
        st.plotly_chart(fig, width="stretch")

    src = d["source"].value_counts().reset_index()
    src.columns = ["source", "reviews"]
    st.plotly_chart(px.bar(src, x="source", y="reviews",
                           title="How each review got its risk label"),
                    width="stretch")

# Top risky products
with tab2:
    st.subheader("Products with the highest share of risky reviews")
    col1, col2 = st.columns(2)
    min_reviews = col1.slider("Minimum reviews per product", 1, 30, 5)
    kinds = col2.multiselect("Risk types to count", RISK, default=RISK)

    d2 = d.copy()
    d2["is_risky"] = d2["final_risk"].isin(kinds)
    g = (d2.groupby(["category", "parent_asin", "product_name"])
           .agg(reviews=("is_risky", "size"), risky=("is_risky", "sum")).reset_index())
    g["risky_share"] = (g["risky"] / g["reviews"]).round(3)
    main = (d2[d2["is_risky"]].groupby(["category", "parent_asin"])["final_risk"]
            .agg(lambda s: s.value_counts().idxmax()).rename("main_risk").reset_index())
    g = g.merge(main, on=["category", "parent_asin"], how="left")
    g = g[g["reviews"] >= min_reviews].sort_values(["risky_share", "reviews"],
                                                   ascending=False)
    st.write(f"{len(g):,} products have at least {min_reviews} reviews.")

    top = g.head(15).copy()
    top["short_name"] = top["product_name"].str.slice(0, 60)
    if len(top):
        fig = px.bar(top.iloc[::-1], x="risky_share", y="short_name", orientation="h",
                     color="main_risk", color_discrete_map=COLORS,
                     hover_data=["reviews", "risky"], title="Top 15 riskiest products")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
    st.dataframe(g.head(100)[["product_name", "category", "reviews", "risky",
                              "risky_share", "main_risk"]], width="stretch")

# Model performance
with tab3:
    comp, per = performance()
    st.subheader("Model comparison (same 20% test set, Residual excluded)")
    fig = px.bar(comp, x="Macro F1", y="Model", orientation="h",
                 title="Macro F1 by model")
    fig.update_xaxes(range=[0, 1])
    fig.update_traces(texttemplate="%{x:.3f}", textposition="outside")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(comp, width="stretch", hide_index=True)

    st.subheader("Final model: results per class")
    long = per.melt(id_vars=["Class"], value_vars=["Precision", "Recall", "F1"],
                    var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Class", y="Score", color="Metric", barmode="group",
                 title="Precision, recall and F1 for each class")
    fig.update_yaxes(range=[0, 1.05])
    st.plotly_chart(fig, width="stretch")
    st.dataframe(per, width="stretch", hide_index=True)
    st.caption("Scores for classes with fewer test reviews may vary more across samples.")

    # Additional screening results
    with st.expander("Potential risk flags", expanded=False):
        st.subheader("Potential risks requiring manual review")
        st.caption("Secondary screening multiplies the three risk scores by five. "
                   "Flags are not verified risks or return predictions. Original classifications remain unchanged.")
        flagged = d[d["risk_flag"]].copy()
        st.metric("Additional flagged reviews", f"{len(flagged):,}")
        if flagged.empty:
            st.info("No additional flags for this category.")
        else:
            counts = flagged.groupby("potential_risk").size().reset_index(name="reviews")
            st.plotly_chart(px.bar(counts, x="potential_risk", y="reviews",
                                   color="potential_risk", color_discrete_map=COLORS), width="stretch")
            kinds = st.multiselect("Potential risk types", RISK, default=RISK, key="flag_types")
            shown = flagged[flagged["potential_risk"].isin(kinds)]
            st.caption("Selected-class probability is the original model output, not an adjusted confidence estimate.")
            st.dataframe(shown[["category", "product_name", "parent_asin", "review", "final_risk",
                                "potential_risk", "adjusted_confidence"]].rename(columns={
                                    "adjusted_confidence": "Original probability of flagged class"}),
                         width="stretch", hide_index=True)

# Review checker
with tab4:
    st.subheader("Check the risk of a single review")
    example = st.selectbox("Try an example", list(EXAMPLES.keys()))
    text = st.text_area("Paste a customer review", value=EXAMPLES[example],
                        height=150, key=f"text_{example}")
    is_elec = st.radio("Product category", ["Electronics", "Clothing, Shoes and Jewelry"],
                       horizontal=True) == "Electronics"

    if st.button("Predict risk") and text.strip():
        n_words = len(text.split())
        probs = predict_review(text, is_elec)
        best = max(probs, key=probs.get)
        sent = ANALYSER.polarity_scores(text)["compound"]

        # Check prediction safeguards
        if n_words < 4:
            st.warning("Too short to judge. Please write a full sentence about the problem.")
        elif best == "Low Risk" and sent <= -0.3:
            st.warning("Unclassified: the review sounds negative, but the model cannot "
                       "tell which risk type it is.")
        elif probs[best] >= THRESH:
            st.success(f"Predicted: {best} (confidence {probs[best]:.0%})")
        else:
            st.warning(f"Uncertain. Best guess: {best} ({probs[best]:.0%})")

        if 4 <= n_words < 6:
            st.info("Very short reviews are less reliable. Try a full sentence.")

        # Show a possible second risk
        if n_words >= 4:
            ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            second, p2 = ranked[1]
            if second in RISK and p2 >= 0.20:
                st.info(f"Also possible: {second} ({p2:.0%})")

        pf = pd.DataFrame({"Class": list(probs), "Probability": list(probs.values())})
        st.plotly_chart(px.bar(pf, x="Class", y="Probability", color="Class",
                               color_discrete_map=COLORS), width="stretch")
