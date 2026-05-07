# =============================================================
# sentiment_engine.py
# Handles all sentiment analysis using VADER
# =============================================================

import re
import string
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Built-in English stopwords — no internet download needed
STOP_WORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers","herself",
    "it","its","itself","they","them","their","theirs","themselves","what","which",
    "who","whom","this","that","these","those","am","is","are","was","were","be",
    "been","being","have","has","had","having","do","does","did","doing","a","an",
    "the","and","but","if","or","because","as","until","while","of","at","by","for",
    "with","about","against","between","into","through","during","before","after",
    "above","below","to","from","up","down","in","out","on","off","over","under",
    "again","further","then","once","here","there","when","where","why","how","all",
    "both","each","few","more","most","other","some","such","no","nor","not","only",
    "own","same","so","than","too","very","s","t","can","will","just","don","should",
    "now","d","ll","m","o","re","ve","y","ain","aren","couldn","didn","doesn","hadn",
    "hasn","haven","isn","ma","mightn","mustn","needn","shan","shouldn","wasn","weren",
    "won","wouldn","also","get","got","use","used","would","could","one","two","like",
    "even","well","back","still","way","take","good","made","time","product","using",
    "make","need","want","much","many","feel","think","really","great","love","nice"
}


# ----------------------------------------------------------
# TEXT CLEANING
# ----------------------------------------------------------
def clean_text(text: str) -> str:
    """Lowercase, remove punctuation/numbers/extra spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\d+", "", text)                       # remove numbers
    text = text.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()              # collapse spaces
    return text


def remove_stopwords(text: str) -> str:
    """Remove common English stopwords."""
    return " ".join(w for w in text.split() if w not in STOP_WORDS)


# ----------------------------------------------------------
# DATA LOADING & PREPROCESSING
# ----------------------------------------------------------
def load_and_preprocess(csv_path: str, max_rows: int = 12000) -> pd.DataFrame:
    """
    Load the Nykaa reviews CSV, keep first max_rows rows,
    clean text, parse dates, and return a tidy DataFrame.
    """
    df = pd.read_csv(csv_path, nrows=max_rows)

    # Drop rows missing essential columns
    df.dropna(subset=["review_text", "review_rating"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Clean review text
    df["clean_text"] = df["review_text"].apply(clean_text)
    df["clean_text_no_sw"] = df["clean_text"].apply(remove_stopwords)

    # Parse review date
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")
    df["year_month"] = df["review_date"].dt.to_period("M").astype(str)

    # Ensure numeric rating
    df["review_rating"] = pd.to_numeric(df["review_rating"], errors="coerce")

    return df


# ----------------------------------------------------------
# SENTIMENT CLASSIFICATION
# ----------------------------------------------------------
def run_sentiment_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply VADER sentiment to each review and add three columns:
      sentiment_score  — compound score in [-1, 1]
      sentiment_label  — Positive / Neutral / Negative
    """
    sia = SentimentIntensityAnalyzer()

    scores = df["clean_text"].apply(lambda t: sia.polarity_scores(t)["compound"])
    df["sentiment_score"] = scores

    def label(score):
        if score > 0.05:
            return "Positive"
        elif score < -0.05:
            return "Negative"
        else:
            return "Neutral"

    df["sentiment_label"] = df["sentiment_score"].apply(label)
    return df


# ----------------------------------------------------------
# SUMMARY STATISTICS
# ----------------------------------------------------------
def sentiment_summary(df: pd.DataFrame) -> dict:
    """Return high-level KPI stats as a dictionary."""
    total = len(df)
    counts = df["sentiment_label"].value_counts()

    positive  = counts.get("Positive", 0)
    negative  = counts.get("Negative", 0)
    neutral   = counts.get("Neutral",  0)

    return {
        "total_reviews":    total,
        "positive_count":   int(positive),
        "negative_count":   int(negative),
        "neutral_count":    int(neutral),
        "positive_pct":     round(positive / total * 100, 1),
        "negative_pct":     round(negative / total * 100, 1),
        "neutral_pct":      round(neutral  / total * 100, 1),
    }


# ----------------------------------------------------------
# MONTHLY TREND
# ----------------------------------------------------------
def monthly_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame with columns [year_month, positive_pct, negative_pct, neutral_pct, count]
    sorted by month.
    """
    grp = df.groupby("year_month")["sentiment_label"].value_counts().unstack(fill_value=0)

    # Ensure all label columns exist
    for col in ["Positive", "Negative", "Neutral"]:
        if col not in grp.columns:
            grp[col] = 0

    grp["total"]        = grp["Positive"] + grp["Negative"] + grp["Neutral"]
    grp["positive_pct"] = (grp["Positive"] / grp["total"] * 100).round(1)
    grp["negative_pct"] = (grp["Negative"] / grp["total"] * 100).round(1)
    grp["neutral_pct"]  = (grp["Neutral"]  / grp["total"] * 100).round(1)

    grp = grp.reset_index().rename(columns={"year_month": "Month", "total": "Count"})
    grp.sort_values("Month", inplace=True)
    return grp
