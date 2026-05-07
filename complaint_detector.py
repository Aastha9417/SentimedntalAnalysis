# =============================================================
# complaint_detector.py
# Extracts top complaints from negative reviews using
# keyword frequency + n-gram analysis.
# =============================================================

import re
from collections import Counter
from typing import List, Tuple

import pandas as pd

# Built-in stopwords — no NLTK network download needed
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
    "now","d","ll","m","o","re","ve","y","also","get","got","use","used","would",
    "could","one","two","like","even","well","back","still","way","take","good",
    "made","time","product","using","make","need","want","much","many","feel",
    "think","really","great","love","nice","bought","buy","ordered","received"
}


def ngrams(words, n):
    """Simple n-gram generator."""
    return zip(*[words[i:] for i in range(n)])

# Domain-specific complaint keywords (cosmetics / beauty e-commerce)
COMPLAINT_CATEGORIES = {
    "packaging issue":   ["packaging", "broken", "leaked", "leaking", "damaged", "box", "seal", "unsealed", "tampered"],
    "fake / duplicate":  ["fake", "duplicate", "counterfeit", "original", "genuine", "authentic", "fraud"],
    "poor quality":      ["quality", "bad quality", "worst", "useless", "waste", "disappointed", "disappointing"],
    "skin reaction":     ["reaction", "rashes", "rash", "breakout", "irritation", "allergy", "allergic", "burning", "itchy"],
    "no result":         ["no result", "no difference", "no effect", "doesn't work", "did not work", "ineffective", "useless"],
    "overpriced":        ["overpriced", "expensive", "not worth", "waste of money", "costly", "price"],
    "delivery issue":    ["delivery", "delayed", "late", "shipping", "courier", "not received", "dispatch"],
    "refund issue":      ["refund", "return", "replacement", "exchange", "money back"],
    "wrong product":     ["wrong", "different product", "mismatch", "not as described", "incorrect"],
    "quantity less":     ["less quantity", "half full", "small", "tiny", "not enough", "quantity"],
}


def get_negative_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Filter only Negative-labelled reviews."""
    return df[df["sentiment_label"] == "Negative"].copy()


def extract_top_keywords(negative_df: pd.DataFrame, top_n: int = 20) -> List[Tuple[str, int]]:
    """Return top_n single-word frequencies from negative review text."""
    all_words = []
    for text in negative_df["clean_text"].dropna():
        words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 3]
        all_words.extend(words)
    return Counter(all_words).most_common(top_n)


def extract_top_bigrams(negative_df: pd.DataFrame, top_n: int = 15) -> List[Tuple[str, int]]:
    """Return top_n bigram phrases from negative reviews."""
    all_bigrams = []
    for text in negative_df["clean_text"].dropna():
        words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 2]
        all_bigrams.extend([" ".join(bg) for bg in ngrams(words, 2)])
    return Counter(all_bigrams).most_common(top_n)


def categorise_complaints(negative_df: pd.DataFrame) -> pd.DataFrame:
    """
    Map each complaint category to how many negative reviews
    contain at least one keyword for that category.
    Returns a DataFrame sorted by count descending.
    """
    combined_text = " ".join(negative_df["review_text"].dropna().str.lower().tolist())

    rows = []
    for category, keywords in COMPLAINT_CATEGORIES.items():
        count = sum(1 for _, row in negative_df.iterrows()
                    if any(kw in str(row.get("review_text", "")).lower() for kw in keywords))
        rows.append({"Complaint Category": category, "Count": count})

    result = pd.DataFrame(rows).sort_values("Count", ascending=False).reset_index(drop=True)
    return result


def top_complaints_summary(negative_df: pd.DataFrame) -> dict:
    """
    Returns:
      top_categories  — DataFrame of complaint categories + counts
      top_keywords    — list of (word, freq) tuples
      insight_text    — human-readable paragraph
    """
    top_categories = categorise_complaints(negative_df)
    top_kw         = extract_top_keywords(negative_df, top_n=10)

    # Build insight
    top5 = top_categories.head(5)
    lines = [f"• {row['Complaint Category'].title()} ({row['Count']} mentions)"
             for _, row in top5.iterrows() if row["Count"] > 0]

    insight = (
        f"Out of {len(negative_df)} negative reviews analysed, "
        f"the most frequently reported issues are:\n" + "\n".join(lines) +
        "\n\nRecommendation: Focus quality-control and customer-support efforts on these areas first."
    )

    return {
        "top_categories": top_categories,
        "top_keywords":   top_kw,
        "insight_text":   insight,
    }
