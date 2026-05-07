# =============================================================
# app.py  —  AI-Powered E-Commerce Customer Review Intelligence
# Nykaa Cosmetics Edition
#
# Run with:  streamlit run app.py
# =============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from PIL import Image
import io

# Local modules
from sentiment_engine   import load_and_preprocess, run_sentiment_analysis, sentiment_summary, monthly_trend
from complaint_detector import get_negative_reviews, top_complaints_summary
from chatbot_engine     import ReviewChatbot

# ----------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------
st.set_page_config(
    page_title="Review Intelligence Agent",
    page_icon="💄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------
# CUSTOM CSS  — Nykaa-inspired deep rose palette
# ----------------------------------------------------------
st.markdown("""
<style>
/* ── fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #2a1f25;
    background-color: #f7e6ed;
}

/* ── background ── */
.stApp {
    background: radial-gradient(circle at top left, #fef0f5 0%, #f5d9e3 30%, #ecc2d6 65%, #e2acc9 100%);
    color: #2a1f25;
}
.stApp::before {
    content: "";
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    background: radial-gradient(circle at 18% 25%, rgba(255, 255, 255, 0.45) 0%, transparent 35%),
                radial-gradient(circle at 82% 80%, rgba(217, 150, 175, 0.16) 0%, transparent 40%);
    pointer-events: none;
    z-index: -1;
}

/* ── sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f9d7e0 0%, #edd0d9 60%, #f6e4e9 100%);
    border-right: 1px solid #d49ab0;
}
section[data-testid="stSidebar"] * { color: #2a1f25 !important; }

/* ── metric cards ── */
div[data-testid="metric-container"] {
    background: rgba(255,255,255,0.92);
    border: 1px solid rgba(212, 140, 165, 0.35);
    border-radius: 16px;
    padding: 18px !important;
    backdrop-filter: blur(12px);
}
div[data-testid="metric-container"] label {
    color: #7e3a51 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
    color: #5f2437 !important;
    font-family: 'DM Serif Display', serif;
    font-size: 2rem !important;
}

/* ── headers ── */
h1 { font-family: 'DM Serif Display', serif !important; color: #6f2d46 !important; }
h2, h3 { font-family: 'DM Serif Display', serif !important; color: #7f3d55 !important; }

/* ── chat bubbles ── */
.chat-user {
    background: rgba(242, 199, 215, 0.75);
    border: 1px solid rgba(212, 140, 165, 0.55);
    border-radius: 18px 18px 4px 18px;
    padding: 12px 16px;
    margin: 8px 0 8px 20%;
    color: #2a1f25;
}
.chat-bot {
    background: rgba(255,255,255,0.95);
    border: 1px solid rgba(217, 150, 175, 0.45);
    border-radius: 18px 18px 18px 4px;
    padding: 12px 16px;
    margin: 8px 20% 8px 0;
    color: #2a1f25;
}
.chat-label-user { text-align:right; font-size:0.72rem; color:#7f3d55; margin-bottom:2px; }
.chat-label-bot  { font-size:0.72rem; color:#7f3d55; margin-bottom:2px; }

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid rgba(212, 140, 165, 0.45); }
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.72);
    border-radius: 8px 8px 0 0;
    color: #7f3d55 !important;
    border: 1px solid rgba(217, 150, 175, 0.3);
}
.stTabs [aria-selected="true"] {
    background: rgba(217, 150, 175, 0.28) !important;
    border-color: #c16a88 !important;
    color: #5f2437 !important;
}

/* ── expander ── */
details summary { color: #7f3d55 !important; }

/* ── text input ── */
.stTextInput input {
    background: rgba(255,255,255,0.94) !important;
    border: 1px solid rgba(212, 140, 165, 0.45) !important;
    border-radius: 10px !important;
    color: #2a1f25 !important;
}

/* ── button ── */
.stButton>button {
    background: linear-gradient(135deg, #c46b88, #8f3d5c) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700;
}
.stButton>button:hover { opacity: 0.94; }

/* ── selectbox ── */
.stSelectbox select, div[data-baseweb="select"] * { color: #2a1f25 !important; }

/* ── recommendation box ── */
.rec-box {
    background: rgba(255,255,255,0.95);
    border-left: 4px solid #c16a88;
    border-radius: 0 12px 12px 0;
    padding: 16px 20px;
    margin: 10px 0;
    color: #2a1f25;
}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------
# PLOTLY THEME HELPER
# ----------------------------------------------------------
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor ="rgba(0,0,0,0)",
    font_color   ="#2a1f25",
    font_family  ="DM Sans",
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)
PALETTE = ["#ff6b9d", "#e8a0b8", "#dc5078", "#a0204a", "#f5e8ef",
           "#c45c7a", "#7a1535", "#ff9aba", "#ffcedd", "#6b0a28"]

def hex_to_rgba(hex_color: str, alpha: float = 0.08) -> str:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 6:
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"
    return hex_color


# ----------------------------------------------------------
# DATA LOADING (cached so it only runs once)
# ----------------------------------------------------------
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "reviews.csv")

@st.cache_data(show_spinner=False)
def load_data():
    df = load_and_preprocess(DATA_PATH, max_rows=12000)
    df = run_sentiment_analysis(df)
    return df

@st.cache_data(show_spinner=False)
def get_complaints(_df):
    neg = get_negative_reviews(_df)
    return top_complaints_summary(neg), neg


# ----------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------
with st.sidebar:
    st.markdown("## 💄 Review Intelligence")
    st.markdown("**Nykaa Cosmetics Analytics**")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Dashboard", "📊 Sentiment Analysis", "📉 Trends",
         "🔍 Complaints", "🏷️ Brands", "🤖 AI Chatbot", "📋 Dataset"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("ℹ️ **Dataset:** Nykaa Top Brands Cosmetics Reviews")
    st.markdown("📌 Using first **12,000** rows")
    st.markdown("🧠 **Engine:** VADER Sentiment")


# ----------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------
with st.spinner("🔄 Loading and analysing reviews…"):
    df       = load_data()
    summary  = sentiment_summary(df)
    trend_df = monthly_trend(df)
    complaints_data, neg_df = get_complaints(df)


# ----------------------------------------------------------
# CHATBOT SINGLETON
# ----------------------------------------------------------
if "chatbot" not in st.session_state:
    st.session_state.chatbot = ReviewChatbot(summary, trend_df, complaints_data, df)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ===========================================================
# PAGE: DASHBOARD
# ===========================================================
if page == "🏠 Dashboard":
    st.markdown("# 💄 AI-Powered Review Intelligence Agent")
    st.markdown("**Nykaa Cosmetics · Customer Sentiment & Business Insights**")
    st.markdown("---")

    # KPI cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📋 Total Reviews",    f"{summary['total_reviews']:,}")
    c2.metric("😊 Positive",          f"{summary['positive_pct']}%", f"+{summary['positive_count']:,} reviews")
    c3.metric("😟 Negative",          f"{summary['negative_pct']}%", f"-{summary['negative_count']:,} reviews", delta_color="inverse")
    c4.metric("😐 Neutral",           f"{summary['neutral_pct']}%",  f"{summary['neutral_count']:,} reviews")

    st.markdown("---")

    col_left, col_right = st.columns([1, 1])

    # Sentiment pie chart
    with col_left:
        st.markdown("### 🥧 Sentiment Distribution")
        fig_pie = px.pie(
            names  = ["Positive", "Neutral", "Negative"],
            values = [summary["positive_count"], summary["neutral_count"], summary["negative_count"]],
            color_discrete_sequence = ["#ff6b9d", "#e8a0b8", "#a0204a"],
            hole = 0.42,
        )
        fig_pie.update_layout(**PLOTLY_LAYOUT, height=320)
        fig_pie.update_traces(textinfo="percent+label", textfont_size=13)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Top complaints bar
    with col_right:
        st.markdown("### 🔍 Top Complaint Categories")
        cats = complaints_data["top_categories"].head(8)
        fig_bar = px.bar(
            cats, x="Count", y="Complaint Category",
            orientation="h",
            color="Count",
            color_continuous_scale=["#7a1535", "#dc5078", "#ff6b9d"],
            text="Count",
        )
        fig_bar.update_layout(**PLOTLY_LAYOUT, height=320, coloraxis_showscale=False,
                              yaxis=dict(autorange="reversed"))
        fig_bar.update_traces(textposition="outside")
        st.plotly_chart(fig_bar, use_container_width=True)

    # Monthly trend
    st.markdown("### 📅 Monthly Sentiment Trend")
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=trend_df["Month"], y=trend_df["positive_pct"],
        name="Positive %", mode="lines+markers",
        line=dict(color="#ff6b9d", width=2.5), marker=dict(size=6)
    ))
    fig_trend.add_trace(go.Scatter(
        x=trend_df["Month"], y=trend_df["negative_pct"],
        name="Negative %", mode="lines+markers",
        line=dict(color="#a0204a", width=2.5, dash="dash"), marker=dict(size=6)
    ))
    fig_trend.add_trace(go.Scatter(
        x=trend_df["Month"], y=trend_df["neutral_pct"],
        name="Neutral %", mode="lines+markers",
        line=dict(color="#e8a0b8", width=2, dash="dot"), marker=dict(size=5)
    ))
    fig_trend.update_layout(**PLOTLY_LAYOUT, height=320,
                            xaxis_title="Month", yaxis_title="Percentage (%)",
                            hovermode="x unified")
    st.plotly_chart(fig_trend, use_container_width=True)

    # Business recommendations
    st.markdown("### 💼 Business Recommendations")
    recs = [
        ("📦 Packaging",          "Reinforce packaging standards to prevent leaks and breakage during transit."),
        ("🔬 Quality Control",    "Audit products flagged for skin reactions and poor efficacy claims."),
        ("🚚 Delivery Logistics", "Partner with premium courier services to cut delivery delays."),
        ("💰 Pricing Strategy",   "Introduce loyalty bundles to counter 'overpriced' perception."),
        ("🛡️ Authenticity",       "Display authenticity seals prominently; implement QR verification."),
        ("🤝 Customer Support",   "Speed up refund and return processing to build long-term trust."),
    ]
    r1, r2 = st.columns(2)
    for i, (title, body) in enumerate(recs):
        col = r1 if i % 2 == 0 else r2
        col.markdown(f'<div class="rec-box"><strong>{title}</strong><br>{body}</div>', unsafe_allow_html=True)


# ===========================================================
# PAGE: SENTIMENT ANALYSIS
# ===========================================================
elif page == "📊 Sentiment Analysis":
    st.markdown("# 📊 Sentiment Analysis")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["🥧 Distribution", "☁️ Word Cloud", "📄 Sample Reviews"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.pie(
                names  = ["Positive", "Neutral", "Negative"],
                values = [summary["positive_count"], summary["neutral_count"], summary["negative_count"]],
                color_discrete_sequence = PALETTE[:3],
                title  = "Sentiment Distribution",
                hole   = 0.4,
            )
            fig.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.histogram(
                df, x="sentiment_score", nbins=60,
                color_discrete_sequence=["#dc5078"],
                title="Distribution of Sentiment Scores"
            )
            fig2.add_vline(x=0.05, line_dash="dash", line_color="#ff6b9d", annotation_text="Positive threshold")
            fig2.add_vline(x=-0.05, line_dash="dash", line_color="#a0204a", annotation_text="Negative threshold")
            fig2.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig2, use_container_width=True)

        # Rating vs Sentiment
        st.markdown("#### ⭐ Rating vs Sentiment Score")
        avg_by_rating = df.groupby("review_rating")["sentiment_score"].mean().reset_index()
        fig3 = px.bar(
            avg_by_rating, x="review_rating", y="sentiment_score",
            color="sentiment_score",
            color_continuous_scale=["#a0204a", "#dc5078", "#ff6b9d"],
            labels={"review_rating": "Star Rating", "sentiment_score": "Avg Sentiment Score"},
            title="Average Sentiment Score by Star Rating"
        )
        fig3.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    with tab2:
        st.markdown("#### ☁️ Negative Review Word Cloud")
        if not neg_df.empty:
            neg_text = " ".join(neg_df["clean_text"].dropna().tolist())
            wc = WordCloud(
                width=900, height=400,
                background_color=None, mode="RGBA",
                colormap="RdPu",
                max_words=120,
                collocations=False,
            ).generate(neg_text)
            fig_wc, ax = plt.subplots(figsize=(11, 4.5))
            fig_wc.patch.set_alpha(0)
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig_wc)
        else:
            st.info("No negative reviews found.")

        st.markdown("#### ☁️ Positive Review Word Cloud")
        pos_df = df[df["sentiment_label"] == "Positive"]
        if not pos_df.empty:
            pos_text = " ".join(pos_df["clean_text"].dropna().tolist())
            wc2 = WordCloud(
                width=900, height=400,
                background_color=None, mode="RGBA",
                colormap="PuRd",
                max_words=120,
                collocations=False,
            ).generate(pos_text)
            fig_wc2, ax2 = plt.subplots(figsize=(11, 4.5))
            fig_wc2.patch.set_alpha(0)
            ax2.imshow(wc2, interpolation="bilinear")
            ax2.axis("off")
            st.pyplot(fig_wc2)

    with tab3:
        label_filter = st.selectbox("Filter by sentiment", ["All", "Positive", "Neutral", "Negative"])
        sample = df if label_filter == "All" else df[df["sentiment_label"] == label_filter]
        st.dataframe(
            sample[["brand_name", "review_title", "review_text", "review_rating",
                    "sentiment_label", "sentiment_score"]].head(30),
            use_container_width=True, height=450
        )


# ===========================================================
# PAGE: TRENDS
# ===========================================================
elif page == "📉 Trends":
    st.markdown("# 📉 Monthly Sentiment Trends")
    st.markdown("---")

    fig_t = go.Figure()
    for label, color in [("positive_pct","#ff6b9d"), ("negative_pct","#a0204a"), ("neutral_pct","#e8a0b8")]:
        name = label.replace("_pct","").capitalize() + " %"
        fig_t.add_trace(go.Scatter(
            x=trend_df["Month"], y=trend_df[label],
            name=name, mode="lines+markers",
            line=dict(color=color, width=2.5), marker=dict(size=7),
            fill="tozeroy", fillcolor=hex_to_rgba(color, 0.08)
        ))
    fig_t.update_layout(**PLOTLY_LAYOUT, height=420,
                        xaxis_title="Month", yaxis_title="Percentage (%)",
                        title="Monthly Sentiment % Over Time", hovermode="x unified")
    st.plotly_chart(fig_t, use_container_width=True)

    # Volume
    st.markdown("#### 📦 Monthly Review Volume")
    fig_vol = px.bar(
        trend_df, x="Month", y="Count",
        color="Count",
        color_continuous_scale=["#7a1535", "#ff6b9d"],
        title="Number of Reviews per Month"
    )
    fig_vol.update_layout(**PLOTLY_LAYOUT, coloraxis_showscale=False, height=320)
    st.plotly_chart(fig_vol, use_container_width=True)

    # Worst / best month callout
    col1, col2 = st.columns(2)
    worst_idx = trend_df["negative_pct"].idxmax()
    best_idx  = trend_df["positive_pct"].idxmax()
    col1.error(f"📉 **Worst Month:** {trend_df.loc[worst_idx,'Month']}  \n{trend_df.loc[worst_idx,'negative_pct']}% negative reviews")
    col2.success(f"📈 **Best Month:** {trend_df.loc[best_idx,'Month']}  \n{trend_df.loc[best_idx,'positive_pct']}% positive reviews")


# ===========================================================
# PAGE: COMPLAINTS
# ===========================================================
elif page == "🔍 Complaints":
    st.markdown("# 🔍 Customer Complaint Analysis")
    st.markdown(f"*Analysing **{len(neg_df):,}** negative reviews*")
    st.markdown("---")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 🏷️ Complaint Categories")
        cats = complaints_data["top_categories"]
        fig_c = px.bar(
            cats.head(10), x="Count", y="Complaint Category",
            orientation="h", color="Count",
            color_continuous_scale=["#7a1535","#ff6b9d"],
            text="Count",
        )
        fig_c.update_layout(**PLOTLY_LAYOUT, height=400, coloraxis_showscale=False,
                            yaxis=dict(autorange="reversed"))
        fig_c.update_traces(textposition="outside")
        st.plotly_chart(fig_c, use_container_width=True)

    with col2:
        st.markdown("#### 🔤 Top Negative Keywords")
        kw_df = pd.DataFrame(complaints_data["top_keywords"], columns=["Keyword", "Frequency"])
        fig_kw = px.bar(
            kw_df, x="Frequency", y="Keyword",
            orientation="h", color="Frequency",
            color_continuous_scale=["#a0204a","#ffcedd"],
            text="Frequency",
        )
        fig_kw.update_layout(**PLOTLY_LAYOUT, height=400, coloraxis_showscale=False,
                             yaxis=dict(autorange="reversed"))
        fig_kw.update_traces(textposition="outside")
        st.plotly_chart(fig_kw, use_container_width=True)

    st.markdown("#### 💡 Automated Insight")
    st.info(complaints_data["insight_text"])


# ===========================================================
# PAGE: BRANDS
# ===========================================================
elif page == "🏷️ Brands":
    st.markdown("# 🏷️ Brand Performance Analysis")
    st.markdown("---")

    brand_sentiment = (
        df.groupby("brand_name")["sentiment_score"].mean()
        .reset_index()
        .sort_values("sentiment_score", ascending=False)
        .rename(columns={"sentiment_score": "Avg Sentiment", "brand_name": "Brand"})
    )
    brand_counts = df["brand_name"].value_counts().reset_index()
    brand_counts.columns = ["Brand", "Review Count"]
    brand_data = brand_sentiment.merge(brand_counts, on="Brand")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### ⭐ Avg Sentiment Score by Brand")
        fig_b = px.bar(
            brand_data.head(15), x="Avg Sentiment", y="Brand",
            orientation="h", color="Avg Sentiment",
            color_continuous_scale=["#a0204a", "#dc5078", "#ff6b9d"],
            text=brand_data.head(15)["Avg Sentiment"].round(3),
        )
        fig_b.update_layout(**PLOTLY_LAYOUT, height=420, coloraxis_showscale=False,
                            yaxis=dict(autorange="reversed"))
        fig_b.update_traces(textposition="outside")
        st.plotly_chart(fig_b, use_container_width=True)

    with col2:
        st.markdown("#### 📋 Review Volume per Brand")
        fig_bc = px.pie(
            brand_data.head(12), names="Brand", values="Review Count",
            color_discrete_sequence=PALETTE,
            hole=0.35,
        )
        fig_bc.update_layout(**PLOTLY_LAYOUT, height=420)
        st.plotly_chart(fig_bc, use_container_width=True)

    st.markdown("#### 📊 Brand Comparison Table")
    st.dataframe(brand_data.style.format({"Avg Sentiment": "{:.3f}"}), use_container_width=True)


# ===========================================================
# PAGE: AI CHATBOT
# ===========================================================
elif page == "🤖 AI Chatbot":
    st.markdown("# 🤖 AI Business Intelligence Chatbot")
    st.markdown("*Ask anything about the review data — powered by local analytics engine*")
    st.markdown("---")

    # Chat history display
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown(
                '<div class="chat-bot"><strong>💄 ReviewBot</strong><br>'
                "Hello! I'm your Nykaa Review Intelligence Assistant. "
                "I've analysed the customer reviews and I'm ready to answer your business questions.<br><br>"
                "Try asking: <em>What are the top complaints?</em> or <em>Which month had worst sentiment?</em>"
                "</div>", unsafe_allow_html=True
            )
        for user_msg, bot_msg in st.session_state.chat_history:
            st.markdown(f'<div class="chat-label-user">You</div><div class="chat-user">{user_msg}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-label-bot">💄 ReviewBot</div><div class="chat-bot">{bot_msg}</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Input area
    with st.form("chat_form", clear_on_submit=True):
        col_inp, col_btn = st.columns([5, 1])
        user_input = col_inp.text_input(
            "Ask a question…",
            placeholder="e.g. What are the top complaints?",
            label_visibility="collapsed"
        )
        submitted = col_btn.form_submit_button("Send 💬")

    if submitted and user_input.strip():
        response = st.session_state.chatbot.chat(user_input.strip())
        st.session_state.chat_history.append((user_input.strip(), response))
        st.rerun()

    # Quick-ask buttons
    st.markdown("**⚡ Quick Questions:**")
    q_cols = st.columns(4)
    quick_questions = [
        "Overall sentiment?",
        "Top complaints?",
        "Worst month?",
        "Recommendations?",
    ]
    for i, q in enumerate(quick_questions):
        if q_cols[i].button(q, key=f"q{i}"):
            response = st.session_state.chatbot.chat(q)
            st.session_state.chat_history.append((q, response))
            st.rerun()

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()


# ===========================================================
# PAGE: DATASET
# ===========================================================
elif page == "📋 Dataset":
    st.markdown("# 📋 Dataset Preview")
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows",    f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Brands",  df["brand_name"].nunique())
    c4.metric("Date Range",
              f"{df['review_date'].min().strftime('%b %Y')} – {df['review_date'].max().strftime('%b %Y')}"
              if pd.notnull(df["review_date"].min()) else "N/A")

    st.markdown("#### 🔎 Filter & Explore")
    col_f1, col_f2 = st.columns(2)
    brand_options = ["All"] + sorted(df["brand_name"].dropna().unique().tolist())
    chosen_brand  = col_f1.selectbox("Brand", brand_options)
    chosen_label  = col_f2.selectbox("Sentiment", ["All", "Positive", "Neutral", "Negative"])

    view = df.copy()
    if chosen_brand != "All":
        view = view[view["brand_name"] == chosen_brand]
    if chosen_label != "All":
        view = view[view["sentiment_label"] == chosen_label]

    st.markdown(f"Showing **{min(len(view), 200):,}** of **{len(view):,}** rows")
    st.dataframe(
        view[["brand_name", "product_title", "review_title", "review_text",
              "review_rating", "review_date", "sentiment_label", "sentiment_score"]].head(200),
        use_container_width=True, height=480
    )

    with st.expander("📊 Column Info"):
        st.dataframe(
            pd.DataFrame({"Column": df.columns, "Non-Null": df.count().values, "Dtype": df.dtypes.values}),
            use_container_width=True
        )
