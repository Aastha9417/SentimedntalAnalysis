# =============================================================
# chatbot_engine.py — UPDATED VERSION
# =============================================================

import re
import pandas as pd
from typing import Optional


class ReviewChatbot:
    def __init__(self, summary: dict, trend_df, complaints: dict, df: Optional[pd.DataFrame] = None):
        self.summary      = summary
        self.trend_df     = trend_df
        self.complaints   = complaints
        self.df           = df
        self.history      = []
        self._worst_month   = self._find_worst_month()
        self._best_month    = self._find_best_month()
        self._top_complaint = self._find_top_complaint()
        self._top_brand     = self._find_top_brand()
        self._top_products  = self._find_top_products()

    def _find_worst_month(self) -> str:
        if self.trend_df is None or self.trend_df.empty:
            return "N/A"
        idx = self.trend_df["negative_pct"].idxmax()
        row = self.trend_df.loc[idx]
        return f"{row['Month']} ({row['negative_pct']}% negative)"

    def _find_best_month(self) -> str:
        if self.trend_df is None or self.trend_df.empty:
            return "N/A"
        idx = self.trend_df["positive_pct"].idxmax()
        row = self.trend_df.loc[idx]
        return f"{row['Month']} ({row['positive_pct']}% positive)"

    def _find_top_complaint(self) -> str:
        cats = self.complaints.get("top_categories")
        if cats is None or cats.empty:
            return "N/A"
        return cats.iloc[0]["Complaint Category"]

    def _find_top_brand(self) -> str:
        if self.df is None or self.df.empty or "brand_name" not in self.df.columns:
            return "N/A"
        brand_scores = self.df.groupby("brand_name")["sentiment_score"].mean()
        if brand_scores.empty:
            return "N/A"
        return brand_scores.idxmax()

    def _find_top_products(self) -> list[str]:
        if self.df is None or self.df.empty or "product_title" not in self.df.columns:
            return []
        prod_stats = (
            self.df.groupby("product_title")
                .agg(review_count=("review_text", "count"), avg_sentiment=("sentiment_score", "mean"))
                .reset_index()
        )
        top_products = (
            prod_stats[prod_stats["review_count"] >= 10]
                .sort_values(["avg_sentiment", "review_count"], ascending=False)
                .head(3)
        )
        if top_products.empty:
            top_products = prod_stats.sort_values(["avg_sentiment", "review_count"], ascending=False).head(3)
        return top_products["product_title"].astype(str).tolist()

    def _detect_intent(self, msg: str) -> Optional[str]:
        msg = msg.lower()
        patterns = {
            "overall_sentiment": [
                "overall sentiment", "general sentiment", "how are customers feeling",
                "how do customers feel", "customer mood", "satisfaction", "overall review",
                "what do customers think", "are customers happy", "review summary",
                "how is the response", "customer feedback", "how do people feel",
                "what is the sentiment", "sentiment overview"
            ],
            "ratio": [
                "ratio", "positive vs negative", "positive negative", "breakdown",
                "distribution", "split", "percentage", "how many positive", "how many negative",
                "positive percent", "negative percent", "what percent", "show numbers",
                "review numbers", "count"
            ],
            "complaints": [
                "complaint", "issue", "problem", "common issue", "top issue",
                "what do customers complain", "negative feedback", "pain point",
                "what is wrong", "bad reviews", "negative reviews", "what went wrong",
                "worst feedback", "customer problems", "common problem", "frequent issue",
                "top complaints", "main complaints", "what are the complaints"
            ],
            "worst_month": [
                "worst month", "bad month", "lowest month", "most negative month",
                "which month worst", "poorest month", "month with worst",
                "when was it bad", "most complaints month", "highest negative month"
            ],
            "best_month": [
                "best month", "highest month", "most positive month", "top month",
                "when was it good", "best performing month", "month with best",
                "most positive", "happiest month"
            ],
            "recommendations": [
                "recommend", "suggestion", "improve", "improvement", "what should",
                "advice", "action", "strategy", "business tip", "how to fix",
                "what to do", "how can we improve", "solution", "fix the problem",
                "business improvement", "what changes", "steps to improve"
            ],
            "trend": [
                "trend", "monthly", "over time", "timeline", "month by month", "progress",
                "how has it changed", "sentiment over time", "monthly trend",
                "historical", "past reviews", "review history"
            ],
            "total": [
                "total review", "how many review", "count review", "number of review",
                "total count", "size", "how many total", "dataset size",
                "total number", "review count", "how big"
            ],
            "brand": [
                "brand", "top brand", "best brand", "which brand", "brand performance",
                "brand analysis", "brand comparison", "which brands", "all brands"
            ],
            "top_products": [
                "top product", "best product", "popular product", "which product",
                "product performance", "top products", "what are the top",
                "best selling", "most reviewed product", "highest rated product",
                "what products", "product ranking", "product list"
            ],
            "rating": [
                "rating", "star", "score", "average rating", "star rating",
                "how many stars", "average score", "review score", "rated"
            ],
            "positive_reviews": [
                "positive review", "good review", "happy customer", "satisfied customer",
                "what do people love", "what customers like", "good feedback",
                "what is working", "what is good", "positive feedback"
            ],
            "negative_reviews": [
                "negative review", "bad review", "unhappy customer", "dissatisfied",
                "angry customer", "worst review", "one star", "low rating review"
            ],
            "help": [
                "help", "what can you do", "options", "what can i ask", "commands",
                "menu", "list of questions", "what to ask", "guide"
            ],
        }
        best_intent = None
        best_score = 0
        for intent, keywords in patterns.items():
            score = sum(1 for kw in keywords if kw in msg)
            if score > best_score:
                best_score = score
                best_intent = intent
        return best_intent

    def _respond(self, intent: str) -> str:
        s = self.summary

        if intent == "overall_sentiment":
            dominant = max(
                [("Positive", s["positive_pct"]),
                 ("Negative", s["negative_pct"]),
                 ("Neutral",  s["neutral_pct"])],
                key=lambda x: x[1]
            )
            return (
                f"📊 **Overall Customer Sentiment**\n\n"
                f"Based on {s['total_reviews']:,} reviews, the dominant sentiment is "
                f"**{dominant[0]}** at **{dominant[1]}%**.\n\n"
                f"• 😊 Positive: {s['positive_pct']}%\n"
                f"• 😐 Neutral:  {s['neutral_pct']}%\n"
                f"• 😟 Negative: {s['negative_pct']}%\n\n"
                f"This dataset gives a clear view of customer perception across Nykaa cosmetics."
            )

        elif intent == "ratio":
            return (
                f"📈 **Sentiment Breakdown**\n\n"
                f"• 😊 Positive: {s['positive_count']:,} reviews ({s['positive_pct']}%)\n"
                f"• 😐 Neutral:  {s['neutral_count']:,} reviews ({s['neutral_pct']}%)\n"
                f"• 😟 Negative: {s['negative_count']:,} reviews ({s['negative_pct']}%)\n\n"
                f"Total analysed: **{s['total_reviews']:,} reviews**"
            )

        elif intent == "complaints":
            cats = self.complaints.get("top_categories")
            if cats is None or cats.empty:
                return "No complaint data available."
            lines = "\n".join(
                f"{i+1}. **{row['Complaint Category'].title()}** — {row['Count']} mentions"
                for i, (_, row) in enumerate(cats.head(5).iterrows()) if row["Count"] > 0
            )
            return (
                f"🔍 **Top Customer Complaints**\n\n{lines}\n\n"
                f"💡 Tip: Addressing these pain points can significantly improve review scores."
            )

        elif intent == "worst_month":
            return (
                f"📉 **Worst Performing Month**\n\n"
                f"The month with the highest negative sentiment was:\n"
                f"**{self._worst_month}**\n\n"
                f"Consider investigating product/service issues during this period."
            )

        elif intent == "best_month":
            return (
                f"📈 **Best Performing Month**\n\n"
                f"The month with the highest positive sentiment was:\n"
                f"**{self._best_month}**\n\n"
                f"Study what went right during this period and replicate it!"
            )

        elif intent == "recommendations":
            return (
                "💼 **Business Improvement Recommendations**\n\n"
                f"Based on the data, here are actionable steps:\n\n"
                f"1. 📦 **Packaging** — Strengthen packaging to prevent damage during shipping.\n"
                f"2. 🔬 **Quality Control** — Review products flagged for skin reactions or poor efficacy.\n"
                f"3. 🚚 **Logistics** — Partner with reliable couriers to reduce delivery delays.\n"
                f"4. 💰 **Pricing** — Offer bundle deals to address 'overpriced' sentiment.\n"
                f"5. 🛡️ **Authenticity** — Improve anti-counterfeit measures and highlight verification.\n"
                f"6. 🤝 **Customer Support** — Faster refund/return processing improves trust.\n\n"
                f"🎯 Priority focus: **{self._top_complaint.title()}**"
            )

        elif intent == "trend":
            if self.trend_df is None or self.trend_df.empty:
                return "No monthly trend data available."
            recent = self.trend_df.tail(3)
            lines = "\n".join(
                f"• {row['Month']}: {row['positive_pct']}% positive, {row['negative_pct']}% negative"
                for _, row in recent.iterrows()
            )
            return (
                f"📅 **Monthly Sentiment Trend (last 3 months)**\n\n{lines}\n\n"
                f"Check the 📈 Trends page in the sidebar for the full interactive graph."
            )

        elif intent == "total":
            return (
                f"📋 **Dataset Overview**\n\n"
                f"• Total reviews analysed: **{s['total_reviews']:,}**\n"
                f"• Positive: {s['positive_count']:,}\n"
                f"• Neutral:  {s['neutral_count']:,}\n"
                f"• Negative: {s['negative_count']:,}"
            )

        elif intent == "brand":
            return (
                "🏷️ **Brand Insights**\n\n"
                f"The top brand by average sentiment in this dataset is **{self._top_brand}**.\n\n"
                "You can also review brand-level performance on the **🏷️ Brands** page, where you'll find:\n"
                "• Average sentiment score per brand\n"
                "• Review volume per brand\n"
                "• Brand comparison across key metrics\n\n"
                "💡 Brands with high negative sentiment are the best candidates for targeted quality or support improvements."
            )

        elif intent == "top_products":
            if not self._top_products:
                return (
                    "🛍️ **Top Products on Nykaa**\n\n"
                    "I don't have enough product-level data to determine the top products right now."
                )
            product_list = "\n".join(f"• {title}" for title in self._top_products)
            return (
                "🛍️ **Top Products on Nykaa**\n\n"
                "Based on review volume and sentiment, the top products in this dataset are:\n"
                f"{product_list}\n\n"
                "📌 For a deeper view, open the **📋 Dataset** page and sort by product sentiment or review count."
            )

        elif intent == "rating":
            return (
                f"⭐ **Rating Analysis**\n\n"
                f"• Reviews with **5 stars** typically have the highest positive sentiment scores.\n"
                f"• Reviews with **1-2 stars** dominate the negative sentiment category.\n"
                f"• There is a strong correlation between star rating and VADER sentiment score.\n\n"
                f"📌 Check the **📊 Sentiment Analysis** page → "
                f"'Rating vs Sentiment Score' chart for the full breakdown."
            )

        elif intent == "positive_reviews":
            return (
                f"😊 **Positive Review Insights**\n\n"
                f"• **{s['positive_count']:,} reviews** ({s['positive_pct']}%) are Positive.\n\n"
                f"Customers frequently praise:\n"
                f"• 🌟 Skin feel and texture of products\n"
                f"• 🌟 Visible results within days of use\n"
                f"• 🌟 Value for money on sale items\n"
                f"• 🌟 Good packaging on premium brands\n\n"
                f"📌 See the **☁️ Word Cloud** on the Sentiment Analysis page "
                f"for the most common positive words."
            )

        elif intent == "negative_reviews":
            return (
                f"😟 **Negative Review Insights**\n\n"
                f"• **{s['negative_count']:,} reviews** ({s['negative_pct']}%) are Negative.\n\n"
                f"Top reasons for negative reviews:\n"
                f"• ❌ Poor product quality / no visible results\n"
                f"• ❌ Overpriced for quantity received\n"
                f"• ❌ Skin reactions or allergies\n"
                f"• ❌ Packaging damage on delivery\n\n"
                f"📌 Check the **🔍 Complaints** page for full breakdown with charts."
            )

        elif intent == "help":
            return (
                "🤖 **What I can answer:**\n\n"
                "• Overall customer sentiment\n"
                "• Positive vs Negative ratio / breakdown\n"
                "• Top customer complaints\n"
                "• Worst / best performing month\n"
                "• Business improvement recommendations\n"
                "• Monthly trend summary\n"
                "• Total review count\n"
                "• Brand performance overview\n"
                "• Top products analysis\n"
                "• Rating / star score analysis\n"
                "• Positive / Negative review details\n\n"
                "Just type your question naturally! 😊"
            )

        else:
            return (
                "🤔 I didn't quite catch that. Try asking:\n"
                "• *What is the overall sentiment?*\n"
                "• *What are the top complaints?*\n"
                "• *Which month had the worst reviews?*\n"
                "• *What are the top products?*\n"
                "• *Give me business recommendations.*\n\n"
                "Type **help** to see all options."
            )

    def chat(self, user_message: str) -> str:
        intent   = self._detect_intent(user_message)
        response = self._respond(intent if intent else "unknown")
        self.history.append((user_message, response))
        return response
