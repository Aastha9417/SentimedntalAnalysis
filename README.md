# 💄 AI-Powered E-Commerce Customer Review Intelligence Agent
### Nykaa Cosmetics Edition

> A full-stack AI business intelligence dashboard that analyses 12,000+ customer reviews,
> detects complaints, visualises sentiment trends, and answers natural-language queries through
> an integrated chatbot — all without any paid API.

---

## 🚀 Quick Start

### 1. Clone / Download the project
```bash
# Place all project files in a folder, e.g.:
cd review_agent/
```

### 2. Place the dataset
Copy `nyka_top_brands_cosmetics_product_reviews.csv` into the `data/` folder:
```
review_agent/
└── data/
    └── reviews.csv      ← rename the file to reviews.csv
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> Python 3.9+ recommended. Create a virtual environment first if desired:
> `python -m venv venv && source venv/bin/activate` (Mac/Linux)
> `python -m venv venv && venv\Scripts\activate`    (Windows)

### 4. Run the app
```bash
streamlit run app.py
```
Open your browser at **http://localhost:8501**

---

## 📂 Project Structure
```
review_agent/
│
├── app.py                  # Main Streamlit dashboard (UI + routing)
├── sentiment_engine.py     # Data loading, preprocessing, VADER sentiment
├── complaint_detector.py   # Keyword + n-gram complaint extraction
├── chatbot_engine.py       # Rule-based NLP chatbot
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
└── data/
    └── reviews.csv         # Nykaa cosmetics dataset (you provide)
```

---

## 🧩 Modules

| Module | Responsibility |
|---|---|
| `sentiment_engine.py` | Load CSV → clean text → VADER sentiment → KPIs → monthly trend |
| `complaint_detector.py` | Filter negative reviews → keyword frequency → complaint categories |
| `chatbot_engine.py` | Intent detection via keyword matching → structured answer generation |
| `app.py` | Streamlit pages: Dashboard, Sentiment, Trends, Complaints, Brands, Chatbot, Dataset |

---

## 🤖 Chatbot — Sample Questions
- *What is the overall customer sentiment?*
- *Show positive vs negative ratio*
- *What are the top customer complaints?*
- *Which month had the worst sentiment?*
- *Give business improvement recommendations*
- *How many reviews are positive?*
- *Show monthly sentiment trend summary*
- *Which brands perform best?*

---

## 📊 Dashboard Pages

| Page | Contents |
|---|---|
| 🏠 Dashboard | KPI cards, pie chart, complaint bar, trend line, recommendations |
| 📊 Sentiment | Distribution pie, score histogram, rating vs sentiment, word clouds |
| 📉 Trends | Monthly line chart, volume bar chart, best/worst month |
| 🔍 Complaints | Category bar chart, keyword chart, AI insight text |
| 🏷️ Brands | Avg sentiment by brand, review volume pie, comparison table |
| 🤖 Chatbot | Conversational Q&A with chat history and quick-ask buttons |
| 📋 Dataset | Filterable data explorer with column stats |

---

## 🛠️ Tech Stack
- **Streamlit** — interactive web UI
- **VADER Sentiment** — rule-based NLP sentiment scoring
- **Pandas / NumPy** — data manipulation
- **Plotly** — interactive charts
- **Matplotlib + WordCloud** — word cloud generation
- **NLTK** — stopword removal, n-gram extraction
- **No paid APIs required** ✅

---

## 📝 Academic Notes
- All sentiment scoring is performed locally using VADER (Valence Aware Dictionary and sEntiment Reasoner)
- Complaint detection uses TF-style keyword frequency + curated cosmetics domain vocabulary
- The chatbot uses intent classification via keyword pattern matching — no LLM API required
- The system processes the first 12,000 rows for lightweight execution on student machines

---

*Built for academic purposes — Disruptive Technologies Assignment*
