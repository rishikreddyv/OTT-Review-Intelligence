import streamlit as st
import pandas as pd
import torch
import time
import re
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from langdetect import detect

# ---------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------
st.set_page_config(page_title="OTT Review Intelligence", page_icon="🎬", layout="wide")

st.title("🎬 OTT Review Intelligence Dashboard")
st.write("AI-powered multilingual sentiment & aspect analysis")
st.markdown("---")

# ---------------------------------------------------
# DEMO SVM MODEL (baseline ML model)
# ---------------------------------------------------
demo_reviews = [
    "Amazing acting and great story",
    "Very slow movie boring plot",
    "Songs are fantastic",
    "Worst film ever"
]
demo_labels = [1, 0, 1, 0]

vectorizer = TfidfVectorizer()
X_demo = vectorizer.fit_transform(demo_reviews)
svm = LinearSVC()
svm.fit(X_demo, demo_labels)

# ---------------------------------------------------
# LOAD TRANSFORMER MODELS (BERT)
# ---------------------------------------------------
@st.cache_resource
def load_models():
    sentiment_model = pipeline("sentiment-analysis")
    tokenizer = AutoTokenizer.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
    bert_model = AutoModelForSequenceClassification.from_pretrained(
        "nlptown/bert-base-multilingual-uncased-sentiment"
    )
    return sentiment_model, tokenizer, bert_model

sentiment_model, tokenizer, bert_model = load_models()

# ---------------------------------------------------
# ASPECT DETECTION KEYWORDS
# ---------------------------------------------------
ASPECTS = {
    "Story": ["story", "plot", "script", "storyline"],
    "Acting": ["acting", "performance", "actor"],
    "Music": ["music", "songs", "bgm", "song"],
    "Direction": ["direction", "director"],
    "Visuals": ["visual", "cinematography", "vfx"],
    "Pacing": ["slow", "fast"]
}

def detect_aspects(text):
    found = []
    for aspect, words in ASPECTS.items():
        if any(w in text.lower() for w in words):
            found.append(aspect)
    return found if found else ["General"]

# aspect-level sentiment
def aspect_sentiment_analysis(review):
    clauses = re.split(r'\bbut\b|\bhowever\b|\balthough\b|\bthough\b|\bwhereas\b', review, flags=re.IGNORECASE)
    aspect_results = []

    for clause in clauses:
        clause_lower = clause.lower()
        for aspect, keywords in ASPECTS.items():
            if any(keyword in clause_lower for keyword in keywords):
                result = sentiment_model(clause)[0]
                aspect_results.append({
                    "Aspect": aspect,
                    "Clause": clause.strip(),
                    "Sentiment": result["label"],
                    "Confidence": round(result["score"], 2)
                })
    return aspect_results

# ---------------------------------------------------
# REVIEW HISTORY
# ---------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------------------------------------------
# INPUT UI
# ---------------------------------------------------
review = st.text_area("✍️ Enter one or multiple reviews (one per line):", height=200)

if st.button("🚀 Analyze Review") and review.strip():

    reviews_list = [r.strip() for r in review.split("\n") if r.strip()]
    combined_text = " ".join(reviews_list)

    # Language detection
    try:
        lang = detect(combined_text)
    except:
        lang = "unknown"

    # ---------------------------------------------------
    # BERT SENTIMENT ANALYSIS
    # ---------------------------------------------------
    positive_count = 0
    negative_count = 0
    total_stars = 0

    for r in reviews_list:
        inputs = tokenizer(r, return_tensors="pt", truncation=True)

        with torch.no_grad():
            outputs = bert_model(**inputs)

        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        stars_review = torch.argmax(probs).item() + 1
        total_stars += stars_review

        if stars_review >= 3:
            positive_count += 1
        else:
            negative_count += 1

    stars = round(total_stars / len(reviews_list))
    baseline_pred = 1 if positive_count > negative_count else 0

    # ---------------------------------------------------
    # DEMO SVM (for comparison)
    # ---------------------------------------------------
    pos_demo, neg_demo = 0, 0
    for r in reviews_list:
        vec = vectorizer.transform([r.lower()])
        pred = svm.predict(vec)[0]
        if pred == 1:
            pos_demo += 1
        else:
            neg_demo += 1

    # ---------------------------------------------------
    # ASPECT ANALYSIS
    # ---------------------------------------------------
    aspects_detected = detect_aspects(combined_text)
    aspect_details = aspect_sentiment_analysis(combined_text)

    # ---------------------------------------------------
    # OUTPUT RESULTS
    # ---------------------------------------------------
    st.markdown("## 📊 Analysis Results")
    st.write(f"👍 Positive Reviews (BERT): {positive_count}")
    st.write(f"👎 Negative Reviews (BERT): {negative_count}")
    st.write(f"👍 Positive Reviews (SVM Demo): {pos_demo}")
    st.write(f"👎 Negative Reviews (SVM Demo): {neg_demo}")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Sentiment", "Positive 😊" if baseline_pred == 1 else "Negative 😞")

    with col2:
        st.metric("AI Rating", f"{stars}/5 ⭐")

    with col3:
        st.metric("Language", lang.upper())

    # aspects
    st.markdown("### 🎯 Aspects Detected")
    for a in aspects_detected:
        st.write("•", a)

    # aspect level sentiment
    st.markdown("## 🔎 Aspect-Level Sentiment Analysis")
    if aspect_details:
        for item in aspect_details:
            st.write(f"🎯 {item['Aspect']} → {item['Sentiment']} ({item['Confidence']})")
    else:
        st.info("No aspect-specific sentiment detected.")

    # star animation
    st.markdown("## 🎭 AI Rating Animation")
    star_container = st.empty()
    for i in range(stars):
        star_container.markdown("⭐" * (i + 1))
        time.sleep(0.3)

    st.success(f"Final AI Rating: {stars} / 5 ⭐")

    # verdict
    if stars >= 4:
        st.success("🎬 Overall Verdict: WATCH 👍")
    elif stars == 3:
        st.warning("🎬 Overall Verdict: AVERAGE 😐")
    else:
        st.error("🎬 Overall Verdict: AVOID 👎")

    # save history
    st.session_state.history.append({
        "Review": combined_text,
        "Sentiment": "Positive" if baseline_pred else "Negative",
        "Stars": stars,
        "Language": lang.upper(),
        "Aspects": ", ".join(aspects_detected)
    })

# ---------------------------------------------------
# HISTORY TABLE
# ---------------------------------------------------
if st.session_state.history:
    st.markdown("## 📝 Review History")
    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df, use_container_width=True)

    if st.button("🗑 Clear History"):
        st.session_state.history = []
        st.success("History cleared!")