import streamlit as st
import pandas as pd
import numpy as np
import re
import pickle
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import plotly.graph_objects as go
import plotly.express as px

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Spam & SMS Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern UI cards and styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748B;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .spam-badge {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.2rem;
        text-align: center;
        border: 1px solid #FCA5A5;
    }
    .ham-badge {
        background-color: #DCFCE7;
        color: #166534;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.2rem;
        text-align: center;
        border: 1px solid #86EFAC;
    }
    .highlight-spam {
        background-color: #FECACA;
        color: #7F1D1D;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# RESOURCE DOWNLOADS & NLP SETUP
# -----------------------------------------------------------------------------
@st.cache_resource
def setup_nltk():
    nltk.download('stopwords', quiet=True)
    return set(stopwords.words('english')), PorterStemmer()

stop_words, ps = setup_nltk()

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [ps.stem(word) for word in text.split() if word not in stop_words]
    return " ".join(tokens)

# Common high-risk spam keywords for real-time highlighting
SPAM_KEYWORDS = {
    'free', 'winner', 'win', 'cash', 'prize', 'urgent', 'claim', 'award', 
    'congratulations', 'credit', 'loan', 'guaranteed', 'risk-free', 'offer',
    'click', 'link', 'subscribe', 'limited', 'action', 'urgent', 'buy'
}

# -----------------------------------------------------------------------------
# DUMMY DATA & MODEL TRAINING (Cached for smooth performance)
# -----------------------------------------------------------------------------
@st.cache_resource
def train_and_get_models():
    # Synthetic dataset for demonstration (replaces raw CSV requirement)
    data = [
        ("URGENT! You have won a $1,000 Walmart Gift Card. Claim now at http://bit.ly/claim123", 1),
        ("Free msg: Claim your 500 free bonus points today by texting WIN to 80085", 1),
        ("CONGRATULATIONS! You are selected for a free holiday trip to Bahamas. Call now!", 1),
        ("Hey, are we still meeting for lunch at 12:30 PM today?", 0),
        ("Can you please send me the project documentation before the meeting?", 0),
        ("Your package has been delivered to your front door.", 0),
        ("Dear customer, your bank balance is $4,250.00. Thank you for banking with us.", 0),
        ("Final Notice: Your tax refund of $450 is pending. Click here to receive funds.", 1),
        ("Don't forget to buy milk and bread on your way home.", 0),
        ("Get low interest rate loans starting at 2.9% APR instantly. Apply today!", 1),
        ("Hi Mom, I arrived safely at the station. Will call you tonight.", 0),
        ("Exclusive Deal! Get 80% off on designer watches today only.", 1)
    ] * 20  # Replicate to build a stable vocabulary

    df = pd.DataFrame(data, columns=['text', 'label'])
    df['cleaned'] = df['text'].apply(preprocess_text)

    tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
    X = tfidf.fit_transform(df['cleaned'])
    y = df['label']

    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(),
        "Linear Support Vector (SVC)": LinearSVC()
    }

    metrics = {}
    for name, model in models.items():
        model.fit(X, y)
        preds = model.predict(X)
        metrics[name] = {
            "Accuracy": accuracy_score(y, preds),
            "Precision": precision_score(y, preds),
            "Recall": recall_score(y, preds),
            "F1-Score": f1_score(y, preds)
        }

    return tfidf, models, metrics

tfidf_vectorizer, trained_models, model_metrics = train_and_get_models()

# -----------------------------------------------------------------------------
# SIDEBAR NAVIGATION & CONFIGURATION
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3062/3062634.png", width=70)
    st.title("Settings & Config")
    
    selected_model_name = st.selectbox(
        "Select Machine Learning Model",
        options=list(trained_models.keys()),
        index=0
    )
    
    st.divider()
    st.markdown("### Model Benchmark")
    current_metrics = model_metrics[selected_model_name]
    st.metric("Model Precision", f"{current_metrics['Precision'] * 100:.1f}%")
    st.metric("F1-Score", f"{current_metrics['F1-Score'] * 100:.1f}%")
    st.metric("Accuracy", f"{current_metrics['Accuracy'] * 100:.1f}%")

active_model = trained_models[selected_model_name]

# -----------------------------------------------------------------------------
# MAIN APPLICATION INTERFACE
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">🛡️ Real-Time Spam & SMS Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Detect fraudulent, phish, or promotional messages using machine learning NLP models.</div>', unsafe_allow_html=True)

tabs = st.tabs(["💬 Single Message Classifier", "📁 Batch Processing (CSV)", "📊 Model Comparison Benchmark"])

# TAB 1: SINGLE MESSAGE CLASSIFIER
with tabs[0]:
    col1, col2 = st.columns([3, 2], gap="large")

    with col1:
        st.subheader("Message Input")
        
        # Preset buttons for testing
        st.write("**Quick Test Presets:**")
        preset_cols = st.columns(3)
        
        sample_text = ""
        if preset_cols[0].button("🎁 Claim Prize (Spam)"):
            sample_text = "CONGRATULATIONS! You have won a free $1000 Walmart gift card. Click here to claim your prize now!"
        if preset_cols[1].button("📅 Lunch Plans (Ham)"):
            sample_text = "Hey! Are we still on for lunch at 1:00 PM today? Let me know."
        if preset_cols[2].button("🏦 Bank Notice (Spam)"):
            sample_text = "URGENT: Your bank account is locked due to suspicious activity. Verify details immediately at http://secure-bank.link"

        user_input = st.text_area(
            "Enter Email content or SMS message below:",
            value=sample_text,
            height=150,
            placeholder="Type or paste message text here..."
        )

        analyze_button = st.button("🔍 Analyze Message", type="primary", use_container_width=True)

    with col2:
        st.subheader("Classification Result")

        if analyze_button or user_input.strip():
            if not user_input.strip():
                st.warning("Please enter text to analyze.")
            else:
                # Preprocess and Predict
                cleaned = preprocess_text(user_input)
                vec_input = tfidf_vectorizer.transform([cleaned])
                
                prediction = active_model.predict(vec_input)[0]
                
                # Get probabilities if supported
                if hasattr(active_model, "predict_proba"):
                    probs = active_model.predict_proba(vec_input)[0]
                    spam_prob = probs[1]
                else:
                    # Decision function for models without predict_proba (like LinearSVC)
                    decision = active_model.decision_function(vec_input)[0]
                    spam_prob = 1 / (1 + np.exp(-decision)) # Sigmoid conversion

                # Display Verdict
                if prediction == 1:
                    st.markdown('<div class="spam-badge">🚨 SPAM DETECTED</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="ham-badge">✅ LEGITIMATE (HAM)</div>', unsafe_allow_html=True)

                st.write("")
                
                # Plotly Gauge Chart for Spam Probability
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=spam_prob * 100,
                    number={'suffix': "%"},
                    title={'text': "Spam Risk Confidence"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "#EF4444" if prediction == 1 else "#22C55E"},
                        'steps': [
                            {'range': [0, 30], 'color': "#DCFCE7"},
                            {'range': [30, 70], 'color': "#FEF08A"},
                            {'range': [70, 100], 'color': "#FEE2E2"}
                        ],
                    }
                ))
                fig.update_layout(height=220, margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(fig, use_container_width=True)

                # Highlight detected trigger words
                st.markdown("**Detected High-Risk Spam Keywords:**")
                found_keywords = [word for word in re.findall(r'\b\w+\b', user_input.lower()) if word in SPAM_KEYWORDS]
                
                if found_keywords:
                    highlighted_words = " ".join([
                        f'<span class="highlight-spam">{w}</span>' if w in SPAM_KEYWORDS else w 
                        for w in user_input.split()
                    ])
                    st.markdown(highlighted_words, unsafe_allow_html=True)
                else:
                    st.info("No common spam trigger words detected.")

        else:
            st.info("Enter a message on the left or choose a preset to view the detailed risk analysis.")

# TAB 2: BATCH PROCESSING
with tabs[1]:
    st.subheader("Batch File Processing")
    st.write("Upload a CSV file containing a column named `text` or `message` to process multiple records simultaneously.")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        
        # Identify text column
        text_col = None
        for col in ['text', 'message', 'body', 'sms']:
            if col in batch_df.columns:
                text_col = col
                break
        
        if not text_col:
            st.error("CSV must contain a column titled 'text' or 'message'.")
        else:
            st.success(f"Processing column: **{text_col}** ({len(batch_df)} rows)")
            
            # Run predictions
            cleaned_texts = batch_df[text_col].astype(str).apply(preprocess_text)
            vec_batch = tfidf_vectorizer.transform(cleaned_texts)
            predictions = active_model.predict(vec_batch)
            
            batch_df['Prediction'] = ["Spam" if p == 1 else "Ham" for p in predictions]
            
            # Display stats
            spam_count = (predictions == 1).sum()
            ham_count = (predictions == 0).sum()
            
            col_b1, col_b2, col_b3 = st.columns(3)
            col_b1.metric("Total Processed", len(batch_df))
            col_b2.metric("Spam Messages", spam_count, delta=f"{(spam_count/len(batch_df))*100:.1f}%")
            col_b3.metric("Legitimate (Ham)", ham_count)
            
            st.dataframe(batch_df[[text_col, 'Prediction']], use_container_width=True)
            
            # Download Results
            csv_data = batch_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Classified CSV",
                data=csv_data,
                file_name="spam_predictions_result.csv",
                mime="text/csv"
            )

# TAB 3: MODEL COMPARISON BENCHMARK
with tabs[2]:
    st.subheader("Classifier Performance Comparison")
    st.write("Cross-algorithm evaluation across precision, recall, accuracy, and F1-score metrics.")

    # Convert metrics dictionary to DataFrame
    metrics_df = pd.DataFrame(model_metrics).T.reset_index()
    metrics_df.rename(columns={'index': 'Model'}, inplace=True)
    
    st.dataframe(metrics_df.style.highlight_max(axis=0, color='#DCFCE7'), use_container_width=True)

    # Plotly Grouped Bar Chart
    fig_bench = px.bar(
        metrics_df.melt(id_vars=['Model'], var_name='Metric', value_name='Score'),
        x='Model',
        y='Score',
        color='Metric',
        barmode='group',
        title="Comparative Model Performance",
        range_y=[0.8, 1.0]
    )
    fig_bench.update_layout(height=400)
    st.plotly_chart(fig_bench, use_container_width=True)