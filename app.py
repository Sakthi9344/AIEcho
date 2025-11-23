import os
import re
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from tqdm import tqdm

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Feature extraction & models
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, roc_auc_score)
from sklearn.preprocessing import LabelBinarizer

import joblib

# Streamlit (for dashboard). When running as a script, Streamlit will use its own runner.
try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except Exception:
    STREAMLIT_AVAILABLE = False

# File path (use the uploaded file path)
DATA_PATH = r'D:\guvi\Projects\.venv\project_5_AIEcho\chatgpt_style_reviews_dataset.xlsx - Sheet1.csv'

# ---------------------------
# Utility / Preprocessing
# ---------------------------

nltk_data_needed = ['punkt', 'punkt_tab', 'wordnet', 'stopwords', 'omw-1.4']

for pkg in nltk_data_needed:
    try:
        nltk.data.find(pkg)
    except Exception:
        nltk.download(pkg)

STOPWORDS = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    if pd.isnull(text):
        return ""
    text = str(text)
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove mentions and hashtags
    text = re.sub(r'@\w+|#', '', text)
    # Remove punctuation and digits
    text = re.sub(r'[^a-z\s]', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize_and_lemmatize(text: str):
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(lemmas)

# ---------------------------
# Load and prepare dataset
# ---------------------------

def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found at {path}. Please check path.")
    try:
        df = pd.read_csv(path)
    except Exception:
        # fallback: try reading as excel
        df = pd.read_excel(path)
    return df


def prepare_dataset(df: pd.DataFrame):
    # Ensure expected columns exist
    expected_cols = ['date', 'title', 'review', 'rating', 'username', 'helpful_votes',
                     'review_length', 'platform', 'language', 'location', 'version', 'verified_purchase']
    for c in expected_cols:
        if c not in df.columns:
            df[c] = np.nan

    # Basic cleaning
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    df['review'] = df['review'].fillna('')
    df['title'] = df['title'].fillna('')

    # Create a unified text field
    df['text'] = (df['title'].astype(str) + '. ' + df['review'].astype(str)).str.strip()
    df['text_clean'] = df['text'].apply(clean_text)
    df['text_lemmatized'] = df['text_clean'].apply(tokenize_and_lemmatize)

    # Handle missing ratings by inferring from text length or assign neutral
    df['rating'] = df['rating'].fillna(3)

    # Label sentiment from rating: 4-5 -> Positive, 3 -> Neutral, 1-2 -> Negative
    def label_from_rating(r):
        try:
            r = float(r)
        except Exception:
            return 'Neutral'
        if r >= 4.0:
            return 'Positive'
        elif r == 3.0:
            return 'Neutral'
        else:
            return 'Negative'

    df['sentiment_label'] = df['rating'].apply(label_from_rating)
    df['sentiment_label'] = df['sentiment_label'].astype('category')

    # Compute review length if absent
    df['review_length'] = df['review_length'].fillna(df['review'].str.len())

    return df

# ---------------------------
# Exploratory Data Analysis
# ---------------------------

def plot_rating_distribution(df):
    plt.figure(figsize=(6,4))
    sns.countplot(x='rating', data=df, order=sorted(df['rating'].dropna().unique()))
    plt.title('Rating Distribution')
    plt.xlabel('Rating')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()


def plot_sentiment_distribution(df):
    plt.figure(figsize=(6,4))
    order = ['Positive', 'Neutral', 'Negative']
    sns.countplot(x='sentiment_label', data=df, order=order)
    plt.title('Sentiment Distribution')
    plt.xlabel('Sentiment')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.show()


def plot_avg_rating_over_time(df, freq='M'):
    df2 = df.copy()
    df2 = df2.dropna(subset=['date'])
    df2.set_index('date', inplace=True)
    series = df2['rating'].resample(freq).mean()
    plt.figure(figsize=(10,4))
    series.plot(marker='o')
    plt.title(f'Average Rating Over Time (resampled {freq})')
    plt.ylabel('Average Rating')
    plt.xlabel('Date')
    plt.tight_layout()
    plt.show()


def top_keywords_by_sentiment(df, top_n=30):
    from collections import Counter
    keywords = {}
    for sentiment in ['Positive', 'Neutral', 'Negative']:
        subset = df[df['sentiment_label']==sentiment]
        all_text = ' '.join(subset['text_lemmatized'].astype(str).tolist())
        tokens = all_text.split()
        c = Counter(tokens).most_common(top_n)
        keywords[sentiment] = c
    return keywords

# ---------------------------
# Feature extraction & Modeling
# ---------------------------

def train_models(df, test_size=0.2, random_state=42):
    X = df['text_lemmatized'].astype(str)
    y = df['sentiment_label']

    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
    X_tfidf = tfidf.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=test_size, random_state=random_state, stratify=y)

    # Logistic Regression baseline
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)

    # Random Forest (optional)
    rf = RandomForestClassifier(n_estimators=200, random_state=random_state)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    # Collect metrics
    results = {}
    for name, model, y_pred in [('LogisticRegression', lr, y_pred_lr), ('RandomForest', rf, y_pred_rf)]:
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        results[name] = {
            'model': model,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'y_test': y_test,
            'y_pred': y_pred
        }

    return tfidf, results

# ---------------------------
# Evaluation helpers
# ---------------------------

def print_evaluation(results):
    for name, r in results.items():
        print('Model:', name)
        print('Accuracy:', r['accuracy'])
        print('Precision:', r['precision'])
        print('Recall:', r['recall'])
        print('F1-score:', r['f1_score'])
        print('\nClassification Report:')
        print(classification_report(r['y_test'], r['y_pred'], zero_division=0))
        print('\nConfusion Matrix:')
        cm = confusion_matrix(r['y_test'], r['y_pred'], labels=['Positive','Neutral','Negative'])
        print(cm)
        print('\n' + '='*60 + '\n')

# ---------------------------
# Save artifacts
# ---------------------------

def save_artifacts(tfidf, model, prefix='models'):
    os.makedirs(prefix, exist_ok=True)
    joblib.dump(tfidf, os.path.join(prefix, 'tfidf_vectorizer.joblib'))
    joblib.dump(model, os.path.join(prefix, 'sentiment_model.joblib'))
    print('Artifacts saved to', os.path.abspath(prefix))

# ---------------------------
# Streamlit dashboard (basic)
# ---------------------------

def run_streamlit_app(df, tfidf, model):
    if not STREAMLIT_AVAILABLE:
        print('Streamlit is not installed. Install it (pip install streamlit) and run: streamlit run <this_script>.')
        return

    st.title('AI Echo — Sentiment Analysis Dashboard')

    st.sidebar.header('Controls')
    page = st.sidebar.selectbox('Page', ['Overview','EDA','Model','Predict'])

    if page == 'Overview':
        st.header('Dataset Overview')
        st.write('Total reviews:', len(df))
        st.write(df[['date','rating','sentiment_label','platform','location']].head(50))
        st.subheader('Sentiment Distribution')
        st.bar_chart(df['sentiment_label'].value_counts())

    elif page == 'EDA':
        st.header('Exploratory Data Analysis')
        st.subheader('Rating Distribution')
        fig1, ax1 = plt.subplots()
        sns.countplot(x='rating', data=df, ax=ax1)
        st.pyplot(fig1)

        st.subheader('Average Rating Over Time (Monthly)')
        df2 = df.dropna(subset=['date']).set_index('date')
        monthly = df2['rating'].resample('M').mean()
        st.line_chart(monthly)

        st.subheader('Top keywords by sentiment')
        keywords = top_keywords_by_sentiment(df, top_n=30)
        for s, ks in keywords.items():
            st.write('Sentiment:', s)
            st.write(pd.DataFrame(ks, columns=['word','count']).head(20))

    elif page == 'Model':
        st.header('Model Performance')
        st.write('Model stored: Logistic Regression (baseline) and Random Forest')
        # show metrics from training saved objects if available
        st.write('To compute fresh metrics, run training in the terminal and reload the app.')

    elif page == 'Predict':
        st.header('Predict Sentiment')
        text_input = st.text_area('Enter review text')
        if st.button('Predict') and text_input.strip():
            cleaned = tokenize_and_lemmatize(clean_text(text_input))
            X = tfidf.transform([cleaned])
            pred = model.predict(X)[0]
            prob = None
            if hasattr(model, 'predict_proba'):
                prob = model.predict_proba(X).max()
            st.write('Predicted Sentiment:', pred)
            if prob is not None:
                st.write('Confidence:', float(prob))

# ---------------------------
# Main execution
# ---------------------------

if __name__ == '__main__':
    # Load data
    try:
        df_raw = load_data(DATA_PATH)
    except Exception as e:
        print('Failed to load data:', e)
        raise

    print('Raw data shape:', df_raw.shape)
    df = prepare_dataset(df_raw)
    print('Prepared data shape:', df.shape)

    # Quick EDA plots (will display when run as script)
    try:
        plot_rating_distribution(df)
        plot_sentiment_distribution(df)
        plot_avg_rating_over_time(df)
    except Exception as e:
        print('Plotting failed (maybe running headless).', e)

    # Train models
    tfidf, results = train_models(df)
    print_evaluation(results)

    # Choose best model (by f1)
    best_name = max(results.keys(), key=lambda k: results[k]['f1_score'])
    best_model = results[best_name]['model']
    print('Best model chosen:', best_name)

    # Save artifacts
    save_artifacts(tfidf, best_model, prefix='models')

    # If Streamlit is running this file, launch the app
    if STREAMLIT_AVAILABLE:
        run_streamlit_app(df, tfidf, best_model)

