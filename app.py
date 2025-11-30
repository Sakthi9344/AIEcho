import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk, re, gensim
from gensim import corpora
from wordcloud import WordCloud

nltk.download("stopwords")
nltk.download("wordnet")

# ============== LOAD MODELS ==============
clf = joblib.load(r'D:\guvi\Projects\.venv\project5\sentiment_model.pkl')
bert_model = joblib.load(r'D:\guvi\Projects\.venv\project5\bert_encoder.pkl')
le = joblib.load(r'D:\guvi\Projects\.venv\project5\label_encoder.pkl')

# ============== TEXT CLEANING ==============
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = re.sub(r"[^a-zA-Z ]","",str(text).lower())
    return " ".join([lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words])


# ============== STREAMLIT UI ==============
st.title("📊 Sentiment Analysis | Prediction + EDA Dashboard")

menu = st.sidebar.selectbox("📌 PAGE SELECTION",["Sentiment Prediction","EDA Dashboard"])


# 1 — SENTIMENT PREDICTION PAGE
if menu == "Sentiment Prediction":
    user_input = st.text_area("Enter Review Text:")

    if st.button("Predict Sentiment"):
        cleaned = clean_text(user_input)
        emb = bert_model.encode([cleaned])
        pred = clf.predict(emb)[0]
        st.success(f"Predicted Sentiment → **{le.inverse_transform([pred])[0]}**")


# 2 — EDA DASHBOARD

else:
    
    st.subheader("📍 Exploratory Data Analysis Dashboard")

    df = pd.read_csv(r"D:\guvi\Projects\.venv\project_5_AIEcho\chatgpt_style_reviews_dataset.xlsx - Sheet1.csv")
    df["sentiment"] = df["rating"].apply(lambda r: 
                                     "Negative" if r <= 2 else 
                                     "Neutral"  if r == 3 else 
                                     "Positive")
    #1

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sentiment Distribution")

        fig, ax = plt.subplots(figsize=(6,4))
        sns.countplot(data=df, x='sentiment', order=['Negative','Neutral','Positive'], ax=ax)
        ax.set_title("Sentiment Distribution Based on User Ratings")
        ax.set_xlabel("Sentiment Class")
        ax.set_ylabel("Count")
        st.pyplot(fig) 
    with col2:
    #2
        st.subheader("Sentiment vs Rating")

        sentiment_rating_ct = pd.crosstab(df['rating'], df['sentiment'])

        fig, ax = plt.subplots(figsize=(8,5))
        sentiment_rating_ct.plot(kind='bar', stacked=True, colormap='coolwarm', ax=ax)
        plt.title("Sentiment Distribution by Rating")
        plt.xlabel("Rating")
        plt.ylabel("Count")
        plt.legend(title="Sentiment")
        plt.xticks(rotation=0)
        st.pyplot(fig)
    
    col3, col4 = st.columns(2)

    with col3:
    #4
        st.subheader("✅ Sentiment by Verified Purchase Status")

        df['verified_purchase'] = df['verified_purchase'].str.strip().str.capitalize()

        plt.figure(figsize=(8,5))
        sns.countplot(data=df, x='sentiment', hue='verified_purchase',
                    order=['Negative','Neutral','Positive'], palette='Set2')
        plt.title("Sentiment Distribution: Verified vs Unverified Users")
        plt.xlabel("Sentiment")
        plt.ylabel("Count")
        plt.legend(title="Verified Purchase")
        plt.tight_layout()
        st.pyplot(plt.gcf())
    
    with col4:
    #5
        st.subheader("📏 Review Length vs Sentiment")

        df['review_length'] = pd.to_numeric(df['review_length'], errors='coerce')

        sentiment_map = {'Negative': 1, 'Neutral': 2, 'Positive': 3}
        df['sentiment_score'] = df['sentiment'].map(sentiment_map)

        plt.figure(figsize=(8,5))
        sns.boxplot(data=df, x='sentiment', y='review_length', order=['Negative','Neutral','Positive'], palette='coolwarm')
        plt.title("Review Length Distribution by Sentiment")
        plt.xlabel("Sentiment")
        plt.ylabel("Review Length (number of words/characters)")
        plt.tight_layout()
        st.pyplot(plt.gcf())
    


    #8
    st.subheader("📱 Platform vs Sentiment Comparison")

    platform_sentiment = df.groupby(['platform', 'sentiment']).size().reset_index(name='count')

    plt.figure(figsize=(8,5))
    sns.barplot(data=platform_sentiment, x='platform', y='count', hue='sentiment',
                order=df['platform'].value_counts().index)
    plt.title("Sentiment Distribution Across Platforms")
    plt.xlabel("Platform")
    plt.ylabel("Review Count")
    plt.legend(title="Sentiment")
    plt.tight_layout()

    st.pyplot(plt.gcf())
    
    col5,col6 = st.columns(2)

    with col5:
        #10
        st.subheader("📊 Rating Distribution (1–5 Stars)")

        df['rating'] = pd.to_numeric(df['rating'], errors='coerce')

        plt.figure(figsize=(6,6))
        sns.countplot(data=df, x='rating', palette='viridis')
        plt.title("Distribution of Review Ratings")
        plt.xlabel("Rating (1 = Worst, 5 = Best)")
        plt.ylabel("Number of Reviews")
        st.pyplot(plt.gcf())
    
    with col6:
        #11
        st.subheader("👍👎 Helpful Review Analysis")

        HELPFUL_THRESHOLD = 10   

        df['helpful_status'] = df['helpful_votes'].apply(lambda x: '👍Helpful (≥10 votes)' if x >= HELPFUL_THRESHOLD 
                                                        else '👎 Less Helpful (<10 votes)')

        helpful_counts = df['helpful_status'].value_counts()

        fig1, ax1 = plt.subplots()
        ax1.pie(helpful_counts, labels=helpful_counts.index, autopct='%1.1f%%', startangle=90)
        ax1.set_title("Helpful vs Non-Helpful Reviews")
        st.pyplot(fig1)

    #12
    st.subheader("7️⃣ Verified vs Non-Verified User Satisfaction")

    sentiment_dist = df.groupby("verified_purchase")["sentiment"].value_counts(normalize=True).unstack()

    fig2, ax2 = plt.subplots(figsize=(6,4))
    sentiment_dist.T.plot(kind="bar", ax=ax2)
    ax2.set_title("Sentiment split among Verified vs Non-Verified users")
    ax2.set_ylabel("Percentage (%)")
    st.pyplot(fig2)

    col7,col8 = st.columns(2)

    with col7:
        #13
        st.subheader("📌 Average Review Length per Rating")

        avg_len = df.groupby("rating")["review_length"].mean().reset_index()

        fig1, ax1 = plt.subplots(figsize=(6,4))
        sns.barplot(data=avg_len, x="rating", y="review_length", ax=ax1)
        ax1.set_title("Average Review Length by Rating")
        ax1.set_xlabel("User Rating (1–5)")
        ax1.set_ylabel("Avg No. of Words")
        st.pyplot(fig1)

    with col8:
        st.subheader("📦 Review Length Distribution per Rating")

        fig2, ax2 = plt.subplots(figsize=(6,4))
        sns.boxplot(data=df, x="rating", y="review_length", ax=ax2)
        ax2.set_title("Variation in Review Length by Rating")
        ax2.set_xlabel("User Rating")
        ax2.set_ylabel("Review Word Count")
        st.pyplot(fig2)

        #3
    st.subheader("Sentiment Trends Over Time")

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df_time = df.dropna(subset=['date'])
    df_time['month_year'] = df_time['date'].dt.to_period('M')
    trend = df_time.groupby(['month_year', 'sentiment']).size().reset_index(name='count')
    trend_pivot = trend.pivot(index='month_year', columns='sentiment', values='count').fillna(0)
    fig, ax = plt.subplots(figsize=(12,6))
    trend_pivot.plot(ax=ax, marker='o')
    plt.title("Sentiment Trends Over Time")
    plt.xlabel("Month-Year")
    plt.ylabel("Number of Reviews")
    plt.xticks(rotation=45)
    plt.legend(title="Sentiment")
    plt.tight_layout()
    st.pyplot(fig)

        #7
    st.subheader("🌍 Sentiment Distribution by Location")

    location_sentiment = df.groupby(['location', 'sentiment']).size().reset_index(name='count')

    plt.figure(figsize=(12,6))
    sns.barplot(data=location_sentiment, x='location', y='count', hue='sentiment', order=df['location'].value_counts().index)
    plt.xticks(rotation=90)
    plt.title("Sentiment Count per Location")
    plt.xlabel("Location")
    plt.ylabel("Number of Reviews")
    plt.legend(title='Sentiment')
    plt.tight_layout()
    st.pyplot(plt.gcf())

        #9
    st.subheader("🤖 Sentiment Comparison Across ChatGPT Versions")

    version_sentiment = df.groupby(["version", "sentiment"]).size().reset_index(name="count")

    plt.figure(figsize=(10,5))
    sns.barplot(data=version_sentiment, x="version", y="count", hue="sentiment",
                order=df["version"].value_counts().index)
    plt.title("Sentiment Distribution by ChatGPT Version")
    plt.xlabel("ChatGPT Version")
    plt.ylabel("Number of Reviews")
    plt.legend(title="Sentiment")
    plt.tight_layout()
    st.pyplot(plt.gcf())