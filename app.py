import streamlit as st
import pandas as pd
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# -------------------------------
# Expanded dataset
data = {
    "review": [
        "This product is amazing, I loved it!",
        "Worst purchase ever, totally disappointed.",
        "It’s okay, nothing special.",
        "Excellent quality and fast delivery.",
        "Terrible experience, broke after one use.",
        "Average product, works fine but not great.",
        "Very good, I am happy with it.",
        "Good quality and nice design.",
        "Not worth the money.",
        "Superb! Highly recommend this.",
        "Decent product, could be better.",
        "Bad quality, waste of money.",
        "Fantastic performance, exceeded expectations.",
        "Poor packaging and late delivery."
    ],
    "sentiment": [
        "positive","negative","neutral","positive","negative","neutral",
        "positive","positive","negative","positive","neutral","negative",
        "positive","negative"
    ]
}

df = pd.DataFrame(data)

# -------------------------------
# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    return text

df["clean_review"] = df["review"].apply(clean_text)

# -------------------------------
# Train improved model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean_review"])
y = df["sentiment"]

model = MultinomialNB()
model.fit(X, y)

# -------------------------------
# Streamlit UI
st.title("📊 Amazon Reviews Sentiment Analysis")

st.write("Enter a product review below to classify it as Positive, Negative, or Neutral.")

user_input = st.text_area("✍️ Review Text")

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter a review.")
    else:
        cleaned = clean_text(user_input)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        st.subheader("🔎 Sentiment Result:")
        if prediction == "positive":
            st.success("✅ Positive Review")
        elif prediction == "negative":
            st.error("❌ Negative Review")
        else:
            st.info("⚖️ Neutral Review")

        # Add the new review to dataset for visualization
        new_row = pd.DataFrame({"review":[user_input],"sentiment":[prediction],"clean_review":[cleaned]})
        df = pd.concat([df,new_row],ignore_index=True)

        # -------------------------------
        # Show dataset
        st.subheader("📂 Current Dataset")
        st.dataframe(df[["review","sentiment"]])

        # -------------------------------
        # Visualization Section
        st.subheader("📈 Sentiment Distribution")

        # Bar chart
        fig, ax = plt.subplots()
        sns.countplot(x="sentiment", data=df, palette="Set2", ax=ax)
        st.pyplot(fig)

        # Pie chart
        st.subheader("🥧 Sentiment Pie Chart")
        sentiment_counts = df["sentiment"].value_counts()
        fig2, ax2 = plt.subplots()
        ax2.pie(sentiment_counts, labels=sentiment_counts.index, autopct="%1.1f%%", colors=["green","red","gray"])
        st.pyplot(fig2)

        # Word Cloud
        st.subheader("☁️ Word Cloud of Reviews")
        text = " ".join(df["clean_review"])
        wordcloud = WordCloud(width=800, height=400, background_color="black").generate(text)
        fig3, ax3 = plt.subplots(figsize=(10,5))
        ax3.imshow(wordcloud, interpolation="bilinear")
        ax3.axis("off")
        st.pyplot(fig3)
