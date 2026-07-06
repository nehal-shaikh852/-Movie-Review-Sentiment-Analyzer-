import streamlit as st
from model import predict

st.set_page_config(page_title="Movie Review Sentiment Analysis")

st.title("🎬 Movie Review Sentiment Analysis")

review = st.text_area(
    "Enter your movie review",
    height=180
)

if st.button("Predict", shortcut="Ctrl+space"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:
        sentiment, confidence = predict(review)

        if sentiment == "😊 Positive":
            st.success(f"Prediction: {sentiment}")
        else:
            st.warning(f"Prediction: {sentiment}")
            
        st.write(f"Confidence: {confidence:.2%}")