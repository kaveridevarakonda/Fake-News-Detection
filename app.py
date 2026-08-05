import streamlit as st
import pickle
import re

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Preprocessing
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

# Page config
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Title
st.markdown("<h1 style='text-align: center; color: #4CAF50;'>📰 Fake News Detection System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Detect whether news is REAL or FAKE using Machine Learning</p>", unsafe_allow_html=True)

# Input box
input_text = st.text_area("✍️ Enter News Text Here", height=150)

# Predict button
if st.button("🔍 Analyze News"):
    if input_text.strip() != "":

        cleaned_text = preprocess(input_text)
        input_transformed = vectorizer.transform([cleaned_text])

        prediction = model.predict(input_transformed)
        proba = model.predict_proba(input_transformed)

        confidence = max(proba[0]) * 100

        st.markdown("---")

        # RESULT SECTION
        st.subheader("📊 Result")

        if confidence < 60:
            st.warning("⚠️ The model is unsure about this news")
        else:
            if prediction[0] == 0:
                st.error("🚨 FAKE NEWS DETECTED")
            else:
                st.success("✅ REAL NEWS VERIFIED")

        # Confidence bar
        st.subheader("📈 Confidence Level")
        st.progress(int(confidence))

        st.write(f"Confidence Score: **{confidence:.2f}%**")

        # Extra insight
        if confidence < 60:
            st.info("💡 Tip: Try giving more detailed news text for better accuracy.")

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center;'>💡 Built using Machine Learning & Streamlit</p>", unsafe_allow_html=True)