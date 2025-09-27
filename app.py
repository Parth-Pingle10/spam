# Save as app.py
import streamlit as st
import joblib
import string

# -------------------------------
# 1️⃣ Load model and vectorizer
# -------------------------------
model_nb = joblib.load("spam_nb_model.joblib")
bow = joblib.load("bow_vectorizer.joblib")

# -------------------------------
# Page configuration
# -------------------------------
st.set_page_config(
    page_title="Spam Detector",
    page_icon="📩",
    layout="centered"
)

# -------------------------------
# Sidebar
# -------------------------------
st.sidebar.title("About")
st.sidebar.info(
    """
    **Spam Message Detector**  
    Built with **Naive Bayes** + **Bag of Words**  
    Enter a message to check if it is Spam or Ham.
    """
)

# -------------------------------
# App title
# -------------------------------
st.markdown("<h1 style='text-align: center; color: #FF4B4B;'>📩 Spam Message Detector</h1>", unsafe_allow_html=True)
st.markdown("---")

# -------------------------------
# Input area
# -------------------------------
st.markdown("### Enter your message below:")
user_input = st.text_area("Type your message here...", height=150)

# -------------------------------
# Button & Prediction
# -------------------------------
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message to predict.")
    else:
        # Preprocess: lowercase, remove punctuation, split tokens
        text = user_input.lower().translate(str.maketrans('', '', string.punctuation)).split()
        msg_str = " ".join(text)
        
        # Transform using loaded vectorizer
        msg_vec = bow.transform([msg_str])
        
        # Predict using loaded model
        pred = model_nb.predict(msg_vec)[0]
        result = "Spam" if pred == 0 else "Ham"
        
        # Display result in a colored card
        if result == "Spam":
            st.markdown(f"<h2 style='text-align:center; color:red;'>⚠️ {result}</h2>", unsafe_allow_html=True)
        else:
            st.markdown(f"<h2 style='text-align:center; color:green;'>✅ {result}</h2>", unsafe_allow_html=True)

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown("<p style='text-align: center;'>Built with Streamlit & Naive Bayes | Bag of Words</p>", unsafe_allow_html=True)
