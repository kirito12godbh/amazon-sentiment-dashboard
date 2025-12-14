import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from src.infer import SentimentModel

# Load model once
@st.cache_resource
def load_model():
    return SentimentModel()

model = load_model()

# ----- Page Config -----
st.set_page_config(
    page_title="AI Text Classifier Dashboard",
    page_icon="🤖",
    layout="wide"
)

# ----- Header -----
st.markdown(
    """
    <style>
    .big-title {
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #777777;
        margin-bottom: 1.5rem;
    }
    .footer {
        font-size: 0.8rem;
        color: #999999;
        margin-top: 2rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<p class="big-title">🤖 AI Text Classification Dashboard</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Type or paste a text snippet and let the model classify it. Built with scikit-learn & Streamlit.</p>',
    unsafe_allow_html=True
)

# ----- Layout -----
col_input, col_info = st.columns([2, 1])

with col_input:
    st.subheader("📝 Enter your text")
    default_text = "This product is absolutely amazing! It exceeded all my expectations."
    user_text = st.text_area("Text to classify", value=default_text, height=200)

    analyze_btn = st.button("🔍 Analyze", type="primary")

with col_info:
    st.subheader("ℹ️ Model Info")
    st.write("- Algorithm: Logistic Regression")
    st.write("- Features: TF-IDF (1–2 grams)")
    st.write("- Trained on: 20 Newsgroups subset")
    st.write("- Made with ❤️ using Python")

st.markdown("---")

# ----- Prediction Section -----
if analyze_btn and user_text.strip():
    label, probs, class_names = model.predict(user_text)

    col_pred, col_chart = st.columns([1, 2])

    with col_pred:
        st.subheader("📌 Prediction")
        st.success(f"**Predicted Class:** {label}")
        confidence = float(np.max(probs)) * 100
        st.metric("Confidence", f"{confidence:.2f}%")

    with col_chart:
        st.subheader("📊 Class Probabilities")
        fig, ax = plt.subplots()
        ax.bar(class_names, probs)
        ax.set_ylabel("Probability")
        ax.set_ylim(0, 1)
        ax.set_xticklabels(class_names, rotation=30, ha="right")
        st.pyplot(fig)

    st.markdown("### 🔍 Raw Probabilities")
    for cls, p in zip(class_names, probs):
        st.write(f"- **{cls}**: {p:.4f}")

else:
    st.info("Enter some text and click **Analyze** to see the prediction.")

# ----- Footer -----
st.markdown(
    '<p class="footer">Made by Kirito · Deployed locally via Streamlit · Ready for GitHub ⭐</p>',
    unsafe_allow_html=True
)
