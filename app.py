import streamlit as st
import joblib
from pathlib import Path
from datetime import datetime

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="NewsGuard AI",
    page_icon="🛡️",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "fake_news_model_v2.pkl")
    vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer_v2.pkl")
    return model, vectorizer

try:
    model, vectorizer = load_model()
except Exception as e:
    st.error(f"Could not load the AI model: {e}")
    st.stop()

# ---------------- DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #100d20, #21143b);
    color: white;
}
h1, h2, h3 {
    color: #ffffff;
}
.stButton > button {
    background: #8055d9;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}
.stButton > button:hover {
    background: #a17bea;
    color: white;
}
textarea {
    border-radius: 12px !important;
}
/* Improve text visibility */
.stTextArea label {
    color: #FFFFFF !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}

.stTextArea textarea {
    color: #222222 !important;
    background-color: #FFFFFF !important;
    font-size: 16px !important;
}

.stTextArea textarea::placeholder {
    color: #666666 !important;
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION HISTORY ----------------

if "history" not in st.session_state:
    st.session_state.history = []

if "article" not in st.session_state:
    st.session_state.article = ""

if "result" not in st.session_state:
    st.session_state.result = None

# ---------------- SIDEBAR ----------------

st.sidebar.title("🛡️ NewsGuard AI")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "News Scanner", "History", "About"]
)

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.title("🛡️ NewsGuard AI")

    st.subheader("AI-Powered Fake News Detection")

    st.write(
        "Analyse news articles using Machine Learning "
        "and identify potentially misleading information."
    )

    st.divider()

    st.markdown("### What can you do?")

    st.write("🔍 Analyse news articles")

    st.write("🤖 Get AI-based predictions")

    st.write("📋 View your recent analysis history")

    st.divider()

    st.info(
        "NewsGuard AI is an educational project. "
        "Its predictions are not proof of whether an article is true."
    )

    if st.button("Start Scanning", use_container_width=True):
        st.session_state.page_choice = "News Scanner"
        st.rerun()

# ---------------- NEWS SCANNER ----------------

elif page == "News Scanner":

    st.title("🔍 News Scanner")

    st.write("Paste a news article below to analyse it.")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Real News Sample", use_container_width=True):
            st.session_state.article = (
                "NASA's Perseverance rover is exploring Mars "
                "and collecting rock samples to help scientists "
                "understand the planet's geology and history."
            )
            st.session_state.result = None

    with col2:
        if st.button("Fake News Sample", use_container_width=True):
            st.session_state.article = (
                "Scientists have secretly discovered that "
                "drinking chocolate milk makes humans invisible. "
                "Governments are hiding this discovery from everyone."
            )
            st.session_state.result = None

    article = st.text_area(
        "News Article",
        key="article",
        height=230,
        placeholder="Paste your news article here..."
    )

    if st.button("✨ Analyse Article", use_container_width=True):

        if len(article.strip().split()) < 10:
            st.warning("Please enter a longer article (at least 10 words).")
            st.session_state.result = None

        else:
            with st.spinner("Analysing article..."):

                transformed = vectorizer.transform([article])

                prediction = int(model.predict(transformed)[0])

                probabilities = model.predict_proba(transformed)[0]

                classes = list(model.classes_)

                confidence = float(
                    probabilities[classes.index(prediction)] * 100
                )

                if confidence < 80:
                    label = "Needs Verification"
                elif prediction == 0:
                    label = "Fake News"
                else:
                    label = "Real News"

                result = {
                    "label": label,
                    "confidence": confidence
                }

                st.session_state.result = result

                st.session_state.history.insert(0, {
                    "article": article[:180],
                    "label": label,
                    "confidence": confidence,
                    "time": datetime.now().strftime("%d-%m-%Y %I:%M %p")
                })

                st.session_state.history = (
                    st.session_state.history[:20]
                )

    # DISPLAY RESULT

    if st.session_state.result:

        result = st.session_state.result

        st.divider()
        st.subheader("Analysis Result")

        if result["label"] == "Fake News":
            st.error("🚨 Fake News")

        elif result["label"] == "Real News":
            st.success("✅ Real News")

        else:
            st.warning("⚠️ Needs Verification")

        st.metric(
            "Model Confidence",
            f"{result['confidence']:.2f}%"
        )

        st.caption(
            "Confidence is the model's estimated probability, "
            "not a verified measure of factual accuracy."
        )

        st.info(
            "Always verify important information through "
            "reliable sources. This AI prediction may be incorrect."
        )

# ---------------- HISTORY ----------------

elif page == "History":

    st.title("📋 Analysis History")

    if not st.session_state.history:

        st.info("No articles analysed yet.")

    else:

        if st.button("Clear History"):
            st.session_state.history = []
            st.session_state.result = None
            st.rerun()

        for i, item in enumerate(st.session_state.history):

            with st.expander(
                f"{item['label']} — {item['time']}"
            ):
                st.write(item["article"])
                st.write(
                    f"Confidence: {item['confidence']:.2f}%"
                )

# ---------------- ABOUT ----------------

elif page == "About":

    st.title("About NewsGuard AI")

    st.write(
        "NewsGuard AI is a Machine Learning project "
        "designed to classify news articles as Fake News "
        "or Real News, with an additional Needs Verification "
        "result for lower-confidence predictions."
    )

    st.subheader("Technologies Used")

    st.write("- Python")
    st.write("- Streamlit")
    st.write("- Scikit-learn")
    st.write("- TF-IDF Vectorization")
    st.write("- Logistic Regression")

    st.divider()

    st.write("Developed as a Computer Science student project.")

    st.caption(
        "This application is an educational tool and does "
        "not independently verify news facts."
    )