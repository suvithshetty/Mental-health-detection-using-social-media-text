import streamlit as st

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="Mental Health Detection System",
    layout="wide"
)

# ==================================================
# IMPORTS
# ==================================================
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import smtplib
from email.message import EmailMessage
from lime.lime_text import LimeTextExplainer
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from auth import register_user, login_user
from preprocess import clean_text

# ==================================================
# EMAIL CONFIG
# ==================================================
GMAIL_USER = "spacearea22@gmail.com"
GMAIL_APP_PASSWORD = "jwipzwiglhdyvbvx"

def send_alert_email(to_email, username):
    msg = EmailMessage()
    msg["Subject"] = "Mental Health Awareness Alert"
    msg["From"] = GMAIL_USER
    msg["To"] = to_email

    msg.set_content(f"""
Hello {username},

Our system detected signs of emotional distress in the text you analyzed.

This is NOT a medical diagnosis.
If these feelings persist, please consider consulting
a mental health professional or talking to someone you trust.

This message is sent for academic and awareness purposes only.

Take care,
Mental Health Detection System
""")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        server.send_message(msg)

# ==================================================
# GLOBAL CSS
# ==================================================
st.markdown("""
<style>
section.main > div { padding-top: 1rem !important; }
.block-container { padding-left: 3rem; padding-right: 3rem; }
header, footer { visibility: hidden; }

.hero-title { font-size: 40px; font-weight: 700; }
.hero-subtitle { font-size: 17px; color: #4b5563; }

.section-title { font-size: 26px; font-weight: 600; margin: 40px 0 20px; }

.card {
    padding: 22px;
    border-radius: 16px;
    min-height: 160px;
    box-shadow: 0 10px 24px rgba(0,0,0,0.08);
}

.card-auth { background: #e3f2fd; }
.card-nlp  { background: #e8f5e9; }
.card-ml   { background: #fff3e0; }

.auth-wrapper { display: flex; justify-content: center; margin-top: 1.5rem; }
.auth-box {
    width: 420px;
    background: white;
    padding: 28px;
    border-radius: 14px;
    box-shadow: 0 10px 24px rgba(0,0,0,0.08);
}

.footer {
    text-align: center;
    font-size: 13px;
    color: #6b7280;
    margin-top: 60px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# LOAD MODEL
# ==================================================
lr_model = pickle.load(open("models/lr_model.pkl", "rb"))
tfidf = pickle.load(open("models/tfidf.pkl", "rb"))

# ==================================================
# SESSION STATE
# ==================================================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user_email = None

# ==================================================
# AUTHENTICATION
# ==================================================
if not st.session_state.logged_in:

    st.markdown("<div class='auth-wrapper'><div class='auth-box'>", unsafe_allow_html=True)
    st.markdown("<h2>Mental Health Detection System</h2>", unsafe_allow_html=True)
    st.markdown("<p>Login or create an account to continue</p>", unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Login", "Signup"])

    with tab1:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login")

        if submit:
            if login_user(email.strip(), password):
                st.session_state.logged_in = True
                st.session_state.user_email = email.strip()
                st.rerun()
            else:
                st.error("Invalid credentials")

    with tab2:
        with st.form("signup_form"):
            name = st.text_input("Full Name")
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            confirm = st.text_input("Confirm Password", type="password")
            consent = st.checkbox("I agree this is for academic use only")
            submit = st.form_submit_button("Create Account")

        if submit:
            if password != confirm:
                st.error("Passwords do not match")
            elif register_user(name.strip(), email.strip(), password):
                st.success("Account created. Please login.")
            else:
                st.error("Email already exists")

    st.markdown("</div></div>", unsafe_allow_html=True)
    st.stop()

# ==================================================
# SIDEBAR
# ==================================================
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "Dataset", "Preprocessing", "Model Comparison", "Prediction", "Logout"]
)

# ==================================================
# HOME
# ==================================================
if page == "Home":
    username = st.session_state.user_email.split("@")[0]

    col1, col2 = st.columns([1.3, 1])
    with col1:
        st.markdown(f"<div class='hero-title'>Welcome, {username}</div>", unsafe_allow_html=True)
        st.markdown("<div class='hero-subtitle'>AI-based analysis of social media text with explainable results.</div>", unsafe_allow_html=True)

        st.markdown("""
        <div style="margin-top:18px; padding:20px; background:#f9fafb; border-radius:14px;">
        <b>You can:</b><br><br>
        • Analyze social media posts<br>
        • View prediction confidence<br>
        • Understand decisions using LIME<br>
        • Identify mental health risk levels
        </div>
        """, unsafe_allow_html=True)

        st.info("Use sidebar → Prediction to begin")

    with col2:
        st.image("assets/hero.png", use_container_width=True)

    st.markdown("<div class='section-title'>Core Modules</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("<div class='card card-auth'><b>User Authentication</b><br><br>Secure access.</div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='card card-nlp'><b>Text Preprocessing</b><br><br>NLP cleaning.</div>", unsafe_allow_html=True)
    with c3:
        st.markdown("<div class='card card-ml'><b>Mental Health Prediction</b><br><br>ML classification.</div>", unsafe_allow_html=True)

    st.markdown("<div class='footer'>Academic project only. Not a medical diagnostic tool.</div>", unsafe_allow_html=True)

# ==================================================
# DATASET
# ==================================================
elif page == "Dataset":
    df = pd.read_csv("data/dataset.csv")
    st.dataframe(df.head(20))
    st.info(f"Dataset shape: {df.shape}")

# ==================================================
# PREPROCESSING
# ==================================================
elif page == "Preprocessing":
    st.subheader("Text Preprocessing Demo")
    text = st.text_area("Enter raw text")
    if st.button("Clean Text"):
        st.success(clean_text(text))

# ==================================================
# MODEL COMPARISON + CONFUSION MATRIX
# ==================================================
elif page == "Model Comparison":
    st.subheader("Model Accuracy Comparison")

    results = pd.read_csv("models/model_results.csv")
    st.table(results)

    fig, ax = plt.subplots()
    ax.bar(results["Model"], results["Accuracy"])
    ax.set_ylim(0, 1)
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("Confusion Matrix (Logistic Regression)")

    if st.button("Generate Confusion Matrix"):
        df = pd.read_csv("data/dataset.csv")

        X = tfidf.transform(df["text"].apply(clean_text))
        y_true = df["label"]
        y_pred = lr_model.predict(X)

        cm = confusion_matrix(y_true, y_pred, labels=lr_model.classes_)
        fig_cm, ax_cm = plt.subplots()
        disp = ConfusionMatrixDisplay(cm, display_labels=lr_model.classes_)
        disp.plot(ax=ax_cm, cmap="Blues", colorbar=False)

        st.pyplot(fig_cm)

# ==================================================
# PREDICTION + LIME + EMAIL
# ==================================================
elif page == "Prediction":

    st.title("Mental Health Prediction")
    text = st.text_area("Enter social media post")

    if st.button("Analyze"):
        cleaned = clean_text(text)
        vec = tfidf.transform([cleaned])

        pred = lr_model.predict(vec)[0]
        probs = lr_model.predict_proba(vec)[0]
        classes = lr_model.classes_

        st.success(f"Predicted Mental State: {pred.upper()}")
        st.subheader("Prediction Confidence")
        st.bar_chart(pd.DataFrame({"Probability": probs}, index=classes))

        if pred.lower() == "depressed":
            st.error("High Risk: Emotional distress detected")
            send_alert_email(st.session_state.user_email, st.session_state.user_email.split("@")[0])
            st.info("Awareness email sent to your registered email")
        elif pred.lower() == "neutral":
            st.warning("Medium Risk detected")
        else:
            st.success("Low Risk detected")

        st.subheader("Model Explanation (LIME)")
        explainer = LimeTextExplainer(class_names=classes)

        def predict_fn(texts):
            return lr_model.predict_proba(tfidf.transform([clean_text(t) for t in texts]))

        explanation = explainer.explain_instance(text, predict_fn, num_features=6)
        st.dataframe(pd.DataFrame(explanation.as_list(), columns=["Word", "Impact"]))

# ==================================================
# LOGOUT
# ==================================================
elif page == "Logout":
    st.session_state.logged_in = False
    st.session_state.user_email = None
    st.rerun()
