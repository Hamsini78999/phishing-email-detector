"""Streamlit live demo.  Run: streamlit run app.py"""
import html
import re

import pandas as pd
import streamlit as st

from explain import explain

st.set_page_config(page_title="Phishing Email Detector", page_icon="📧")
st.title("📧 Explainable Phishing Email Detector")
st.caption("TF-IDF + Logistic Regression (Scikit-learn). Highlights the words that triggered the alert.")

EXAMPLES = {
    "Phishing example": "Dear customer, your bank account has been suspended due to unusual activity. "
                        "Click here http://verify-bank-login.com to verify your account within 24 hours "
                        "or it will be permanently closed.",
    "Safe example": "Hi team, attaching the minutes from today's project meeting. "
                    "Let's meet again on Thursday at 3 pm to review the design. Thanks, Priya",
}
choice = st.selectbox("Try an example or paste your own", ["(paste your own)"] + list(EXAMPLES))
text = st.text_area("Email text", EXAMPLES.get(choice, ""), height=200)

if st.button("Check email", type="primary") and text.strip():
    res = explain(text)
    p = res["phishing_probability"]
    if res["label"] == "phishing":
        st.error(f"⚠️ PHISHING — probability {p:.0%}")
    else:
        st.success(f"✅ Looks SAFE — phishing probability {p:.0%}")

    words = [w["word"] for w in res["trigger_words"]]
    if words:
        st.subheader("Why? Words that triggered the alert")
        shown = html.escape(text)
        for w in sorted(words, key=len, reverse=True):
            shown = re.sub(rf"(?i)\b({re.escape(w)})\b",
                           r"<mark style='background:#ffb3b3'>\1</mark>", shown)
        st.markdown(f"<div style='line-height:1.7'>{shown}</div>", unsafe_allow_html=True)
        st.bar_chart(pd.DataFrame(res["trigger_words"]).set_index("word"))
    else:
        st.info("No words pushed this email towards phishing.")
