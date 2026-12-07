"""Prediction + explanation: which words pushed the email towards 'phishing'."""
import joblib
import numpy as np

from train import clean_text

_model = None


def get_model(path: str = "models/phishing_model.joblib"):
    global _model
    if _model is None:
        _model = joblib.load(path)
    return _model


def explain(text: str, top_k: int = 8) -> dict:
    """
    Logistic Regression score = sum(word_tfidf * word_weight) + bias.
    So each word's contribution = its tf-idf value x its learned weight.
    Positive contribution -> pushes towards phishing.
    """
    model = get_model()
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]

    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    prob = float(clf.predict_proba(vec)[0, 1])

    idx = vec.nonzero()[1]
    contrib = vec.toarray()[0, idx] * clf.coef_[0, idx]
    names = tfidf.get_feature_names_out()[idx]
    order = np.argsort(-contrib)

    trigger_words = [{"word": names[i], "score": round(float(contrib[i]), 4)}
                     for i in order[:top_k] if contrib[i] > 0]
    return {
        "label": "phishing" if prob >= 0.5 else "safe",
        "phishing_probability": round(prob, 4),
        "trigger_words": trigger_words,
    }


if __name__ == "__main__":
    demo = "URGENT: your account is suspended. Verify your account now at http://secure-login.xyz to avoid closure."
    print(explain(demo))
