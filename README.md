# Explainable Phishing Email Detection using Machine Learning

NLP classifier that flags phishing emails and **explains why** by highlighting the words that
triggered the alert (e.g. "urgent", "verify account"). Served through a FastAPI REST API and a
Streamlit demo.

**Live demo:** https://phishing-detector-hamsini.streamlit.app

## Results (20% stratified hold-out test set: 16,156 emails)

Dataset: Kaggle "Phishing Email Dataset" (Enron, Ling, CEAS, Nazario, Nigerian, SpamAssassin): 80,779 emails after cleaning and de-duplication (42,739 phishing, 38,040 safe).

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression (deployed)** | **99.04%** | 0.990 | 0.992 | **0.991** |
| Linear SVM | 99.22% | 0.992 | 0.993 | 0.993 |
| Naive Bayes | 97.33% | 0.994 | 0.955 | 0.974 |

Linear SVM was marginally better (+0.2%), but Logistic Regression was deployed because it gives probabilities and per-word weights, which makes every prediction explainable. Naive Bayes had the best precision but missed ~4.5% of phishing emails (lowest recall).

**Limitations:** older public corpora with distinctive phishing vocabulary, so real-world accuracy would be lower; the model uses only email text (no sender, URL or header features).

## How it works
1. **Cleaning**: lowercase, links → `url`, email ids → `emailaddr`, numbers → `num`, strip symbols, drop duplicates.
2. **Features**: TF-IDF on unigrams + bigrams (50k features, English stop-words removed, sublinear tf).
3. **Models**: Logistic Regression vs Multinomial Naive Bayes vs Linear SVM, compared on precision and recall (missing a phishing email = low recall; annoying users with false alarms = low precision).
4. **Explainability**: for Logistic Regression, each word's contribution = tf-idf value × learned weight. The top positive contributions are the "trigger words" (`explain.py`).
5. **Serving**: `api.py` (FastAPI, `POST /predict`) and `app.py` (Streamlit, highlights trigger words).

## Run it
```bash
pip install -r requirements.txt
python train.py --data data/phishing_email.csv     # trains + saves models/ and results/
uvicorn api:app --reload                            # API docs at http://127.0.0.1:8000/docs
streamlit run app.py                                # demo
```
Example request:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "Your account is suspended, verify your account now"}'
```
