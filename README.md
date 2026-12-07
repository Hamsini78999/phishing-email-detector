# Explainable Phishing Email Detection using Machine Learning

NLP classifier that flags phishing emails and **explains why** by highlighting the words that
triggered the alert (e.g. "urgent", "verify account"). Served through a FastAPI REST API and a
Streamlit demo.

**Live demo:** <add Streamlit link>

## Results (20% stratified hold-out test set)

Dataset: Kaggle "Phishing Email Dataset" (Enron, Ling, CEAS, Nazario, Nigerian, SpamAssassin) — FILL emails after cleaning and de-duplication.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (deployed) | FILL | FILL | FILL | FILL |
| Naive Bayes | FILL | FILL | FILL | FILL |
| Linear SVM | FILL | FILL | FILL | FILL |

*(copy from `results/metrics.csv`)*

![comparison](results/model_comparison.png) ![cm](results/confusion_matrix.png)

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
