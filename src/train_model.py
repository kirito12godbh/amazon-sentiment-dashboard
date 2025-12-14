import joblib
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import os

def train_and_save_model():
    # 1. Load dataset (you can later replace this with your amazon_review.csv)
    categories = ['rec.sport.baseball', 'rec.sport.hockey', 'sci.med', 'sci.space']
    data = fetch_20newsgroups(subset='train',
                              categories=categories,
                              remove=('headers', 'footers', 'quotes'))

    X = data.data
    y = data.target

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Pipeline: TF-IDF + Logistic Regression
    clf = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            stop_words="english"
        )),
        ("logreg", LogisticRegression(
            max_iter=200,
            n_jobs=-1
        ))
    ])

    clf.fit(X_train, y_train)

    # 4. Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

    # 5. Save model + metadata
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "target_names": data.target_names
        },
        "models/sentiment_model.joblib"
    )
    print("Model saved to models/sentiment_model.joblib")

if __name__ == "__main__":
    train_and_save_model()
