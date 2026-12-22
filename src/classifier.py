"""Text preprocessing, TF-IDF vectorization, and Multinomial Naive Bayes classifier."""

import csv
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from config import DATA_PATH, MODEL_PATH


def clean_text(text: str) -> str:
    """Normalize email text for TF-IDF vectorization."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_dataset(csv_path: Path = DATA_PATH) -> tuple[list[str], list[str]]:
    """Load labeled email texts and categories from a CSV file."""
    texts: list[str] = []
    labels: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(clean_text(row["text"]))
            labels.append(row["label"].strip())
    return texts, labels


def build_pipeline() -> Pipeline:
    """Build a TF-IDF + Multinomial Naive Bayes classification pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            ("nb", MultinomialNB(alpha=0.5)),
        ]
    )


def train_and_save(
    csv_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> Pipeline:
    """Train the classifier on the dataset and persist it to disk."""
    texts, labels = load_dataset(csv_path)
    pipeline = build_pipeline()
    pipeline.fit(texts, labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return pipeline


def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    """Load a trained classifier pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run 'python train.py' first."
        )
    return joblib.load(model_path)


def predict_category(model: Pipeline, subject: str, body: str) -> tuple[str, float]:
    """Predict the category (Query, Complaint, Urgent) and confidence score."""
    combined = clean_text(f"{subject} {body}")
    label = str(model.predict([combined])[0])
    probabilities = model.predict_proba([combined])[0]
    confidence = float(max(probabilities))
    return label, confidence
