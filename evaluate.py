"""Evaluate the TF-IDF + Naive Bayes classifier on a held-out test split."""

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from config import CATEGORIES, DATA_PATH
from src.classifier import build_pipeline, load_dataset


def main() -> None:
    texts, labels = load_dataset(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=list(CATEGORIES))

    print(f"Dataset size: {len(texts)} (Train: {len(X_train)}, Test: {len(X_test)})")
    print(f"Accuracy: {acc:.2%}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, labels=list(CATEGORIES), zero_division=0))
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(f"Labels: {list(CATEGORIES)}")
    print(cm)


if __name__ == "__main__":
    main()
