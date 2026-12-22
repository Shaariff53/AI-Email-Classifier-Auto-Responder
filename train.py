"""Train the Smart Email Auto-Reply and Sorter model and save it to disk."""

from config import DATA_PATH, MODEL_PATH
from src.classifier import load_dataset, train_and_save


def main() -> None:
    texts, labels = load_dataset(DATA_PATH)
    train_and_save(DATA_PATH, MODEL_PATH)
    print(f"Trained TF-IDF + MultinomialNB on {len(texts)} samples.")
    print(f"Categories: {sorted(set(labels))}")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
