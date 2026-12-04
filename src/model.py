from pathlib import Path

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# File paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "clean.csv"
MODEL_PATH = ROOT / "model.pkl"


# Load and split the clean dataset
def load_and_split_data():
    df = pd.read_csv(DATA_PATH)

    X = df["text"]
    y = df["airline_sentiment"]

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


# Train the sentiment classification model
def train_model(X_train, y_train):
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    return model


# Save the trained model
def save_model(model):
    joblib.dump(model, MODEL_PATH)


# Load the saved model
def load_model():
    return joblib.load(MODEL_PATH)


# Predict the sentiment of a new message
def predict(model, text):
    return model.predict([text])[0]


# Run the training process
if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()

    model = train_model(X_train, y_train)
    save_model(model)

    print("Training completed successfully.")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Model saved successfully.")

    print("Sample prediction:")
    print(predict(model, "I love this airline!"))