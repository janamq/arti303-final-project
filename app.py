
import streamlit as st
import pandas as pd
from pathlib import Path
from src.model import load_model
from src.cleaning import clean_text

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Sentiment Analysis", page_icon="💬", layout="wide")

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

st.title("💬 Customer Sentiment Analysis")
st.write("Analyze customer messages using Machine Learning.")

def predict_message(message):
    cleaned = clean_text(message)
    if not cleaned:
        return None, None
    prediction = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    confidence = max(probabilities) * 100
    return prediction, confidence

page = st.sidebar.radio(
    "Choose a service",
    ["Single Message Analysis", "CSV File Analysis", "Project Visualizations"]
)

if page == "Single Message Analysis":
    st.header("Analyze a Single Message")
    message = st.text_area("Enter customer message:")

    if st.button("Analyze Sentiment"):
        if not message.strip():
            st.error("Please enter a message first.")
        else:
            sentiment, confidence = predict_message(message)
            if sentiment is None:
                st.error("The message is empty after cleaning.")
            else:
                st.success(f"Predicted Sentiment: {sentiment.title()}")
                st.metric("Confidence", f"{confidence:.2f}%")

elif page == "CSV File Analysis":
    st.header("Analyze CSV File")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Uploaded Data")
        st.dataframe(df)

        if "text" not in df.columns:
            st.error("CSV must contain a column named 'text'.")
        else:
            if st.button("Analyze CSV"):
                results = []
                for message in df["text"]:
                    if pd.isna(message) or not str(message).strip():
                        results.append({"prediction": "Empty", "confidence": 0.0})
                    else:
                        sentiment, confidence = predict_message(str(message))
                        results.append({
                            "prediction": sentiment.title() if sentiment else "Empty",
                            "confidence": round(confidence, 2) if confidence is not None else 0.0
                        })

                result_df = pd.concat(
                    [df.reset_index(drop=True), pd.DataFrame(results)], axis=1
                )
                st.subheader("Prediction Results")
                st.dataframe(result_df)

                counts = result_df["prediction"].value_counts()
                st.subheader("Sentiment Distribution")
                st.bar_chart(counts)

                st.download_button(
                    "Download Results",
                    result_df.to_csv(index=False).encode("utf-8"),
                    "sentiment_results.csv",
                    "text/csv"
                )

elif page == "Project Visualizations":
    st.header("Model Visualizations")
    figures_dir = ROOT / "outputs" / "figures"

    if figures_dir.exists():
        for image_path in sorted(figures_dir.glob("*.png")):
            st.subheader(image_path.stem.replace("_", " ").title())
            st.image(str(image_path), use_container_width=True)

    confusion_matrix = ROOT / "outputs" / "confusion_matrix.png"
    if confusion_matrix.exists():
        st.subheader("Confusion Matrix")
        st.image(str(confusion_matrix), use_container_width=True)
