import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Airline Sentiment Analysis",
    page_icon="✈️",
    layout="wide"
)

st.title("✈️ Airline Sentiment Analysis")
st.write("Analyze customer opinions about US airlines.")

st.header("Upload Dataset")

file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if file is not None:
    try:
        df = pd.read_csv(file)

        st.success("File uploaded successfully!")

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        st.subheader("Dataset Information")
        st.write("Number of rows:", len(df))

        if "airline_sentiment" in df.columns:
            st.subheader("Sentiment Distribution")
            counts = df["airline_sentiment"].value_counts()
            st.bar_chart(counts)

        else:
            st.warning("Sentiment column not found.")

    except Exception as e:
        st.error(f"Unable to read file: {e}")

else:
    st.info("Please upload a CSV file to start.")