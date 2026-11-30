# Customer Sentiment Analysis for Support Messages

ARTI303 Final Project. A Python application that classifies customer
messages as **positive**, **neutral**, or **negative** so support teams can
spot unhappy customers quickly. The pipeline loads, validates and cleans the
data, trains a TF-IDF + Logistic Regression model, and exposes the results
through a Streamlit interface.

> Sections marked *TODO* are completed by the member responsible for that part.

## Dataset

- **Name:** Twitter US Airline Sentiment
- **Author:** CrowdFlower (published on Kaggle)
- **Source:** https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
- **License:** CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **Content:** about 14,640 tweets from customers of US airlines, labeled
  positive, neutral or negative.
- **Changes made:** personal columns removed, text cleaned, duplicates and
  empty messages removed, labels normalized.

The raw dataset is **not included** in this repository (license and privacy).
Download it from the link above and place the CSV file at:

```
data/raw/dataset.csv
```

A 100-row sample of the cleaned data is provided in `data/sample/sample.csv`.

### Data summary

| Step | Rows |
|---|---|
| Raw data | 14,640 |
| After cleaning | 14,226 |

Class distribution after cleaning: negative 9,077, neutral 2,951,
positive 2,198 (imbalanced, mostly negative).

### Data limitations

- Tweets are public posts about airlines, not private support tickets.
- The classes are imbalanced, so accuracy alone is misleading (F1-score is used).
- A small number of identical texts carry conflicting labels (label noise).
- Data was collected in February 2015 and covers only US airlines.
- An earlier candidate dataset was rejected after validation showed only
  15 unique review texts in 25,000 rows.

### Privacy

The columns `name`, `tweet_coord`, `tweet_location` and `user_timezone` are
dropped by the pipeline, and `@mentions` and links are removed from the text.

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run the data pipeline

```bash
python check_pipeline.py
```

This loads `data/raw/dataset.csv`, validates it, drops personal columns,
cleans it, and saves `data/processed/clean.csv`.

## Project structure

```
config.yaml            settings (paths, column names, split, seed)
check_pipeline.py      runs load -> validate -> clean -> export
src/utils.py           logging and config loading
src/data_loader.py     load_data, validate_data
src/cleaning.py        clean_text, clean_data, drop_personal_columns
data/sample/           small sample of the cleaned data
```

## Exploration and visualization

*TODO*

## Model and evaluation

### Sentiment classification model

The model uses TF-IDF and Logistic Regression to classify
customer messages into three sentiment categories:
positive, neutral, and negative.

- Input feature: `text`
- Target variable: `airline_sentiment`
- Total samples: 14,226
- Training samples (80%): 11,380
- Testing samples (20%): 2,846
- Random state: 42
- Stratified train-test split
- Balanced class weights to address class imbalance

TF-IDF converts text into numerical features, while Logistic
Regression performs sentiment classification. This approach
was selected because it is simple, efficient, interpretable,
and suitable for text classification tasks.

The trained pipeline is saved as `model.pkl` using joblib,
allowing predictions without retraining the model.

To train and save the model:

    python src/model.py

Example predictions:

| Input | Predicted sentiment |
|---|---|
| I love this airline! | Positive |
| The service was terrible! | Negative |
| What time does the flight depart? | Neutral |

### Model evaluation

*TODO*
## Streamlit app

*TODO*

## Tests

*TODO*

## Team contributions

*TODO*
