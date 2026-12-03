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

This part is implemented in `src/eda.py`. Workflow: Explore -> Visualize -> Transform -> Export -> Summary.

To run it (from the project root, with the virtual environment activated):

```bash
python check_pipeline.py   # creates data/processed/clean.csv
python -m src.eda          # runs the full EDA workflow
```

**Explore** (`explore_data`): counts rows and columns, class sizes and percentages, duplicate texts, missing values and tweet length in words.

| Metric | Value |
|---|---|
| Rows / columns | 14,226 / 11 |
| negative / neutral / positive | 63.8% / 20.7% / 15.5% |
| Duplicate texts | 45 |
| Missing text or label | 0 |
| Average / longest tweet | 16.7 / 34 words |

**Visualize** (saved in `outputs/figures/`):

- `class_distribution.png`: tweets per class (shows the imbalance)
- `text_length_by_sentiment.png`: tweet length (words) by class
- `sentiment_by_airline.png`: share of each sentiment per airline
- `negative_reasons.png`: top 8 complaint reasons

**Transform** (`transform_data`): adds `word_count`, `char_count`, `has_question`, `has_exclamation` and `length_group` (short, medium, long).

**Export** (`export_data`): saves the table to `data/processed/eda_features.csv` (not committed to git).

**Summary** (`build_summary`): writes `outputs/eda_summary.txt`.

**Main findings:** negative tweets are about 64% of the data, so a model that always predicts "negative" would look accurate. This is why F1-score is used. Negative tweets are also slightly longer than neutral and positive ones.

**Error handling:** the functions raise `ValueError` for an empty table and `KeyError` for a missing column, and `run_eda` logs an error and re-raises if `clean.csv` is not found.

## Model and evaluation

*TODO*

## Streamlit app

*TODO*

## Tests

*TODO*

## Team contributions

*TODO*
