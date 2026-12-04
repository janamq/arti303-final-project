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

A 100-row sample of the cleaned data is provided in `data/sample/sample.csv`. It is an excerpt of the original dataset and uses the same license (CC BY-NC-SA 4.0).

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
config.example.yaml    example settings (copy it to config.yaml and edit)
src/evaluate.py        metrics, error analysis, sample input check
tests/                 pytest tests
pytest.ini             pytest settings
data/sample/           small sample of the cleaned data and test inputs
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

See the **Evaluation and tests** section below for the results, error
analysis and limitations.

## Streamlit app


To run the Streamlit application from the project root, follow these steps in order:

1. Install the required dependencies:

```bash
pip install -r requirements.txt
```

2. Prepare and clean the dataset:

```bash
python check_pipeline.py
```

3. Train the sentiment classification model and generate `model.pkl`:

```bash
python src/model.py
```

4. Launch the Streamlit application:

```bash
streamlit run app.py
```

**Application Features:**

- **Single Message Analysis:** Enter a customer message to predict its sentiment (Positive, Neutral, or Negative) and view the confidence score.
- **CSV File Analysis:** Upload a CSV file to analyze multiple messages, view prediction results and sentiment distribution, and download the results.
- **Project Visualizations:** Explore the project's visualizations, including sentiment distribution and the confusion matrix.


## Evaluation and tests

### How to run

```bash
python check_pipeline.py   # creates data/processed/clean.csv (needed for evaluation)
python -m src.evaluate     # trains on 80%, evaluates on the 20% test set
pytest tests/              # runs all tests (does not need the full dataset)
```

`src/evaluate.py` saves its results in `outputs/`:
`evaluation_report.txt`, `errors.csv` (misclassified examples) and
`confusion_matrix.png`.

### Results

Test set: 2,846 messages (20%, stratified, random seed 42).

| Metric | Value |
|---|---|
| Accuracy | 0.78 |
| F1 (macro) | 0.73 |
| F1 (weighted) | 0.79 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.91 | 0.82 | 0.86 | 1,816 |
| neutral | 0.58 | 0.70 | 0.63 | 590 |
| positive | 0.67 | 0.76 | 0.71 | 440 |

Confusion matrix (rows = true label, columns = predicted):

| | pred negative | pred neutral | pred positive |
|---|---|---|---|
| **true negative** | 1,483 | 237 | 96 |
| **true neutral** | 112 | 411 | 67 |
| **true positive** | 43 | 64 | 333 |

Macro F1 is the main metric because the classes are imbalanced: a model
that always answers "negative" would already reach 64% accuracy.
Negative messages are recognised best. Neutral is the weakest class, and
the most common mistake is a negative message predicted as neutral (237 cases).
Training accuracy is 0.87 against 0.78 on the test set, so there is some
overfitting, but not much.

### Error analysis

Examples from `outputs/errors.csv`, with the likely reason for each mistake:

| Message (cleaned) | True | Predicted | Likely reason |
|---|---|---|---|
| your ticket agents at gate 4 ... rocked tonight especially kristy sorry if that is not the correct spelling | positive | negative | "sorry" appears mostly in complaints; slang "rocked" is rare in the data |
| i'm makingloveoutofnothingatall on my brandloveaffair to lax | positive | neutral | hashtags become one long unknown word, so the model sees almost nothing |
| been good 15yr friendly skies relationship 2day agent told me i'm only canadian and thus not good enough ... | negative | positive | positive words ("good", "friendly") dominate; TF-IDF ignores word order and the negation "not good" |
| i booked a flight yesterday but didnt receive an email confirmation ... please help | negative | neutral | a complaint written as a polite request, with no clearly negative words |
| how else would i know it was denied | negative | neutral | short, implicit and sarcastic; looks like a question |
| what is your policy on flying after surgery i am still waiting for answer ... | neutral | negative | "still waiting" is a typical complaint phrase; the label itself is debatable |
| sitting in the middle for the first time hope it works out well | neutral | positive | "hope" and "well" are positive words; the label is ambiguous |
| Oh great, another delay. Just what I needed. *(sample input)* | negative | positive | sarcasm: "great" is read literally |

Patterns behind the errors:

- **Unclear labels.** Each tweet has an annotator confidence score. Correct
  predictions have an average confidence of 0.93, while wrong predictions
  have 0.81. Half of the errors (50%) are tweets labelled with confidence
  below 0.7, against 19% of the correct ones. Many "errors" are messages
  where even the human annotators were unsure.
- **Neutral vs negative.** Questions and requests can be either a neutral
  question or a polite complaint.
- **Sarcasm, negation and word order.** TF-IDF counts words, so it cannot
  understand "not good" or "oh great, another delay".
- **Short messages and hashtags.** Messages of 5 words or fewer have an error
  rate of 25%, against 21% for longer ones. Joined hashtags are not split.

### Limitations

- Trained only on English tweets about US airlines from February 2015; it
  will perform worse on other domains (e.g. banking or e-commerce support),
  other languages, or newer slang.
- Imbalanced data (64% negative). Balanced class weights help, but the
  neutral and positive classes have fewer examples and lower scores.
- Label noise: some labels have low annotator confidence and a few identical
  texts have different labels.
- Bag-of-words model: no understanding of context, sarcasm or negation.
- Possible bias: airlines or topics that appear more often in the negative
  class may push predictions towards negative.
- One random train/test split; no cross-validation.

### Tests

`tests/test_pipeline.py` contains pytest tests for:

| Area | Tests |
|---|---|
| Loading | reads a CSV, missing file raises an error, missing column raises an error |
| Cleaning | removes links/mentions/symbols, removes duplicates, removes empty/missing/invalid rows, drops personal columns |
| Evaluation | metric values on a known example, error table contains only mistakes |
| Prediction | prediction is always a valid label |
| Invalid input | empty text, spaces, numbers, symbols and emoji do not crash the model |

Prediction tests train a small model on `data/sample/sample.csv`, so the
full dataset is not needed to run them.

### Sample inputs

`data/sample/test_inputs.csv` contains 12 test messages with the expected
sentiment, including hard cases (sarcasm, mixed opinion, empty text, numbers
only). The model gets 11 of 12 right; it fails on the sarcastic message.

## Team contributions

- **Member 1 (Jana):** data loading, validation, cleaning, configuration and logging; dataset selection; repository setup; reviewing and merging pull requests.
- **Member 2 (Layan):** exploration and visualization (`src/eda.py`: statistics, four figures, feature transformation, CSV export, summary and the `run_eda` entry point), the exploration section of the README, and adding matplotlib and seaborn to `requirements.txt`.
- **Member 3 (Raneem):** sentiment classification model (`src/model.py`) using TF-IDF and Logistic Regression: training, prediction, and model saving and loading; and the model section of the README.
- **Member 4 (Rana):** model evaluation (`src/evaluate.py`) with accuracy, F1, confusion matrix and error analysis; pytest tests (`tests/test_pipeline.py`); sample test inputs with expected results (`data/sample/test_inputs.csv`); and the Evaluation and tests section of the README.
- **Member 5 (Retaj):** Developed the Streamlit application, including single-message analysis, CSV file analysis, confidence scores, visualizations, and downloadable prediction results.
