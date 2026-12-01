"""EDA module: explore, visualize, transform, export, summary."""
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils import load_config, setup_logging
logger = logging.getLogger(__name__)

ORDER = ["negative", "neutral", "positive"]
COLORS = {"negative": "#d9534f", "neutral": "#999999", "positive": "#5cb85c"}


def explore_data(df, text_col, target_col):
    """Return a dict with basic statistics about the dataset."""
    if df.empty:
        raise ValueError("DataFrame is empty")
    for col in (text_col, target_col):
        if col not in df.columns:
            raise KeyError(f"Missing column: {col}")

    word_counts = df[text_col].astype(str).str.split().str.len()
    counts = df[target_col].value_counts()
    stats = {
        "rows": len(df),
        "columns": df.shape[1],
        "class_counts": counts.to_dict(),
        "class_percent": (counts / len(df) * 100).round(1).to_dict(),
        "duplicate_texts": int(df[text_col].duplicated().sum()),
        "missing_text_or_target": int(df[[text_col, target_col]].isna().sum().sum()),
        "avg_words": round(float(word_counts.mean()), 1),
        "max_words": int(word_counts.max()),
    }
    logger.info("Exploration done on %s rows", stats["rows"])
    return stats


def _save(fig, out_dir, name):
    """Save a figure to out_dir/name and close it."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure %s", path)
    return path


def plot_class_distribution(df, target_col, out_dir="outputs/figures"):
    """Bar chart of the number of tweets per sentiment class."""
    counts = df[target_col].value_counts().reindex(ORDER)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values, color=[COLORS[c] for c in counts.index])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    ax.set_title("Tweets per sentiment class")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of tweets")
    return _save(fig, out_dir, "class_distribution.png")


def plot_text_length(df, text_col, target_col, out_dir="outputs/figures"):
    """Box plot of tweet length (in words) for each sentiment class."""
    data = df[[target_col]].copy()
    data["words"] = df[text_col].astype(str).str.split().str.len()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=data, x=target_col, y="words", hue=target_col,
                order=ORDER, hue_order=ORDER, palette=COLORS,
                legend=False, ax=ax)
    ax.set_title("Tweet length (words) by sentiment")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Words per tweet")
    return _save(fig, out_dir, "text_length_by_sentiment.png")

def plot_sentiment_by_airline(df, target_col, airline_col="airline",
                              out_dir="outputs/figures"):
    """Stacked bar: share of each sentiment class for every airline."""
    if airline_col not in df.columns:
        raise KeyError(f"Missing column: {airline_col}")
    share = pd.crosstab(df[airline_col], df[target_col], normalize="index")
    share = share[ORDER] * 100
    share = share.sort_values("negative")
    fig, ax = plt.subplots(figsize=(8, 4))
    share.plot(kind="barh", stacked=True,
               color=[COLORS[c] for c in ORDER], ax=ax)
    ax.set_title("Sentiment share by airline (%)")
    ax.set_xlabel("Percent of tweets")
    ax.set_ylabel("Airline")
    ax.legend(title="Sentiment", loc="center left", bbox_to_anchor=(1, 0.5))
    return _save(fig, out_dir, "sentiment_by_airline.png")


def plot_negative_reasons(df, reason_col="negativereason", top_n=8,
                          out_dir="outputs/figures"):
    """Horizontal bar chart of the most common complaint reasons."""
    if reason_col not in df.columns:
        raise KeyError(f"Missing column: {reason_col}")
    reasons = df[reason_col].dropna().value_counts().head(top_n)
    reasons = reasons.sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(reasons.index, reasons.values, color=COLORS["negative"])
    ax.set_title(f"Top {top_n} complaint reasons")
    ax.set_xlabel("Number of tweets")
    return _save(fig, out_dir, "negative_reasons.png")



def transform_data(df, text_col, target_col):
    """Add simple numeric features derived from the tweet text."""
    for col in (text_col, target_col):
        if col not in df.columns:
            raise KeyError(f"Missing column: {col}")
    out = df.copy()
    text = out[text_col].astype(str)
    out["word_count"] = text.str.split().str.len()
    out["char_count"] = text.str.len()
    out["has_question"] = text.str.contains("?", regex=False).astype(int)
    out["has_exclamation"] = text.str.contains("!", regex=False).astype(int)
    out["length_group"] = pd.cut(out["word_count"], bins=[0, 10, 20, 100],
                                 labels=["short", "medium", "long"],
                                 include_lowest=True)
    logger.info("Transform added 5 columns")
    return out


def export_data(df, path="data/processed/eda_features.csv"):
    """Save the transformed table as a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    logger.info("Exported %s rows to %s", len(df), path)
    return path


def build_summary(stats, out_path="outputs/eda_summary.txt"):
    """Write a short text summary of the exploration results."""
    lines = [
        "EDA SUMMARY",
        "===========",
        f"Rows: {stats['rows']:,}   Columns: {stats['columns']}",
        f"Class counts: {stats['class_counts']}",
        f"Class percent: {stats['class_percent']}",
        f"Duplicate texts: {stats['duplicate_texts']}",
        f"Missing text/target: {stats['missing_text_or_target']}",
        f"Average words per tweet: {stats['avg_words']}",
        f"Longest tweet (words): {stats['max_words']}",
        "Note: classes are imbalanced, so use F1-score, not accuracy alone.",
    ]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Summary saved to %s", out_path)
    return out_path

def run_eda(csv_path="data/processed/clean.csv"):
    """Run the full EDA workflow and return the exploration statistics."""
    cfg = load_config()
    text_col, target_col = cfg["text_column"], cfg["target_column"]
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        logger.error("Clean data file not found: %s", csv_path)
        raise

    stats = explore_data(df, text_col, target_col)
    plot_class_distribution(df, target_col)
    plot_text_length(df, text_col, target_col)
    plot_sentiment_by_airline(df, target_col)
    plot_negative_reasons(df)
    export_data(transform_data(df, text_col, target_col))
    build_summary(stats)
    logger.info("EDA workflow finished")
    return stats


if __name__ == "__main__":
    setup_logging()
    print(run_eda())