from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import load_data, validate_data
from src.cleaning import clean_text, clean_data, drop_personal_columns
from src.evaluate import compute_metrics, get_errors

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample" / "sample.csv"


# ---------- التحميل ----------

def test_load_data_reads_csv(tmp_path):
    # ينشئ ملف CSV صغير ويتأكد إن الدالة تقراه صح
    path = tmp_path / "data.csv"
    pd.DataFrame({"text": ["hello"], "airline_sentiment": ["neutral"]}).to_csv(path, index=False)
    df = load_data(path)
    assert df.shape == (1, 2)


def test_load_data_missing_file_raises():
    # ملف غير موجود لازم يطلع خطأ
    with pytest.raises(FileNotFoundError):
        load_data("data/raw/not_found.csv")


def test_validate_data_missing_column_raises():
    # إذا عمود التصنيف ناقص لازم يطلع خطأ
    df = pd.DataFrame({"text": ["hello"]})
    with pytest.raises(ValueError):
        validate_data(df, ["text", "airline_sentiment"])


# ---------- التنظيف ----------

def test_clean_text_removes_links_and_mentions():
    # يتأكد إن الروابط والمنشن والرموز تنشال والحروف تصير صغيرة
    assert clean_text("@united Check THIS http://t.co/abc !!!") == "check this"


def test_clean_removes_duplicates():
    # ينشئ جدول فيه صف مكرر ويتأكد إن الدالة تحذفه
    df = pd.DataFrame({
        "text": ["bad flight", "bad flight", "good crew"],
        "airline_sentiment": ["negative", "negative", "positive"],
    })
    clean = clean_data(df, "text", "airline_sentiment")
    assert len(clean) == 2


def test_clean_removes_bad_rows():
    # يحذف النص الفاضي والقيم الناقصة والتصنيفات الغلط، ويوحد كتابة التصنيف
    df = pd.DataFrame({
        "text": ["ok flight", None, "@united", "late again", "fine"],
        "airline_sentiment": [" Neutral ", "negative", "neutral", "angry", None],
    })
    clean = clean_data(df, "text", "airline_sentiment")
    assert list(clean["text"]) == ["ok flight"]
    assert list(clean["airline_sentiment"]) == ["neutral"]


def test_drop_personal_columns():
    # يتأكد إن الأعمدة الشخصية تنحذف وباقي الأعمدة تبقى
    df = pd.DataFrame({"text": ["hi"], "name": ["sara"], "tweet_location": ["riyadh"]})
    result = drop_personal_columns(df, ["name", "tweet_coord", "tweet_location"])
    assert list(result.columns) == ["text"]


# ---------- التقييم ----------

def test_compute_metrics_values():
    # 3 من 4 توقعات صحيحة يعني الدقة 0.75
    y_true = ["negative", "neutral", "positive", "negative"]
    y_pred = ["negative", "neutral", "positive", "positive"]
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 0.75
    assert metrics["confusion_matrix"].sum() == 4


def test_get_errors_returns_only_mistakes():
    # يرجع بس الأمثلة اللي النموذج أخطأ فيها
    errors = get_errors(["a", "b", "c"], ["negative", "neutral", "positive"],
                        ["negative", "positive", "positive"])
    assert list(errors["text"]) == ["b"]


# ---------- التنبؤ والمدخلات الخاطئة ----------

@pytest.fixture(scope="module")
def small_model():
    # يدرب النموذج على ملف العينة (100 صف) عشان الاختبار يكون سريع
    model_module = pytest.importorskip("src.model")
    df = pd.read_csv(SAMPLE_PATH)
    return model_module.train_model(df["text"], df["airline_sentiment"])


def test_predict_returns_valid_label(small_model):
    # التوقع لازم يكون واحد من الثلاث تصنيفات
    from src.model import predict
    assert predict(small_model, "the flight was delayed and the staff was rude") in {
        "positive", "neutral", "negative"}


@pytest.mark.parametrize("bad_input", ["", "   ", "12345", "!!!???", "😡😡"])
def test_predict_handles_bad_input(small_model, bad_input):
    # المدخلات الغريبة (فاضية، أرقام، رموز، إيموجي) ما تخرب النموذج
    from src.model import predict
    assert predict(small_model, clean_text(bad_input)) in {"positive", "neutral", "negative"}
