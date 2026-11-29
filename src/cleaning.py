import logging
import re

logger = logging.getLogger(__name__)

VALID_LABELS = {"positive", "neutral", "negative"}


def clean_text(text):
    # ينظف رسالة وحدة: حروف صغيرة، يشيل الروابط والمنشن والرموز والمسافات الزايدة
    text = str(text).lower()                       # يحول كل الحروف إلى صغيرة
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # يشيل الروابط
    text = re.sub(r"@\w+", " ", text)              # يشيل المنشن مثل @support
    text = re.sub(r"[^a-z0-9\s']", " ", text)      # يشيل الرموز ويبقي الحروف والأرقام والفاصلة العليا
    text = re.sub(r"\s+", " ", text).strip()       # يوحد المسافات ويشيل اللي بأول النص وآخره
    return text


def clean_data(df, text_column, label_column):
    # ينظف الجدول كامل ويرجع نسخة جديدة، والأصل يبقى بدون تغيير
    before = len(df)
    df = df.copy()

    # 1. يحذف الصفوف اللي ناقص فيها النص أو التصنيف
    df = df.dropna(subset=[text_column, label_column])

    # 2. يوحد التصنيفات (حروف صغيرة وبدون مسافات) ويبقي بس التصنيفات الصحيحة
    df[label_column] = df[label_column].astype(str).str.strip().str.lower()
    unknown = ~df[label_column].isin(VALID_LABELS)
    if unknown.any():
        logger.warning("تصنيفات غير معروفة انحذفت: %s", df.loc[unknown, label_column].unique())
    df = df[~unknown].copy()

    # 3. ينظف النصوص ويحذف الرسائل اللي صارت فاضية بعد التنظيف
    df[text_column] = df[text_column].apply(clean_text)
    df = df[df[text_column] != ""]

    # 4. يحذف الرسائل المكررة (نفس النص ونفس التصنيف)
    df = df.drop_duplicates(subset=[text_column, label_column])

    logger.info("التنظيف: من %s صف إلى %s صف", before, len(df))
    return df

def drop_personal_columns(df, columns_to_drop):
    # يحذف الأعمدة اللي فيها بيانات شخصية (مثل الأسماء والمواقع) إذا كانت موجودة
    df = df.drop(columns=columns_to_drop, errors="ignore")
    logger.info("تم حذف الأعمدة الشخصية: %s", columns_to_drop)
    return df

