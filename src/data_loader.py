import logging
import pandas as pd

logger = logging.getLogger(__name__)


def load_data(path):
    # يقرأ ملف CSV ويرجعه كجدول، ويسجل الخطأ إذا الملف فيه مشكلة
    try:
        df = pd.read_csv(path)
        logger.info("تم تحميل البيانات: %s صف و %s عمود", df.shape[0], df.shape[1])
        return df
    except FileNotFoundError:
        logger.error("الملف غير موجود: %s", path)
        raise
    except pd.errors.EmptyDataError:
        logger.error("الملف فارغ: %s", path)
        raise


def validate_data(df, required_columns):
    # يتأكد أن الأعمدة المطلوبة موجودة، ويسجل عدد القيم الناقصة والصفوف المكررة
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"أعمدة ناقصة: {missing}")
    logger.info("القيم الناقصة بكل عمود:\n%s", df.isna().sum())
    logger.info("عدد الصفوف المكررة: %s", df.duplicated().sum())
    return True
