from src.utils import setup_logging, load_config
from src.data_loader import load_data, validate_data
from src.cleaning import clean_data, drop_personal_columns

setup_logging()                                                  # يشغّل تسجيل الرسائل
cfg = load_config()                                              # يقرأ config.yaml
df = load_data(cfg["data_path"])                                 # يحمّل الداتا
validate_data(df, [cfg["text_column"], cfg["target_column"]])    # يتأكد أن عمودي النص والتصنيف موجودين
df = drop_personal_columns(df, cfg["personal_columns"])          # يحذف الأعمدة الشخصية
clean = clean_data(df, cfg["text_column"], cfg["target_column"]) # ينظف النصوص والتصنيفات
clean.to_csv("data/processed/clean.csv", index=False)            # يحفظ النسخة النظيفة
print(clean[[cfg["text_column"], cfg["target_column"]]].head())  # أول 5 صفوف
print(clean[cfg["target_column"]].value_counts())                # عدد كل تصنيف بعد التنظيف


