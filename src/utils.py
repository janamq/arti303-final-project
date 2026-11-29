import logging
import yaml


def setup_logging():
    # يجهز تسجيل الرسائل: تظهر على الشاشة وتنحفظ في ملف app.log
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler("app.log", encoding="utf-8"), logging.StreamHandler()],
    )


def load_config(path="config.yaml"):
    # يفتح ملف الإعدادات ويرجع محتواه كقاموس نقدر نقرأ منه القيم
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

    