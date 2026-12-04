import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
SAMPLE_INPUTS_PATH = ROOT / "data" / "sample" / "test_inputs.csv"
LABELS = ["negative", "neutral", "positive"]


def compute_metrics(y_true, y_pred):
    # يحسب مقاييس التقييم: الدقة و F1 وتقرير كل فئة ومصفوفة الالتباس
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", labels=LABELS, zero_division=0),
        "report": classification_report(y_true, y_pred, labels=LABELS, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS),
    }


def get_errors(texts, y_true, y_pred, n=10):
    # يرجع جدول فيه الأمثلة اللي أخطأ فيها النموذج (النص، التصنيف الصحيح، توقع النموذج)
    df = pd.DataFrame({
        "text": list(texts),
        "true_label": list(y_true),
        "predicted_label": list(y_pred),
    })
    errors = df[df["true_label"] != df["predicted_label"]]
    return errors.head(n).reset_index(drop=True)


def confusion_table(cm):
    # يحول مصفوفة الالتباس لجدول واضح: الصفوف = الصحيح، الأعمدة = توقع النموذج
    return pd.DataFrame(cm, index=[f"true_{l}" for l in LABELS], columns=[f"pred_{l}" for l in LABELS])


def save_confusion_matrix_plot(cm, path):
    # يرسم مصفوفة الالتباس ويحفظها صورة (إذا مكتبة matplotlib موجودة)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib is not installed, confusion matrix image was not saved")
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def check_sample_inputs(model, path=SAMPLE_INPUTS_PATH):
    # يجرب النموذج على المدخلات التجريبية ويقارن توقعه بالنتيجة المتوقعة
    from src.cleaning import clean_text

    samples = pd.read_csv(path)
    samples["predicted"] = [model.predict([clean_text(t)])[0] for t in samples["text"].fillna("")]
    samples["correct"] = samples["predicted"] == samples["expected_sentiment"]
    return samples


def save_results(metrics, errors, output_dir=OUTPUT_DIR):
    # يحفظ نتائج التقييم في مجلد outputs عشان نستخدمها في التقرير والعرض
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"F1 (macro): {metrics['f1_macro']:.4f}\n")
        f.write(f"F1 (weighted): {metrics['f1_weighted']:.4f}\n\n")
        f.write("Classification report:\n")
        f.write(metrics["report"])
        f.write("\nConfusion matrix (rows = true, columns = predicted):\n")
        f.write(confusion_table(metrics["confusion_matrix"]).to_string())
        f.write("\n")
    errors.to_csv(output_dir / "errors.csv", index=False)
    save_confusion_matrix_plot(metrics["confusion_matrix"], output_dir / "confusion_matrix.png")
    logger.info("Evaluation results saved to %s", output_dir)


if __name__ == "__main__":
    from src.utils import setup_logging
    from src.model import load_and_split_data, train_model

    setup_logging()

    # 1. نقسم الداتا بنفس الطريقة اللي استخدمها النموذج ونتدرب على جزء التدريب
    X_train, X_test, y_train, y_test = load_and_split_data()
    model = train_model(X_train, y_train)

    # 2. نتوقع على بيانات الاختبار (بيانات النموذج ما شافها وقت التدريب)
    y_pred = model.predict(X_test)

    # 3. نحسب المقاييس ونطلع الأخطاء
    metrics = compute_metrics(y_test, y_pred)
    errors = get_errors(X_test, y_test, y_pred, n=10)
    save_results(metrics, errors)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1 (macro): {metrics['f1_macro']:.4f}")
    print(metrics["report"])
    print(confusion_table(metrics["confusion_matrix"]))
    print("\nMisclassified examples:")
    print(errors.to_string())

    # 4. نجرب المدخلات التجريبية من data/sample/test_inputs.csv
    samples = check_sample_inputs(model)
    print("\nSample inputs:")
    print(samples[["text", "expected_sentiment", "predicted", "correct"]].to_string())
