"""Evaluation helpers for trained Titanic classifiers."""
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, classification_report, ConfusionMatrixDisplay,
    f1_score, precision_score, recall_score,
)


def evaluate_model(model, X_test, y_test, model_name="model", output_dir="reports"):
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
    }
    print(f"\n=== {model_name} ===")
    print(classification_report(y_test, predictions, zero_division=0))
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    display = ConfusionMatrixDisplay.from_predictions(y_test, predictions)
    display.ax_.set_title(f"Confusion Matrix — {model_name}")
    safe_name = "".join(c.lower() if c.isalnum() else "_" for c in model_name).strip("_")
    display.figure_.tight_layout()
    display.figure_.savefig(out / f"{safe_name}_confusion_matrix.png", dpi=150)
    plt.close(display.figure_)
    return metrics
