import matplotlib.pyplot as plt
import os
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np

from sklearn.metrics import roc_curve, auc



def plot_roc_curve(y_true, y_scores, model_name):
    os.makedirs("results", exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], linestyle='--')  # diagonal line

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(f"results/{model_name.lower()}_roc_curve.png")
    plt.close()

def plot_confusion(y_true, y_pred, model_name):
    os.makedirs("results", exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not Paraphrase", "Paraphrase"])

    disp.plot(cmap="Blues", values_format='d')
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"{model_name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"results/{model_name.lower()}_confusion_matrix.png")
    plt.close()

def plot_model_comparison(baseline_acc, sbert_acc, baseline_f1, sbert_f1):
    os.makedirs("results", exist_ok=True)
    #models = ["Baseline", "SBERT"]
    models = ["Baseline", "Cross-Encoder"]
    accuracy = [baseline_acc, sbert_acc]
    f1 = [baseline_f1, sbert_f1]

    x = range(len(models))

    plt.figure()
    plt.bar(x, accuracy)
    for i, v in enumerate(accuracy):
       plt.text(i, v + 0.01 if v < 0.9 else v - 0.05, f"{v:.2f}", ha='center')
    plt.xticks(x, models)
    plt.title("Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig("results/accuracy.png")
    plt.close()

    plt.figure()
    plt.bar(x, f1)
    for i, v in enumerate(f1):
       plt.text(i, v + 0.01 if v < 0.9 else v - 0.05, f"{v:.2f}", ha='center')
    plt.xticks(x, models)
    plt.title("F1 Score Comparison")
    plt.ylabel("F1 Score")
    plt.tight_layout()
    plt.savefig("results/f1.png")
    plt.close()



    x = np.arange(len(models))
    width = 0.35

    plt.figure()

    plt.bar(x - width/2, accuracy, width, label="Accuracy")
    plt.bar(x + width/2, f1, width, label="F1 Score")

    plt.xticks(x, models)
    plt.title("Model Performance Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/combined.png")
    plt.close()


def plot_combined_roc(y_true, baseline_scores, ce_scores):
    os.makedirs("results", exist_ok=True)

    fpr_b, tpr_b, _ = roc_curve(y_true, baseline_scores)
    auc_b = auc(fpr_b, tpr_b)

    fpr_c, tpr_c, _ = roc_curve(y_true, ce_scores)
    auc_c = auc(fpr_c, tpr_c)

    plt.figure()
    plt.plot(fpr_b, tpr_b, label=f"Baseline (AUC = {auc_b:.2f})")
    #plt.plot(fpr_c, tpr_c, label=f"SBERT (AUC = {auc_c:.2f})")
    plt.plot(fpr_c, tpr_c, label=f"Cross-Encoder (AUC = {auc_c:.2f})")
    plt.plot([0, 1], [0, 1], linestyle='--', label="Random")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()

    plt.tight_layout()
    plt.savefig("results/roc_comparison.png")
    plt.close()