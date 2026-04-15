from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)



def evaluate(y_true, y_pred, y_scores=None):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

    print("\n📊 Evaluation Metrics:")
    print(f"Accuracy  : {acc:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")

    # Optional: ROC-AUC (only if scores provided)
    if y_scores is not None:
        auc = roc_auc_score(y_true, y_scores)
        print(f"ROC-AUC   : {auc:.4f}")
    else:
        auc = None

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "auc": auc
    }