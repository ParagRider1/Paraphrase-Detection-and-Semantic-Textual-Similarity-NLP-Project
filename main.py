from src.data_loader import load_mrpc, load_sts, load_qqp, load_paws, combine_datasets, load_all_classification_data, combine_all
from src.preprocessing import preprocess_dataset
from src.baseline import BaselineModel

#from src.sbert_model import SBERTModel

#from src.sbert_classifier import SBERTClassifier

from src.cross_encoder_model import CrossEncoderModel

from src.evaluation import evaluate
from src.visualization import plot_model_comparison
from scipy.stats import pearsonr
from sklearn.metrics import f1_score
from src.visualization import plot_confusion
from src.visualization import plot_roc_curve
from src.visualization import plot_combined_roc
import numpy as np
import json

from sentence_transformers import SentenceTransformer
import numpy as np

# def compute_sts_scores(model, dataset):
#     scores = []
#     for s1, s2 in zip(dataset["sentence1"], dataset["sentence2"]):
#         emb = model.model.encode([s1, s2])
#         sim = (emb[0] @ emb[1]) / (np.linalg.norm(emb[0]) * np.linalg.norm(emb[1]))
#         scores.append((sim + 1) / 2)
#     return scores

def compute_sts_scores(dataset):
    model = SentenceTransformer('all-mpnet-base-v2')
    scores = []

    for s1, s2 in zip(dataset["sentence1"], dataset["sentence2"]):
        emb = model.encode([s1, s2])
        sim = (emb[0] @ emb[1]) / (np.linalg.norm(emb[0]) * np.linalg.norm(emb[1]))
        scores.append((sim + 1) / 2)

    return scores


def main():
    print("🚀 Starting Paraphrase Detection Project...\n")





    # =========================
    # MRPC TASK
    # =========================
    print("📥 Loading MRPC,QQP, PAWS dataset...")
    mrpc, qqp, paws = load_all_classification_data()
    

    print("🔗 Combining datasets...")
    train_data = combine_all(mrpc, qqp, paws)

    # Split train → train + validation
    train_size = int(0.9 * len(train_data))

    val_data = train_data.select(range(train_size, len(train_data)))
    train_data = train_data.select(range(train_size))

    # Test remains untouched
    test_data = mrpc["test"]


    print("🧹 Preprocessing datasets...")
    train_data = preprocess_dataset({"train": train_data})["train"]
    val_data = preprocess_dataset({"val": val_data})["val"]
    test_data = preprocess_dataset({"test": test_data})["test"]




    # BASELINE
    print("\n🔹 Running Baseline Model...")
    baseline_model = BaselineModel()
    baseline_model.train(train_data)


    baseline_scores = baseline_model.predict(test_data, return_proba=True)
    baseline_preds = (baseline_scores > 0.5).astype(int)
    
    print("\n--- BASELINE RESULTS ---")
    baseline_metrics = evaluate(
       test_data["label"],
       baseline_preds,
       baseline_scores
    )

   



    # SBERT INIT

    #print("\n🔹 Initializing SBERT Model...")
    # sbert_model = SBERTModel()
    
    #sbert_model = SBERTClassifier()
    #sbert_model.train(train_data)
    
    print("\n🔹 Initializing Cross-Encoder Model...")
    model = CrossEncoderModel()


    # #THRESHOLD TUNING
    # print("\n🔍 Tuning threshold...")
    # best_threshold = 0.5
    # best_f1 = 0

    # for t in [0.4, 0.5, 0.6, 0.7, 0.8]:
    #     preds, _ = sbert_model.predict(val_data, threshold=t)
    #     f1 = f1_score(val_data["label"], preds)

    #     if f1 > best_f1:
    #         best_f1 = f1
    #         best_threshold = t

    # print(f"🔥 Best Threshold: {best_threshold:.2f}")


    # with open("best_threshold.txt", "w") as f:
    #     f.write(str(best_threshold))


    # Final SBERT
    print("\n🔹 Running SBERT Model...")
    # sbert_preds, sbert_scores = sbert_model.predict(test_data, threshold=best_threshold)
    
    #sbert_scores = sbert_model.predict(test_data, return_proba=True)
    #sbert_preds = (sbert_scores > 0.5).astype(int)

    ce_scores = model.predict(test_data, return_proba=True)
    def classify(score):
        if score > 0.8:
            return 1   # strong paraphrase
        elif score > 0.6:
            return 1   # weak paraphrase (still considered paraphrase)
        elif score > 0.5:
            return 1   # paraphrase
        else:
            return 0

    ce_preds = [classify(s) for s in ce_scores]

    #print("\n--- SBERT RESULTS ---")
    # sbert_metrics = evaluate(
    #     test_data["label"],
    #     sbert_preds,
    #     sbert_scores
    # )

    print("\n--- Cross-Encoder RESULTS ---")
    ce_metrics = evaluate(
        test_data["label"],
        ce_preds,
        ce_scores
    )





    # =========================
    # STS TASK
    # =========================
    print("\n📥 Loading STS dataset...")
    sts_data = load_sts()

    print("🧹 Preprocessing STS...")
    sts_data = preprocess_dataset(sts_data)

    print("\n🔹 Running STS Similarity...")

    #pred_scores = compute_sts_scores(sbert_model, sts_data["validation"])
    pred_scores = compute_sts_scores(sts_data["validation"])
    true_scores = sts_data["validation"]["label"]

    correlation = pearsonr(pred_scores, true_scores)

    print("\n--- STS RESULTS ---")
    print("Pearson Correlation:", correlation[0])

 
 
 
 
 

 
 
 
    # =========================
    # VISUALIZATION
    # =========================
    print("\n📊 Generating graphs...")

    # plot_model_comparison(
    #     baseline_metrics["accuracy"],
    #     sbert_metrics["accuracy"],
    #     baseline_metrics["f1"],
    #     sbert_metrics["f1"]
    # )

    plot_model_comparison(
        baseline_metrics["accuracy"],
        ce_metrics["accuracy"],
        baseline_metrics["f1"],
        ce_metrics["f1"]
    )

    plot_confusion(test_data["label"], baseline_preds, "Baseline")
    #plot_confusion(test_data["label"], sbert_preds, "SBERT")
    plot_confusion(test_data["label"], ce_preds, "CrossEncoder")


    plot_roc_curve(
        test_data["label"],
        baseline_scores,
        "Baseline"
    )

    # plot_roc_curve(
    #     test_data["label"],
    #     sbert_scores,
    #     "SBERT"
    # )

    
    plot_roc_curve(test_data["label"], ce_scores, "CrossEncoder")

    plot_combined_roc(
        test_data["label"],
        baseline_scores,
        ce_scores
    )

    #Saving metrics
    
    with open("results/metrics.json", "w") as f:
        json.dump({
            "baseline": baseline_metrics,
            "CrossEncoder": ce_metrics
        }, f, indent=4)

   


    print("\n✅ Project Execution Completed!")

if __name__ == "__main__":
    main()