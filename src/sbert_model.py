from sentence_transformers import SentenceTransformer, util
import re
import torch
from transformers import pipeline

NEGATIONS = {"not", "no", "never", "n't"}


OPPOSITES = {
    ("boy", "girl"),
    ("man", "woman"),
    ("male", "female"),
    ("yes", "no"), 
    ("true", "false")
}

def has_opposite_words(s1, s2):
    words1 = set(s1.lower().split())
    words2 = set(s2.lower().split())

    for w1, w2 in OPPOSITES:
        if (w1 in words1 and w2 in words2) or (w2 in words1 and w1 in words2):
            return True
    return False


def has_negation(sentence):
    words = set(re.findall(r"\b\w+\b", sentence.lower()))
    return any(n in words for n in NEGATIONS)

class SBERTModel:
    def __init__(self):
        self.model = SentenceTransformer('all-mpnet-base-v2')
        self.nli = pipeline(
             "text-classification",
              model="cross-encoder/nli-deberta-v3-base",
              device=0 if torch.cuda.is_available() else -1
        )
        self.model.eval()

    def is_contradiction(self, s1, s2):
        result = self.nli(f"{s1} </s> {s2}")[0]
        return result['label'] == 'CONTRADICTION'


    def batch_contradictions(self, sentences1, sentences2):
        inputs = [f"{s1} </s> {s2}" for s1, s2 in zip(sentences1, sentences2)]
        results = self.nli(inputs, batch_size=16, truncation=True)

        return [res['label'] == 'CONTRADICTION' for res in results]
    

    def similarity(self, s1, s2, use_rules=True):
        # Encode once (efficient)
        with torch.no_grad():
           embeddings = self.model.encode([s1, s2], convert_to_tensor=True)
           emb1, emb2 = embeddings[0], embeddings[1]

        # Cosine similarity
        score = util.cos_sim(emb1, emb2).item()

        # Normalize to [0,1]
        score = (score + 1) / 2

        if use_rules:
            # Negation penalty (softer)
            if has_negation(s1) != has_negation(s2):
                score *= 0.7   # earlier 0.5 was too harsh

            # Opposite words penalty (slightly softer)
            if has_opposite_words(s1, s2):
                score *= 0.5   # earlier 0.3 too aggressive

            # NLI contradiction (strong override)
            if self.is_contradiction(s1, s2):
                score = 0.0

        return score  


    def predict(self, dataset, threshold=0.75, use_rules=True):
        sentences1 = dataset["sentence1"]
        sentences2 = dataset["sentence2"]
        with torch.no_grad():
            embeddings1 = self.model.encode(sentences1, convert_to_tensor=True, batch_size=32)
            embeddings2 = self.model.encode(sentences2, convert_to_tensor=True, batch_size=32)

        scores = (embeddings1 * embeddings2).sum(dim=1)

        # Normalize from [-1,1] → [0,1]
        scores = (scores + 1) / 2

        scores = scores.detach().cpu().tolist()

        # --- SMART NLI FILTER ---
        
        contradictions = [False] * len(scores)

        # Only check uncertain cases
        uncertain_idx = [i for i, s in enumerate(scores) if 0.4 < s < 0.8]

        if uncertain_idx:
            s1_subset = [sentences1[i] for i in uncertain_idx]
            s2_subset = [sentences2[i] for i in uncertain_idx]

            subset_results = self.batch_contradictions(s1_subset, s2_subset)

            for idx, val in zip(uncertain_idx, subset_results):
                contradictions[idx] = val

        
        preds = []
        final_scores = []

        for i, score in enumerate(scores):

            if use_rules:
                if has_negation(sentences1[i]) != has_negation(sentences2[i]):
                    score *= 0.7

                if contradictions[i]:
                    score = 0.0

                if has_opposite_words(sentences1[i], sentences2[i]):
                    score *= 0.5

            

            final_scores.append(score)
            preds.append(1 if score > threshold else 0)

        return preds, final_scores