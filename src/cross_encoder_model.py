from sentence_transformers import CrossEncoder

class CrossEncoderModel:
    def __init__(self):
        self.model = CrossEncoder('cross-encoder/stsb-roberta-base')

    #  -------- RULE HELPERS --------

    def has_subject_object_swap(self, s1, s2):
        w1 = s1.lower().split()
        w2 = s2.lower().split()

        # same words but different order (stronger check)
        return sorted(w1) == sorted(w2) and w1 != w2

    def has_only_shift(self, s1, s2):
        return "only" in s1.lower() or "only" in s2.lower()

    def has_question_type_mismatch(self, s1, s2):
        q_words = ["who", "what", "when", "where", "why", "how"]

        def get_qword(s):
            for w in q_words:
                if s.lower().startswith(w):
                    return w
            return None

        q1 = get_qword(s1)
        q2 = get_qword(s2)

        return q1 is not None and q2 is not None and q1 != q2

    #  MAIN PREDICT
    def predict(self, dataset, return_proba=False):
        pairs = list(zip(dataset["sentence1"], dataset["sentence2"]))
        scores = self.model.predict(pairs).tolist()

        final_scores = []

        for i, base_score in enumerate(scores):
            s1, s2 = pairs[i]

            penalty = 1.0  # start with no penalty

            #  1. Question mismatch (strong signal)
            if self.has_question_type_mismatch(s1, s2):
                penalty *= 0.3

            # 2. Subject-object swap
            if self.has_subject_object_swap(s1, s2):
                penalty *= 0.5

            #  3. "only" shift
            if self.has_only_shift(s1, s2):
                penalty *= 0.7

            #  Apply penalty
            score = base_score * penalty

            #  Confidence calibration (VERY IMPORTANT)
            if score < 0.4:
                score = score * 0.8   # push clearly negative cases lower
            elif score > 0.85:
                score = min(score * 1.05, 1.0)  # boost strong ones slightly

            final_scores.append(score)

        if return_proba:
            return final_scores

        preds = [1 if s > 0.6 else 0 for s in final_scores]  # updated threshold
        return preds