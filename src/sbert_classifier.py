from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.linear_model import LogisticRegression

class SBERTClassifier:
    def __init__(self):
        self.model = SentenceTransformer('all-mpnet-base-v2')
        self.clf = LogisticRegression(max_iter=1000)

    # 🔧 Feature Engineering
    def build_features(self, emb1, emb2):
        return np.concatenate([
            emb1,                     # sentence 1
            emb2,                     # sentence 2
            np.abs(emb1 - emb2),      # difference
            emb1 * emb2               # element-wise product
        ])

    #  Training
    def train(self, dataset):
        sentences1 = dataset["sentence1"]
        sentences2 = dataset["sentence2"]
        labels = dataset["label"]

        emb1 = self.model.encode(sentences1, batch_size=32)
        emb2 = self.model.encode(sentences2, batch_size=32)

        features = [self.build_features(e1, e2) for e1, e2 in zip(emb1, emb2)]

        self.clf.fit(features, labels)

    # Prediction
    def predict(self, dataset, return_proba=False):
        sentences1 = dataset["sentence1"]
        sentences2 = dataset["sentence2"]

        emb1 = self.model.encode(sentences1, batch_size=32)
        emb2 = self.model.encode(sentences2, batch_size=32)

        features = [self.build_features(e1, e2) for e1, e2 in zip(emb1, emb2)]

        if return_proba:
            return self.clf.predict_proba(features)[:, 1]

        return self.clf.predict(features)