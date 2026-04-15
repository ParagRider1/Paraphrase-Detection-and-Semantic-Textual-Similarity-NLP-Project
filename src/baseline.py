from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

class BaselineModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words='english',
            norm='l2'
        )
        self.model = LogisticRegression(
            max_iter=1000,
            class_weight='balanced'
        )

    def prepare_data(self, dataset):
        features = []
        for s1, s2 in zip(dataset["sentence1"], dataset["sentence2"]):
            combined = s1 + " [SEP] " + s2
            reversed_combined = s2 + " [SEP] " + s1
            features.append(combined + " " + reversed_combined)
        return features

    def train(self, train_data):
        X = self.vectorizer.fit_transform(self.prepare_data(train_data))
        y = train_data["label"]
        self.model.fit(X, y)

    def predict(self, test_data, return_proba=False):
        X = self.vectorizer.transform(self.prepare_data(test_data))

        if return_proba:
            return self.model.predict_proba(X)[:, 1]

        return self.model.predict(X)