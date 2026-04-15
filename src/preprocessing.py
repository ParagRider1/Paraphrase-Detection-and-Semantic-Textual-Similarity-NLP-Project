import re
import contractions

def clean_text(text):
    if text is None:
        return ""

    # Lowercase
    text = text.lower()

    # Expand contractions (don't → do not)
    text = contractions.fix(text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def preprocess_dataset(dataset):
    for split in dataset:
        dataset[split] = dataset[split].map(
            lambda x: {
                "sentence1": clean_text(x["sentence1"]),
                "sentence2": clean_text(x["sentence2"])
            }
        )
    return dataset





# for sbert
#heavy preprocessing is bad
#light, semantic-preserving preprocessing is best