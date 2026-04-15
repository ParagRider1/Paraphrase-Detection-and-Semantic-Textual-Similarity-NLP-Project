from datasets import load_dataset

def load_mrpc():
    return load_dataset("glue", "mrpc")

def load_sts():
    return load_dataset("glue", "stsb")


def load_qqp():
    return load_dataset("glue", "qqp")

def load_paws():
    return load_dataset("paws", "labeled_final")



def load_all_classification_data():
    mrpc = load_dataset("glue", "mrpc")
    qqp = load_dataset("glue", "qqp")
    paws = load_dataset("paws", "labeled_final")

    return mrpc, qqp, paws

def standardize_dataset(ds, s1_key, s2_key, label_key):
    return ds.map(lambda x: {
        "sentence1": x[s1_key],
        "sentence2": x[s2_key],
        "label": int(x[label_key])
    })


def combine_all(mrpc, qqp, paws):
    mrpc_train = standardize_dataset(mrpc["train"], "sentence1", "sentence2", "label")
    qqp_train = standardize_dataset(qqp["train"], "question1", "question2", "label")
    paws_train = standardize_dataset(paws["train"], "sentence1", "sentence2", "label")

    combined_train = mrpc_train.concatenate(qqp_train).concatenate(paws_train)

    return combined_train

def combine_datasets(ds1, ds2):
    combined = {}
    for split in ds1:
        if split in ds2:
            combined[split] = ds1[split].concatenate(ds2[split])
    return combined




