# Data loading and input format (slides "Preprocessing" and "Input/output format")
from datasets import load_dataset  # Hugging Face library that downloads datasets from the Hub

DATASET = "amarfurt/art-nlp-hs26"  # course version of ART on the Hugging Face Hub


def load_splits():
    # the three course splits, as on slide 9 of "Course Project HS26"
    train = load_dataset(DATASET, split="train")
    valid = load_dataset(DATASET, split="validation")
    test = load_dataset(DATASET, split="test")
    return train, valid, test  # three Dataset objects
