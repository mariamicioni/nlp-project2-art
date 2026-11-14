# Data loading and input format (slides "Preprocessing" and "Input/output format")
from datasets import load_dataset  # Hugging Face library that downloads datasets from the Hub


DATASET = "amarfurt/art-nlp-hs26"  # course version of ART on the Hugging Face Hub
CHECKPOINT = "google-bert/bert-base-uncased"  # model 2; model 1 uses its config with random weights
CHOICES = 2  # two hypotheses per example

def load_splits():
    # the three course splits, as on slide 9 of "Course Project HS26"
    train = load_dataset(DATASET, split="train")
    valid = load_dataset(DATASET, split="validation")
    test = load_dataset(DATASET, split="test")
    return train, valid, test  # three Dataset objects


def encode(examples, tokenizer):
    # a batch of examples -> 2 pairs per example: [CLS] O1 O2 [SEP] h_i [SEP]
    # adapted from preprocess_function in the Hugging Face guide "Multiple choice" (4 endings -> 2 hypotheses)
    contexts = [o1 + " " + o2 for o1, o2 in zip(examples["observation_1"], examples["observation_2"])]  # O1 O2 of each example
    first_sentences = [[context] * CHOICES for context in contexts]  # each context twice, once per hypothesis
    second_sentences = [[h1, h2] for h1, h2 in zip(examples["hypothesis_1"], examples["hypothesis_2"])]  # both hypotheses of each example
    first_sentences = sum(first_sentences, []) # flatten: [c1, c1, c2, c2...]
    second_sentences = sum(second_sentences, []) # flatten: [h1, h2, h1, h2, ...]
    tokenized = tokenizer(first_sentences, second_sentences, truncation=True) # pair i = first i + second i; no padding here
    encoded = {k: [v[i : i + CHOICES] for i in range(0, len(v), CHOICES)] for k, v in tokenized.items()} # unflatten: 2 pairs per example
    encoded["labels"] = [label - 1 for label in examples["label"]] # 1/2 -> 0/1 = index of the correct pair
    return encoded # input_ids, token_type_ids, attention_mask (2 pairs each) and labels

def encode_split(split, tokenizer):
    # encode a whole split before training (Dataset.map, as in the course exercise "Experiment Tracking")
    return split.map(encode, batched=True, fn_kwargs={"tokenizer": tokenizer}, remove_columns=split.column_names)