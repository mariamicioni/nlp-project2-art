# Model 3: an LLM that is only prompted, never trained ("We finetune 1 and 2, and prompt engineer the LLM", Project 2 description)
# Run it from the repository folder on the GPU: one LLM and one quantization per command, all three prompt variants.
# All 12 configurations = 4 commands: each LLM in MODELS with --bits 4 and with --bits 8, e.g.
# python -m src.llm --model Qwen/Qwen3-8B --bits 4
# The same command again skips the finished variants. Quick test: add --limit 20 (run names test-n20-...).
# Output per variant: predictions/<name>-train.csv, predictions/<name>-validation.csv, predictions/<name>-done.json, one W&B run.
import argparse  # reads the options of the command line
import json  # writes the done file of a variant
import os  # creates the folder for the predictions, checks which files exist, replaces a file
import random  # fixed random order of the training examples
import time  # measures the seconds of a run

# GPU memory in segments that can grow, set before torch is imported, as in src/train.py: prompts of different lengths
# otherwise leave free pieces of memory that later batches do not fit into
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np  # where() and log() on whole columns
import pandas as pd  # table of predictions, saved as CSV
import torch
import wandb
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # LLM, its tokenizer, quantization settings

from src.data import load_splits  # our function from src/data.py

MODELS = ["Qwen/Qwen3-8B", "swiss-ai/Apertus-8B-Instruct-2509"]  # the two candidates for model 3 (8.19B and 8.05B parameters, Apache-2.0, not gated)
SHOTS = [0, 2, 4]  # the prompt variants: number of few-shot examples
INSTRUCTION = ("You are given two observations and two hypotheses. Choose the hypothesis that more plausibly explains "
               "what happened between Observation 1 and Observation 2. Answer with 1 or 2 only.")  # system message of every prompt


def load_llm(model_name, bits=4):
    # bits=4 or 8: quantized weights (bitsandbytes, GPU only); bits=0: full weights (small test model on the CPU)
    tokenizer = AutoTokenizer.from_pretrained(model_name)  # tokenizer with the chat template of the model
    tokenizer.padding_side = "left"  # padding goes to the left, so the last position of every prompt is a real token
    quantization = None  # bits=0: no quantization
    if bits == 4:
        # 4-bit NormalFloat for storage, bfloat16 for computation ("Efficiency Techniques", slides 14 and 23); without quant_type it would be "fp4"
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    if bits == 8:
        quantization = BitsAndBytesConfig(load_in_8bit=True)  # 8-bit weights
    dtype = torch.bfloat16 if bits else torch.float32  # type of the parts that are not quantized
    device_map = 0 if bits else None  # quantized: the whole model on GPU 0, an error if it does not fit (never layers on the CPU); bits=0: CPU
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quantization, dtype=dtype, device_map=device_map)
    model.eval()  # dropout off
    return model, tokenizer


def run_name(model_name, bits, shots, swap, limit=None):
    # readable W&B name, e.g. llm-qwen3-8b-4bit-2shot-swap; quick tests and small test models get the prefix "test-"
    name = f"llm-{model_name.split('/')[-1].lower()}-{f'{bits}bit' if bits else 'full'}-{shots}shot"  # model, precision, number of examples
    if swap:
        name += "-swap"  # both orders of the hypotheses, averaged
    if limit:
        return f"test-n{limit}-{name}"  # quick test with the first `limit` examples
    return name if model_name in MODELS else f"test-{name}"  # a small model on the PC is also only a test


def format_example(example, swap=False):
    # the text of one example; swap=True: the two hypotheses change places
    h1, h2 = example["hypothesis_1"], example["hypothesis_2"]  # original order
    if swap:
        h1, h2 = h2, h1  # hypothesis 2 is now shown as "Hypothesis 1"
    return (f"Observation 1: {example['observation_1']}\nObservation 2: {example['observation_2']}\n"
            f"Hypothesis 1: {h1}\nHypothesis 2: {h2}")  # four lines


def build_prompt(example, tokenizer, shots=(), swap=False):
    # chat: instruction, the few-shot examples as earlier turns, then the example itself
    messages = [{"role": "system", "content": INSTRUCTION}]  # the task
    for shot in shots:  # zero-shot: shots is empty
        messages.append({"role": "user", "content": format_example(shot)})  # a training example in the same format
        messages.append({"role": "assistant", "content": str(shot["label"])})  # its correct answer, "1" or "2"
    messages.append({"role": "user", "content": format_example(example, swap)})  # the example to answer
    # tokenize=False: text, not numbers; add_generation_prompt=True: ends where the answer starts; enable_thinking=False: no reasoning text
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def pick_shots(train, shots, seed=42):
    # indices of few-shot examples from train: half with label 1, half with label 2, the same in every run
    # balanced and alternating 1, 2, 1, 2 with seed 42 is our own choice (Zhao et al., 2021, only show that the choice and order matter)
    assert shots >= 0 and shots % 2 == 0, "an even number of shots (0, 2, 4, ...), so both labels appear equally often"
    order = random.Random(seed).sample(range(len(train)), len(train))  # all train indices in a fixed random order
    labels = list(train["label"])  # 1 or 2 per training example
    ones = [i for i in order if labels[i] == 1][: shots // 2]  # the first examples with label 1
    twos = [i for i in order if labels[i] == 2][: shots // 2]  # the first examples with label 2
    assert len(ones) == len(twos) == shots // 2, "not enough training examples of one label"
    return [i for pair in zip(ones, twos) for i in pair]  # labels alternate: 1, 2, 1, 2


def train_subset(train, size, exclude, seed=42):
    # a fixed random part of train for the "train accuracy" of the LLM, without the few-shot examples
    order = random.Random(seed + 1).sample(range(len(train)), len(train))  # another fixed random order
    return sorted([i for i in order if i not in exclude][:size])  # rows in train of the first `size` examples that are not few-shot examples


def answer_ids(tokenizer):
    # token numbers of the answers "1" and "2"
    ids = [tokenizer.encode(answer, add_special_tokens=False) for answer in ["1", "2"]]  # each answer as a list of token numbers
    assert all(len(i) == 1 for i in ids)  # each answer must be exactly one token
    return [ids[0][0], ids[1][0]]


def score(model, tokenizer, prompts):
    # for each prompt: [P("1"), P("2")], softmax over the logits of "1" and "2" at the position of the answer, shape (prompts, 2);
    # and True if "1" or "2" is the most likely next token of the whole vocabulary (output format, "Project Discussions", slide 22)
    batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)  # the chat template already added the special tokens
    with torch.no_grad():  # no gradients needed
        # logits_to_keep=1: scores only for the last position (saves GPU memory); use_cache=False: no cache for later tokens
        logits = model(**batch, logits_to_keep=1, use_cache=False).logits  # (prompts, 1, vocabulary)
    last = logits[:, -1, :]  # scores for the next token after the prompt (left padding: the last position is real)
    ids = answer_ids(tokenizer)  # token numbers of "1" and "2"
    top = last.argmax(dim=1)  # the most likely next token: the first token of greedy decoding ("Text Generation", slide 10)
    in_format = (top == ids[0]) | (top == ids[1])  # True if that token is "1" or "2"
    two = last[:, ids].double()  # only the logits of "1" and "2": (prompts, 2); float64, so small probabilities do not round to 0
    assert torch.isfinite(two).all(), "a logit of '1' or '2' is NaN or infinite"  # e.g. an overflow in 16-bit: stop instead of writing wrong results
    return torch.softmax(two, dim=1).cpu().numpy(), in_format.cpu().numpy()  # both probabilities directly, not P("2") = 1 - P("1")


def predict(model, tokenizer, split, shots=(), swap=False, batch_size=8, indices=None):
    # one row per example: index, label, pred, prob_0, prob_1 (same CSV format as src/predict.py: 0 = h1, 1 = h2) and in_format;
    # with swap also prob_0_original and prob_0_swapped
    indices = list(range(len(split))) if indices is None else list(indices)  # rows of the split to predict; None: all rows
    labels, original, swapped, in_format = [], [], [], []  # labels, [P(h1), P(h2)] in the original and in the swapped order, format check
    for start in range(0, len(indices), batch_size):
        examples = [split[i] for i in indices[start : start + batch_size]]  # one batch of examples
        labels.extend(e["label"] - 1 for e in examples)  # label 1/2 -> 0/1
        probabilities, formatted = score(model, tokenizer, [build_prompt(e, tokenizer, shots) for e in examples])  # [P("1"), P("2")] = [P(h1), P(h2)]
        original.extend(probabilities)
        in_format.extend(formatted)  # the format check in the original order only
        if swap:  # hypothesis 1 is now shown as "Hypothesis 2": the two columns change places
            swapped.extend(score(model, tokenizer, [build_prompt(e, tokenizer, shots, swap=True) for e in examples])[0][:, ::-1])
    table = pd.DataFrame({"index": indices, "label": labels})  # index = row of the example in the split
    original = np.array(original, dtype=float)  # (examples, 2)
    table["prob_0"], table["prob_1"] = original[:, 0], original[:, 1]  # P(hypothesis 1), P(hypothesis 2)
    if swap:
        swapped = np.array(swapped, dtype=float)  # (examples, 2), already in the order h1, h2
        table["prob_0_original"], table["prob_0_swapped"] = original[:, 0], swapped[:, 0]  # both orders are kept
        table["prob_0"] = (original[:, 0] + swapped[:, 0]) / 2  # permutation averaging
        table["prob_1"] = (original[:, 1] + swapped[:, 1]) / 2  # averaged directly, not 1 - prob_0
    table["pred"] = np.where(table["prob_1"] > table["prob_0"], 1, 0)  # higher probability; a tie gives h1, as argmax in src/training.py and the check in src/results.py
    table["in_format"] = in_format  # True: "1" or "2" was the most likely next token (original order)
    swap_columns = [c for c in table.columns if c.endswith(("original", "swapped"))]  # only after a swap run
    return table[["index", "label", "pred", "prob_0", "prob_1"] + swap_columns + ["in_format"]]


def metrics(table):
    # accuracy, loss, share of the answer "1", format check; after a swap run also the swap check
    correct = np.where(table["label"] == 0, table["prob_0"], table["prob_1"])  # probability of the correct hypothesis
    first = table["prob_0_original"] if "prob_0_original" in table else table["prob_0"]  # P("1") in the original order
    result = {"acc": (table["pred"] == table["label"]).mean(),  # share of correct predictions
              "loss": -np.log(correct).mean(),  # cross-entropy over the 2 answers (both probabilities in float64, see score())
              "share_1": (first >= 0.5).mean(),  # how often the model answers "1" in the original order (tie = "1", as in pred)
              "in_format": table["in_format"].mean()}  # share of prompts where greedy decoding would start with "1" or "2"
    if "prob_0_swapped" in table:
        result["acc_original"] = (np.where(first >= 0.5, 0, 1) == table["label"]).mean()  # accuracy in the original order, no averaging
        # same hypothesis chosen in both orders; a tie picks the hypothesis shown first, which is h2 in the swapped order, so ">" there
        result["consistency"] = ((first >= 0.5) == (table["prob_0_swapped"] > 0.5)).mean()
    return {k: float(v) for k, v in result.items()}  # plain numbers for W&B


def write_csv(table, path):
    # first to another file, then one rename: a stop during the writing never leaves half a file under the final name
    table.to_csv(path + ".tmp", index=False)  # index=False: no extra column with the row numbers of the table
    os.replace(path + ".tmp", path)


def run_variant(model, tokenizer, name, splits, config, shots=(), swap=False, batch_size=8):
    # one prompt variant on train and validation: one W&B run, predictions/<name>-<split>.csv, then the done file
    # splits: {"train": (split, rows), "validation": (split, rows)}; rows=None: all rows of the split
    wandb.init(project="nlp-project2-art", name=name, config=config)  # same project as models 1 and 2
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()  # the peak is measured from here
    row, tables = {}, {}  # all numbers of this run; the predictions of each split
    for split_name, (split, indices) in splits.items():
        prefix = "val" if split_name == "validation" else split_name  # metric names as for models 1 and 2 (val_acc), file names as in src/predict.py (validation)
        start = time.perf_counter()  # clock before the split
        tables[split_name] = predict(model, tokenizer, split, shots, swap, batch_size, indices)
        row[f"{prefix}_seconds_per_example"] = (time.perf_counter() - start) / len(tables[split_name])  # speed
        row.update({f"{prefix}_{k}": v for k, v in metrics(tables[split_name]).items()})  # train_acc, val_acc, val_loss, ...
        print(name, {k: round(v, 4) for k, v in row.items() if k.startswith(prefix)}, flush=True)  # at once in the log of nohup
    if torch.cuda.is_available():
        row["gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1024**3  # peak memory of the tensors, as for models 1 and 2
        print(name, "gpu_memory_gb:", round(row["gpu_memory_gb"], 2), flush=True)  # the peak in the log of nohup too
    os.makedirs("predictions", exist_ok=True)  # folder for the CSV files
    for split_name, table in tables.items():
        table.insert(0, "run", name)  # which prompt variant made the predictions, as in src/predict.py
        write_csv(table, f"predictions/{name}-{split_name}.csv")  # e.g. predictions/llm-qwen3-8b-4bit-2shot-swap-validation.csv
    wandb.log(row)  # one point per metric
    # the summary names of models 1 and 2, so that all runs can be ordered by validation accuracy in one column
    wandb.run.summary.update({f"best_{k}": row[k] for k in ["train_acc", "train_loss", "val_acc", "val_loss"]})
    wandb.finish()  # close the W&B run
    path = f"predictions/{name}-done.json"  # marker "finished", written last: a variant with a done file has both CSV files and a complete W&B run
    with open(path + ".tmp", "w") as f:
        json.dump(config | row, f)  # the settings and all numbers of the variant, first to another file (as the done file of models 1 and 2)
    os.replace(path + ".tmp", path)  # one rename: a stop during the writing never leaves half a done file
    return row


def is_finished(name, config):
    # True only if the variant was finished with the same settings and both CSV files exist
    path = f"predictions/{name}-done.json"
    if not os.path.exists(path):
        return False  # not finished: the variant runs
    with open(path) as f:
        done = json.load(f)  # a damaged file stops here with an error instead of being skipped
    if {k: done.get(k) for k in config} != config:  # e.g. another batch size
        raise ValueError(f"{path} was written with other settings; delete it to run this variant again")  # never skipped or overwritten silently
    return all(os.path.exists(f"predictions/{name}-{split}.csv") for split in ["train", "validation"])  # a missing CSV file: the variant runs again


def main():
    parser = argparse.ArgumentParser()  # the options of one LLM with one quantization
    parser.add_argument("--model", default=MODELS[0])  # name of the LLM on the Hugging Face Hub
    parser.add_argument("--bits", type=int, choices=[0, 4, 8], default=4)  # 4 or 8: quantized on the GPU; 0: full weights, only for a small test model on the CPU
    parser.add_argument("--shots", type=int, nargs="+", choices=SHOTS, default=SHOTS)  # prompt variants; all three if not given
    parser.add_argument("--batch_size", type=int, default=8)  # prompts per forward pass; the same in every run (in bfloat16 the padding of a batch changes the results a little)
    parser.add_argument("--limit", type=int, default=None)  # only the first examples: a quick test of the whole script
    args = parser.parse_args()  # the values from the command line
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")  # --limit 0 would otherwise mean "all examples"
    if args.batch_size < 1:
        parser.error("--batch_size must be at least 1")
    if args.bits and not torch.cuda.is_available():
        parser.error("--bits 4 or 8 needs a GPU; --bits 0 runs on the CPU")  # instead of a very slow run on the CPU

    train, valid = load_splits(["train", "validation"])  # the test split is not loaded here
    if args.limit is not None and args.limit > len(valid):
        parser.error(f"--limit must be at most {len(valid)}, the size of validation")  # checked before the model is loaded
    pool = pick_shots(train, max(SHOTS))  # 4 few-shot examples from the full train split, also in a quick test; 2-shot uses the first two
    rows = train_subset(train, args.limit or 1000, exclude=pool)  # the same 1,000 train examples for all variants, none of them a few-shot example
    splits = {"train": (train, rows), "validation": (valid, range(args.limit) if args.limit else None)}  # None: all of validation
    model, tokenizer = None, None  # loaded only if a variant is not finished
    for k in args.shots:  # one prompt variant after the other
        name = run_name(args.model, args.bits, k, swap=True, limit=args.limit)  # e.g. llm-qwen3-8b-4bit-2shot-swap
        config = {"model": args.model, "bits": args.bits, "quant_type": "nf4" if args.bits == 4 else None, "shots": k, "swap": True,
                  "shot_indices": pool[:k], "batch_size": args.batch_size, "limit": args.limit, "train_examples": len(rows)}  # all settings of the variant
        if is_finished(name, config):  # finished before with the same settings
            print("skip (finished):", name, flush=True)
            continue
        if model is None:
            model, tokenizer = load_llm(args.model, args.bits)  # once for all variants of this command
        shots = train.select(pool[:k])  # the first k examples of the pool; k=0: none
        print(build_prompt(valid[0], tokenizer, shots), flush=True)  # look at the prompt ("Project Discussions", slide 85)
        run_variant(model, tokenizer, name, splits, config, shots, swap=True, batch_size=args.batch_size)


if __name__ == "__main__":  # only when the file is run as a script
    main()  # all variants of one LLM with one quantization
