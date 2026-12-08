# Final predictions of models 1, 2 and 3: one CSV per run and split, for 04_results.ipynb (DECISIONS.md, "Seeds and final evaluation").
# Run it from the repository folder on the GPU, after all runs of src/sweep.py and src/llm.py:
# python -m src.predict --batch_size 151          train and validation of the 10 BERT runs (models 1 and 2, seeds 42-46 of the chosen learning rate)
#                                                 and the SHA-256 of their weight files (predictions/<run>-weights.json)
# python -m src.predict --batch_size 151 --test   only once, at the very end: test of the 10 BERT runs and of the chosen LLM variant;
#                                                 the 11 runs are first written to predictions/final-runs.json and cannot change afterwards
# On the GPUHub with flock -n logs/sweep.lock, like the other GPU jobs, so that two calls never run at the same time.
# The same command again skips the runs whose files are complete. Quick check: add --limit 32 (files and run names test-n32-..., never with --test).
# CSV columns, the same for all three models: run, index (row in the split), label and pred (0 = h1, 1 = h2), prob_0 and prob_1
# (probabilities of h1 and h2, float64, sum 1); the LLM files also have the columns of both orders and in_format.
import argparse  # reads the options of the command line
import hashlib  # SHA-256 fingerprint of a weight file
import json  # reads the done files, writes the list of the final runs and the fingerprints
import os  # checks which files exist, replaces a file

# GPU memory in segments that can grow, set before torch is imported, as in src/train.py and src/llm.py
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import pandas as pd  # table of predictions, saved as CSV
import torch  # device, softmax
from torch.utils.data import DataLoader  # cuts a dataset into batches
from transformers import AutoTokenizer, DataCollatorForMultipleChoice  # tokenizer and dynamic padding, as in src/train.py

from src import llm  # model 3: run names, check of a finished variant, loading, predictions, metrics and CSV writing of src/llm.py
from src.data import CHECKPOINT, encode_split, load_splits  # our functions from src/data.py
from src.models import load_model  # a finetuned model 1 or 2 from the weights of its best epoch
from src.sweep import GRID, is_finished  # learning rates, epochs and patience of the search; check of a finished run
from src.train import EVAL_BATCH_SIZE, WARMUP, run_name, run_settings  # the same run names, settings and evaluation batches as in training
from src.training import evaluate  # the same predictions as for the accuracy in W&B

SEEDS = [42, 43, 44, 45, 46]  # seed 42 of the learning rate search and the repetitions 43-46 (DECISIONS.md, "Seeds and final evaluation")
BITS = [4, 8]  # the two quantizations of model 3 (DECISIONS.md, "Model 3 (LLM)")
LLM_BATCH_SIZE = 8  # prompts per forward pass of model 3, in all runs and on test (DECISIONS.md, "Model 3 (LLM)")
SIZES = {"train": 16801, "validation": 1000, "test": 1532}  # examples per course split ("Course Project HS26", slide 9)


def read_json(path):
    # the content of a done file, of the list of the final runs or of a fingerprint
    with open(path) as f:
        return json.load(f)


def write_json(data, path):
    # first to another file, then one rename, as llm.write_csv: a stop during the writing never leaves half a file
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=1)  # readable: one entry per line
    os.replace(path + ".tmp", path)


def fingerprint(name):
    # SHA-256 of the weight file of a BERT run: the same value only for exactly the same bytes
    with open(f"checkpoints/{name}.pth", "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def complete(path, run, size):
    # True if the CSV exists with one valid row for each example 0, 1, ..., size - 1, all from this run; a damaged file stops with an error
    if not os.path.exists(path):
        return False
    table = pd.read_csv(path) if os.path.getsize(path) > 0 else pd.DataFrame()  # an empty file: a table without columns
    columns = ["run", "index", "label", "pred", "prob_0", "prob_1"]  # the columns of all three models
    valid = (set(columns) <= set(table.columns) and table[columns].notna().all().all()  # every column, no empty cell
             and (table["run"] == run).all() and table["index"].tolist() == list(range(size))  # this run, every example once and in order
             and table["label"].isin([0, 1]).all() and table["pred"].isin([0, 1]).all()  # 0 = h1, 1 = h2
             and table[["prob_0", "prob_1"]].ge(0).all().all()  # no negative probability
             and ((table["prob_0"] + table["prob_1"] - 1).abs() < 1e-6).all())  # sum 1, so also finite (float64 rounding is far below 1e-6)
    if not valid:
        raise ValueError(f"{path} is incomplete, damaged or from another run; delete it to predict it again")  # never skipped or overwritten silently
    return True


def finished_run(model, lr, batch_size, seed):
    # name of a BERT run of src/sweep.py ("random" or "pretrained"); an error if it is not finished with the settings of src/sweep.py
    grid = GRID[model]  # learning rates, epochs and patience of src/sweep.py
    name = run_name(model == "pretrained", lr, batch_size, grid["epochs"], seed)  # e.g. bert-pretrained-lr3e-05-bs151-ep4-seed43
    if not is_finished(name, run_settings(name, grid["patience"], WARMUP, seed, None, EVAL_BATCH_SIZE)):  # done file with these settings and weights
        raise ValueError(f"{name}: no done file with the settings of src/sweep.py, or no weights")
    return name


def bert_runs(batch_size):
    # models 1 and 2: the learning rate with the highest validation accuracy of seed 42 (tie: lower validation loss), then its runs with all seeds
    runs = []
    for model in ["random", "pretrained"]:  # model 1, then model 2
        results = []  # (minus accuracy, loss, learning rate) per seed-42 run: the smallest tuple is the best run
        for lr in GRID[model]["lrs"]:  # every learning rate of the search must be finished, with the same settings
            done = read_json(f"checkpoints/{finished_run(model, lr, batch_size, 42)}-done.json")  # settings, best_val_acc, best_val_loss, best_epoch
            results.append((-done["best_val_acc"], done["best_val_loss"], lr))
        lr = min(results)[2]  # highest accuracy first, then lower loss: the same rule as for the best epoch in fit()
        runs += [finished_run(model, lr, batch_size, seed) for seed in SEEDS]  # the chosen learning rate with every seed
    return runs


def best_llm():
    # model 3: the variant with the highest validation accuracy (tie: lower validation loss) of all 12; None while one is not finished
    results, dones = [], {}  # (minus accuracy, loss, name) per variant; the done file of each variant
    for model in llm.MODELS:
        for bits in BITS:
            for shots in llm.SHOTS:
                name = llm.run_name(model, bits, shots, swap=True)  # e.g. llm-qwen3-8b-4bit-2shot-swap
                config = {"model": model, "bits": bits, "quant_type": "nf4" if bits == 4 else None, "shots": shots, "swap": True,
                          "batch_size": LLM_BATCH_SIZE, "limit": None, "train_examples": 1000}  # the settings src/llm.py writes for this variant
                if not llm.is_finished(name, config):  # done file with other settings: an error; no done file or a missing CSV: not finished
                    return None  # no choice yet
                dones[name] = read_json(f"predictions/{name}-done.json")  # settings and metrics of the variant
                results.append((-dones[name]["val_acc"], dones[name]["val_loss"], name))
    name = min(results)[2]  # the same rule as for models 1 and 2
    return name, dones[name]


def freeze(runs, chosen, path="predictions/final-runs.json"):
    # the 11 runs of the final test with their done files, written before the first test prediction; every later call must find the same
    final = {name: read_json(f"checkpoints/{name}-done.json") for name in runs} | {chosen[0]: chosen[1]}  # run name -> done file
    if os.path.exists(path):
        if read_json(path) != final:  # another run chosen, or a run trained or prompted again
            raise ValueError(f"the chosen runs or their done files differ from {path}, written before the first test prediction")
        return  # the same 11 runs: a stopped final run continues
    write_json(final, path)


def predict_bert(name, splits, device, prefix=""):
    # one finetuned BERT run on the given splits: the table of predictions and the accuracy per split
    model = load_model(f"checkpoints/{name}.pth", device)  # weights of the best epoch (src/models.py)
    results = {}
    for split, (dataset, loader) in splits.items():
        _, accuracy, predictions, logits = evaluate(model, loader, device)  # the same function and batches as for the accuracy in W&B
        probabilities = torch.softmax(logits.double(), dim=1).numpy()  # float64: two scores that differ only a little do not round to 0.5 and 0.5
        table = pd.DataFrame({"run": prefix + name, "index": range(len(dataset)),  # a quick check has test-n<limit>- in the run name too
                              "label": [label - 1 for label in dataset["label"]],  # 1/2 -> 0/1, as in encode()
                              "pred": predictions.numpy(), "prob_0": probabilities[:, 0], "prob_1": probabilities[:, 1]})
        results[split] = (table, accuracy)
    return results


def predict_llm(name, done, train, test):
    # the chosen LLM variant on test with exactly its validation settings: model, quantization, few-shot examples, both orders, batch size
    model, tokenizer = llm.load_llm(done["model"], done["bits"])
    shots = train.select(done["shot_indices"])  # the same few-shot examples as on train and validation
    table = llm.predict(model, tokenizer, test, shots, done["swap"], done["batch_size"])  # all test examples
    table.insert(0, "run", name)  # as in the train and validation files of src/llm.py
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, required=True)  # training batch size of the BERT runs, part of their names (151, DECISIONS.md)
    parser.add_argument("--test", action="store_true")  # the final evaluation on test, only once
    parser.add_argument("--limit", type=int, default=None)  # only the first examples of train and validation: a quick check of the script
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= SIZES["validation"]:
        parser.error(f"--limit must be between 1 and {SIZES['validation']}, the size of validation")  # 0 would otherwise mean "all examples"
    if args.test and args.limit is not None:
        parser.error("--limit cannot be combined with --test")  # quick checks never touch the test split
    names = ["test"] if args.test else ["train", "validation"]  # the test split only in the final run
    prefix = f"test-n{args.limit}-" if args.limit else ""  # a quick check never overwrites the real files
    try:
        runs = bert_runs(args.batch_size)  # the 10 BERT runs
        chosen = best_llm()  # (name, done file) of model 3, or None
        print("models 1 and 2:", ", ".join(runs), flush=True)
        if chosen:
            print(f"model 3: {chosen[0]} (val_acc {chosen[1]['val_acc']:.4f}, val_loss {chosen[1]['val_loss']:.4f})", flush=True)
        else:
            print("model 3: not all 12 variants are finished", flush=True)
        if args.test:  # checked before the test split is loaded
            if chosen is None:
                raise ValueError("the test needs all 12 LLM variants")
            # test only after train and validation; the LLM train file has only the 1,000 train examples, best_llm() checked that it exists
            for name, split in [(name, split) for name in runs for split in ["train", "validation"]] + [(chosen[0], "validation")]:
                if not complete(f"predictions/{name}-{split}.csv", name, SIZES[split]):
                    raise ValueError(f"first the {split} predictions of {name}")
            for name in runs:  # the same weights as for the validation predictions, whose accuracy was compared with training
                path = f"predictions/{name}-weights.json"
                if not os.path.exists(path) or read_json(path).get("sha256") != fingerprint(name):
                    raise ValueError(f"checkpoints/{name}.pth is not the weight file of its validation predictions ({path} missing or different)")
            indices = chosen[1]["shot_indices"]  # the few-shot examples of model 3 on validation, used again on test
            if len(indices) != chosen[1]["shots"] or len(set(indices)) != len(indices) or not all(0 <= i < SIZES["train"] for i in indices):
                raise ValueError(f"{chosen[0]}: the done file does not list {chosen[1]['shots']} different train examples for the prompts")
            final = runs + [chosen[0]]  # the 11 runs of the test
            other = [file for file in os.listdir("predictions") if file.endswith("-test.csv") and file.removesuffix("-test.csv") not in final]
            if other:  # the test split was already used for another choice
                raise ValueError(f"test predictions of other runs exist: {', '.join(sorted(other))}")
            freeze(runs, chosen)  # from here on the 11 runs of the test are fixed
        # the runs with a missing file; a quick check has `limit` rows per file
        todo = [name for name in runs
                if not all(complete(f"predictions/{prefix}{name}-{split}.csv", prefix + name, args.limit or SIZES[split]) for split in names)]
        llm_todo = args.test and not complete(f"predictions/{chosen[0]}-test.csv", chosen[0], SIZES["test"])  # model 3: only on test
    except ValueError as error:
        parser.error(str(error))  # stops with the message
    for name in [name for name in runs if name not in todo] + ([chosen[0]] if args.test and not llm_todo else []):
        print("skip (finished):", name, flush=True)  # each split of a run is predicted once
    if not todo and not llm_todo:
        return  # all files are complete: nothing is loaded, not even the test split

    datasets = dict(zip(names, load_splits(names)))  # only these splits are loaded
    if args.limit:
        datasets = {split: dataset.select(range(args.limit)) for split, dataset in datasets.items()}  # the first examples only
    if todo:  # models 1 and 2
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)  # the same tokenizer as in training
        collator = DataCollatorForMultipleChoice(tokenizer=tokenizer)  # pads each batch to its longest pair
        # no shuffling: row i = example i; EVAL_BATCH_SIZE: the same batches as in the evaluation during training
        splits = {split: (dataset, DataLoader(encode_split(dataset, tokenizer), batch_size=EVAL_BATCH_SIZE, collate_fn=collator))
                  for split, dataset in datasets.items()}
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        os.makedirs("predictions", exist_ok=True)  # folder for the CSV files
        for name in todo:
            results = predict_bert(name, splits, device, prefix)
            if "validation" in results and not args.limit:  # the saved weights must give the validation accuracy of their epoch again
                table = results["validation"][0]
                correct = int((table["pred"] == table["label"]).sum())  # correct validation examples now
                expected = round(read_json(f"checkpoints/{name}-done.json")["best_val_acc"] * len(table))  # correct examples in training
                if abs(correct - expected) > 1:  # counted in examples, not in float32 accuracies; more than one apart: wrong weights
                    raise ValueError(f"{name}: {correct} correct validation examples, but {expected} in training")
            if not args.test:  # before the CSV files, so that complete files always have it; --test compares it with the weight file
                write_json({"sha256": fingerprint(name)}, f"predictions/{prefix}{name}-weights.json")
            for split, (table, _) in results.items():
                llm.write_csv(table, f"predictions/{prefix}{name}-{split}.csv")  # first to another file, then one rename
            print(name, {split: round(accuracy, 4) for split, (_, accuracy) in results.items()}, flush=True)

    if llm_todo:  # model 3: only the variant chosen on validation
        name, done = chosen
        torch.cuda.empty_cache()  # gives the GPU memory that PyTorch still keeps from the BERT runs back, before the 8B model is loaded
        table = predict_llm(name, done, load_splits(["train"])[0], datasets["test"])  # train only for the few-shot examples
        llm.write_csv(table, f"predictions/{name}-test.csv")
        print(name, {f"test_{k}": round(v, 4) for k, v in llm.metrics(table).items()}, flush=True)


if __name__ == "__main__":  # only when the file is run as a script
    main()  # all predictions of one call
