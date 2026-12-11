# Results of models 1, 2 and 3 for 04_results.ipynb: accuracy, confusion matrices, error analysis, order of the hypotheses in the LLM (DECISIONS.md, "Seeds and final evaluation")
# Input: predictions/final-runs.json and the CSV files of these 11 runs, written by src/predict.py and src/llm.py
import glob  # finds the done files of the 12 LLM configurations
import json  # reads the list of the final runs
import os  # file name without the folder

import matplotlib.pyplot as plt  # figures
import numpy as np  # sign of a difference, choice by condition
import pandas as pd  # tables
from sklearn.metrics import ConfusionMatrixDisplay  # draws a confusion matrix from labels and predictions
import wandb  # W&B tables for the results run

from src.llm import metrics  # the formulas of the LLM runs (acc, loss, share_1, in_format, acc_original, consistency), so the numbers are the same

SPLITS = ["train", "validation", "test"]  # the three course splits
SIZES = {"train": 16801, "validation": 1000, "test": 1532}  # examples per split ("Course Project HS26", slide 9); the LLM has 1,000 of train
SEEDS = [43, 44, 45, 46]  # mean and standard deviation over these seeds; seed 42 chose the learning rate and is shown separately
ERROR_SEED = 43  # confusion matrices and error analysis on this seed only, fixed in advance (DECISIONS.md)
MODELS = {"bert-random": "model 1", "bert-pretrained": "model 2", "llm": "model 3"}  # start of the run name -> model
EXPECTED = {"model 1": 0.52, "model 2": 0.60, "model 3": 0.63}  # expected test accuracy, EXPECTATIONS.md (13.11, before any experiment)
PROJECT_1 = {"averaged GloVe": 0.5029, "GRU": 0.5309}  # test accuracy of my Project 1 on the same course test set (EXPECTATIONS.md)


def model_of(run):
    # the model of a run, from the start of its name: bert-random-lr0.0001-bs151-ep10-seed43 -> "model 1"
    return next(model for start, model in MODELS.items() if run.startswith(start + "-"))


def seed_of(run):
    # the seed at the end of a BERT run name (...-seed43 -> 43); None for the LLM, which has no seed
    return int(run.rsplit("-seed", 1)[1]) if "-seed" in run else None


def load_predictions(folder="predictions"):
    # one long table of the 11 final runs: one row per run, split and example, with the columns split, model, seed and correct
    with open(f"{folder}/final-runs.json") as f:
        runs = list(json.load(f))  # the run names, fixed by src/predict.py before the first test prediction
    expected = [f"{model} {seed}" for model in ["model 1", "model 2"] for seed in [42] + SEEDS] + ["model 3 None"]  # seeds 42-46 of each BERT, one LLM run
    assert sorted(f"{model_of(run)} {seed_of(run)}" for run in runs) == sorted(expected), "final-runs.json does not have the 11 final runs"
    tables = []
    for run in runs:
        for split in SPLITS:
            table = pd.read_csv(f"{folder}/{run}-{split}.csv")  # run, index, label, pred, prob_0, prob_1; the LLM also has both orders
            assert (table["run"] == run).all(), f"{run}-{split}.csv contains the predictions of another run"  # model and seed below come from the file name
            table["split"], table["model"], table["seed"] = split, model_of(run), seed_of(run)
            tables.append(table)
    predictions = pd.concat(tables, ignore_index=True)  # the files below each other; BERT rows stay empty in the columns only the LLM has
    predictions["seed"] = predictions["seed"].astype("Int64")  # whole numbers and an empty value for the LLM, instead of 43.0 and NaN
    check_predictions(predictions, runs)  # stop before any number is computed if the files do not fit together
    predictions["correct"] = predictions["pred"] == predictions["label"]  # True where the model is right
    return predictions


def check_predictions(predictions, runs):
    # stop if the files do not fit together: other runs, missing or repeated examples, different labels, invalid probabilities
    assert sorted(predictions["run"].unique()) == sorted(runs), "the CSV files do not belong to the runs of final-runs.json"
    assert len(predictions.drop_duplicates(["run", "split"])) == len(runs) * len(SPLITS), "a CSV file is empty"  # every run on every split
    for (run, split), rows in predictions.groupby(["run", "split"]):
        expected = 1000 if split == "train" and model_of(run) == "model 3" else SIZES[split]  # the LLM has a 1,000-example subset of train
        assert len(rows) == expected, f"{run}-{split}.csv has {len(rows)} rows, not {expected}"
    assert not predictions.duplicated(["run", "split", "index"]).any(), "an example appears twice in one file"
    assert pd.api.types.is_integer_dtype(predictions["index"]), "an index is not a whole number"
    assert predictions["index"].between(0, predictions["split"].map(SIZES) - 1).all(), "an index outside its split"  # with the row counts: every example once
    assert (predictions.groupby(["split", "index"])["label"].nunique() == 1).all(), "two files have different labels for the same example"
    assert predictions["label"].isin([0, 1]).all() and predictions["pred"].isin([0, 1]).all(), "labels and predictions must be 0 (h1) or 1 (h2)"
    assert predictions["prob_0"].between(0, 1).all() and predictions["prob_1"].between(0, 1).all(), "a probability outside 0 to 1"
    assert ((predictions["prob_0"] + predictions["prob_1"] - 1).abs() < 1e-6).all(), "prob_0 + prob_1 is not 1"
    assert (predictions["pred"] == (predictions["prob_1"] > predictions["prob_0"]).astype(int)).all(), "pred is not the more likely hypothesis (tie: h1)"
    llm = predictions[predictions["model"] == "model 3"]
    assert llm[["prob_0_original", "prob_0_swapped", "in_format"]].notna().all().all(), "a value of the LLM is missing"  # NaN > 0.5 would count as an answer
    assert ((llm["prob_0"] - (llm["prob_0_original"] + llm["prob_0_swapped"]) / 2).abs() < 1e-6).all(), "prob_0 of the LLM is not the mean of both orders"


def run_accuracy(predictions):
    # accuracy of every final run on every split: rows = runs in the order of final-runs.json, columns = splits
    return predictions.groupby(["run", "split"], sort=False)["correct"].mean().unstack()[SPLITS]  # share of True = accuracy


def accuracy_table(predictions):
    # accuracy per model and split: mean and sample standard deviation over seeds 43-46, seed 42 alone, the one LLM run
    runs = run_accuracy(predictions)
    group = ["seeds 43-46" if seed_of(run) in SEEDS else "seed 42" if seed_of(run) == 42 else "one run" for run in runs.index]
    table = runs.groupby([runs.index.map(model_of), group], sort=False).agg(["mean", "std"])  # std divides by n - 1; empty for one run
    table.index.names = ["model", "runs"]
    return table


def baseline_accuracy(predictions):
    # accuracy of always answering h1 (label 0) on each split; h1 is the more frequent label of train (8,461 of 16,801)
    labels = predictions.drop_duplicates(["split", "index"])  # one row per example of a split; all runs have the same labels
    return labels.groupby("split")["label"].apply(lambda label: (label == 0).mean())[SPLITS]


def analysis_runs(predictions):
    # the rows of the three runs of the error analysis: seed 43 of models 1 and 2, and the LLM (isin: the empty LLM seed is not 43)
    return predictions[predictions["seed"].isin([ERROR_SEED]) | (predictions["model"] == "model 3")]


def plot_confusion_matrices(predictions, splits=("validation", "test"), path=None):
    # one confusion matrix per split (rows) and model (columns) as shares of each row: the diagonal is the accuracy on the examples with h1 and with h2;
    # one color scale from 0 to 1 for all matrices, so splits of different size can be compared; saved as an image for the slides if a path is given
    rows = analysis_runs(predictions)
    models = list(MODELS.values())  # model 1, model 2, model 3
    fig, axes = plt.subplots(len(splits), len(models), figsize=(3.3 * len(models) + 1, 3.2 * len(splits)), squeeze=False, layout="constrained")  # constrained: room for the color bar
    for i, split in enumerate(splits):
        for j, model in enumerate(models):
            part = rows[(rows["split"] == split) & (rows["model"] == model)]  # one run on one split
            matrix = ConfusionMatrixDisplay.from_predictions(part["label"], part["pred"], normalize="true", display_labels=["h1", "h2"], values_format=".2f",
                                                             cmap="Blues", im_kw={"vmin": 0, "vmax": 1}, colorbar=False, ax=axes[i, j])  # normalize="true": shares of each row
            for text, share in zip(matrix.text_.ravel(), matrix.confusion_matrix.ravel()):
                text.set_color("white" if share >= 0.72 else "black")  # from 0.72 on, white has more contrast than black on this blue (WCAG contrast ratio)
            seed = "" if model == "model 3" else f", seed {ERROR_SEED}"  # the LLM has no seed
            axes[i, j].set_title(f"{model}{seed}\n{split}, n = {len(part)}")  # two lines, so the titles do not overlap
            axes[i, j].set_xlabel("predicted hypothesis" if i == len(splits) - 1 else "")  # axis names only on the outer matrices
            axes[i, j].set_ylabel("correct hypothesis" if j == 0 else "")
    fig.colorbar(matrix.im_, ax=axes, label="share of the row")  # one scale for all matrices
    if path:
        fig.savefig(path, dpi=200)  # the file type comes from the ending of the path (.png)
    return fig


def per_example(predictions, values="correct", split="test"):
    # rows = examples of a split, columns = the three runs of the error analysis; values: "correct", "pred", "prob_0" or "prob_1"
    rows = analysis_runs(predictions)
    table = rows[rows["split"] == split].pivot(index="index", columns="model", values=values)  # one column per model
    return table.dropna().astype(rows[values].dtype)  # only examples of all three runs (the LLM has 1,000 of train); type as before the pivot


def example_groups(texts):
    # groups of examples defined only by the texts and labels, not by the predictions (texts: the split as a pandas table)
    words = texts[["observation_1", "observation_2", "hypothesis_1", "hypothesis_2"]].apply(lambda column: column.str.split().str.len())  # words per text
    correct_words = words["hypothesis_1"].where(texts["label"] == 1, words["hypothesis_2"])  # words of the correct hypothesis
    wrong_words = words["hypothesis_2"].where(texts["label"] == 1, words["hypothesis_1"])  # words of the wrong hypothesis
    return {"words in the example": pd.qcut(words.sum(axis=1), 3, labels=["short", "medium", "long"]),  # three groups of about the same size
            "correct hypothesis": "h" + texts["label"].astype(str),  # h1 or h2
            "length of the correct hypothesis": np.sign(correct_words - wrong_words).map({1: "longer", 0: "same length", -1: "shorter"})}


def accuracy_by_group(correct, groups):
    # accuracy of each model in each group of examples, with the number of examples n
    table = correct.groupby(groups, observed=True).mean()  # share of True per group and model
    table.insert(0, "n", correct.groupby(groups, observed=True).size())
    return table


def example_table(texts, pred, mask, n=3):
    # the first n examples where mask is True, in the order of the split (not chosen by hand), with the texts and every model's answer
    chosen = mask[mask].index[:n]
    table = texts.loc[chosen, ["observation_1", "hypothesis_1", "hypothesis_2", "observation_2"]].copy()
    table["correct"] = "h" + texts.loc[chosen, "label"].astype(str)  # dataset label 1/2 -> h1/h2
    for model in pred.columns:
        table[model] = "h" + (pred.loc[chosen, model] + 1).astype(str)  # prediction 0/1 -> h1/h2
    return table

def llm_order_table(predictions):
    # the LLM on each split: accuracy in the original order and after averaging both orders, how often both orders choose the same hypothesis
    rows = predictions[predictions["model"] == "model 3"]
    table = pd.DataFrame({split: metrics(rows[rows["split"] == split]) for split in SPLITS}).T  # rows = splits
    return table[["acc_original", "acc", "consistency", "share_1", "in_format", "loss"]]

def order_groups(predictions, split="test"):
    # LLM examples of a split in three groups: the same hypothesis in both orders, or the same position ("1" or "2") in both orders
    rows = predictions[(predictions["model"] == "model 3") & (predictions["split"] == split)]
    first = rows["prob_0_original"] >= 0.5  # answers "1" (= h1) in the original order, as share_1 in src/llm.py
    second = rows["prob_0_swapped"] > 0.5  # chooses h1 in the swapped order, where h1 is shown as "2"; a tie answers "1" (= h2)
    group = np.where(first == second, "same hypothesis", np.where(first, '"1" in both orders', '"2" in both orders'))  # first == second: consistency in src/llm.py
    table = pd.DataFrame({name: metrics(part) for name, part in rows.groupby(group)}).T  # the same formulas in each group
    table.insert(0, "n", pd.Series(group).value_counts())  # examples per group
    return table[["n", "acc_original", "acc", "loss"]]  # loss of a guess with 0.5 for both hypotheses: ln 2 = 0.693

def llm_configurations(folder="predictions"):
    # the 12 LLM configurations from their done files (src/llm.py), best first by the rule of DECISIONS.md: validation accuracy, tie: lower validation loss
    rows = []
    for path in sorted(glob.glob(f"{folder}/llm-*-done.json")):  # llm-<LLM>-<bits>-<shots>shot-swap-done.json; quick tests start with test-
        with open(path) as f:
            done = json.load(f)
        assert done["limit"] is None and done["train_examples"] == 1000 and done["swap"], f"{path} is not a full run"
        done["run"] = os.path.basename(path).removesuffix("-done.json")  # run name, as in final-runs.json
        rows.append(done)
    table = pd.DataFrame(rows)  # one row per configuration
    table["LLM"] = table["model"].str.split("/").str[1]  # Qwen/Qwen3-8B -> Qwen3-8B
    table["weights"] = table["bits"].map({8: "8-bit", 4: "4-bit NF4"})
    table = table.sort_values(["val_acc", "val_loss"], ascending=[False, True], ignore_index=True)  # the chosen configuration first
    with open(f"{folder}/final-runs.json") as f:
        chosen = [run for run in json.load(f) if run.startswith("llm-")]  # the LLM run that was run on test
    assert len(table) == 12 and chosen == [table.loc[0, "run"]], "the first row is not model 3"
    return table[["LLM", "weights", "shots", "train_acc", "val_acc", "val_loss", "val_acc_original", "val_consistency",
                  "val_share_1", "val_in_format", "val_seconds_per_example", "gpu_memory_gb"]]  # gpu_memory_gb: peak in GiB

def wandb_table(table):
    # a pandas table as a W&B table: the row names become a column ("row" if unnamed; a plain 0, 1, 2, ... is dropped),
    # two-level column names are joined ("test mean"), text and categories as strings
    table = table.reset_index(drop=isinstance(table.index, pd.RangeIndex)).rename(columns={"index": "row"})
    table.columns = [" ".join(str(part) for part in column if part != "") if isinstance(column, tuple) else str(column) for column in table.columns]
    return wandb.Table(dataframe=table.astype({column: str for column in table.select_dtypes(exclude="number").columns}))
