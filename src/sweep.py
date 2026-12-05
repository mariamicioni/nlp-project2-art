# Learning rate search for models 1 and 2: 4 learning rates per model with seed 42, one run after the other. Run it from the repository folder:
# python -m src.sweep  (all 8 runs)
# python -m src.sweep --model pretrained (only the 4 runs of model 2)
# Then the chosen learning rate of each model again with seeds 43-46 (DECISIONS.md, "Seeds and final evaluation"), e.g.:
# python -m src.sweep --model pretrained --lr 3e-5 --seeds 43 44 45 46
# The same command again skips the finished runs and continues a stopped one.
import argparse # reads the options of the command line
import json # reads the done file of a run
import os # checks which files exist
import subprocess # starts each run as its own process, so the GPU memory is free after it
import sys # path of the Python that runs this script

from src.train import EVAL_BATCH_SIZE, WARMUP, run_name, run_settings # the same run names, settings and defaults as in src/train.py

# Same number of runs per model ("Project Discussions", slide 67). Learning rates in exponential steps (slides 41 and 52).
GRID = {
    # model 1 starts from random weights: values around 1e-4, the learning rate of BERT's pretraining (Devlin et al., 2019, A.2);
    # more epochs, because nothing is pretrained (slide 41: "Difficult task: More epochs necessary to find patterns"); 10 is the largest value in ART, A.3
    # patience = epochs, as for model 2: every run trains all 10 epochs (9.6 minutes per epoch on the A16), the best epoch is kept
    "random": {"lrs": [1e-5, 3e-5, 1e-4, 3e-4], "epochs": 10, "patience": 10},
    # model 2 is finetuned: half-decade steps (slide 52: "Don't test these values: [1e-5, 2e-5, 3e-5]", "test 1e-4.5 and not 5e-5")
    # around the finetuning range of the BERT paper (A.3: 5e-5, 3e-5, 2e-5); epochs as in BERT, A.3 (2, 3, 4)
    # patience = epochs: every run trains all 4 epochs, the best epoch is kept (slide 41: "Fix it", "Select the model with best validation performance")
    "pretrained": {"lrs": [3e-6, 1e-5, 3e-5, 1e-4], "epochs": 4, "patience": 4},
}


def is_finished(name, settings):
    # True only if the done file of fit() exists, has the same settings, and the best weights exist
    done_path, weights_path = f"checkpoints/{name}-done.json", f"checkpoints/{name}.pth"
    if not (os.path.exists(done_path) and os.path.exists(weights_path)):
        return False # not finished (or the weights were deleted): src/train.py runs it
    with open(done_path) as f:
        done_settings = json.load(f)["settings"] # the settings fit() wrote at the end of the run
    return done_settings == settings # other settings: not skipped; src/train.py then stops with an error instead of overwriting


def main():
    parser = argparse.ArgumentParser() # the options of the search
    parser.add_argument("--model", choices=["random", "pretrained", "both"], default="both") # which model to search for
    parser.add_argument("--lr", type=float, default=None) # only this learning rate instead of the grid (the chosen one, or one more at the boundary)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42]) # one run per seed: 42 for the search, 43-46 for the repetitions
    parser.add_argument("--batch_size", type=int, default=32) # fixed for all runs
    parser.add_argument("--limit", type=int, default=None) # only the first examples: a quick test of the search
    args = parser.parse_args() # the values from the command line
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")  # --limit 0 would otherwise start the full runs
    if args.lr is not None and args.model == "both":
        parser.error("--lr needs --model random or --model pretrained") # the two models have different learning rates

    models = ["random", "pretrained"] if args.model == "both" else [args.model] # model 1 first, then model 2
    for model in models: # one model after the other
        grid = GRID[model] # learning rates, epochs and patience of this model
        lrs = [args.lr] if args.lr is not None else grid["lrs"] # only the given learning rate, or the whole grid
        for lr in lrs: # one learning rate after the other
            for seed in args.seeds: # one run per seed
                name = run_name(model == "pretrained", lr, args.batch_size, grid["epochs"], seed, args.limit) # the name src/train.py gives this run
                settings = run_settings(name, grid["patience"], WARMUP, seed, args.limit, EVAL_BATCH_SIZE) # the settings src/train.py will use
                if is_finished(name, settings): # finished with exactly these settings, and the weights are there
                    print("skip (finished):", name) # nothing to do for this run
                    continue # go to the next run
                command = [sys.executable, "-m", "src.train", "--lr", str(lr), "--epochs", str(grid["epochs"]), "--patience", str(grid["patience"]),
                           "--batch_size", str(args.batch_size), "--seed", str(seed)] # the same Python, one run of src/train.py
                if model == "pretrained":
                    command.append("--pretrained") # model 2
                if args.limit:
                    command += ["--limit", str(args.limit)] # quick test
                print("start:", name, flush=True) # shown before the run begins
                subprocess.run(command, check=True) # waits for the run; an error stops the search


if __name__ == "__main__": # only when the file is run as a script
    main()   # the whole search
