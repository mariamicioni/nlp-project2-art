# one training run of model 1 or 2. Run it from the repository folder:
# python -m src.train --pretrained --lr 3e-5 (model 2: pretrained BERT-base)
# python -m src.train --lr 1e-4 --epochs 10 --patience 10  (model 1: same config, random weights)
# the same command again continues a run that was stopped, in the same W&B run.
# Output: checkpoints/<name>.pth, logs/<name>.log, one W&B run.
import argparse # reads the options of the command line
import logging # log file of the run
import os # creates the folders, checks which files exist

# GPU memory in segments that can grow, set before torch is imported: batches of different lengths otherwise leave free pieces
# that no later batch fits into. The first GPUHub run ran out of memory with 2 GiB "reserved by PyTorch but unallocated", and the
# error message suggests this setting (PyTorch docs, "CUDA semantics", "Optimizing memory usage with PYTORCH_ALLOC_CONF": expandable_segments)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True" # the name in the error message of torch 2.11 on the GPUHub

import torch # device, seed
import wandb # experiment tracking
from torch.optim import AdamW # Adam with weight decay (default 0.01)
from torch.utils.data import DataLoader # cuts a dataset into batches
from transformers import AutoTokenizer, DataCollatorForMultipleChoice, get_linear_schedule_with_warmup # tokenizer, dynamic padding, learning rate schedule

from src.data import CHECKPOINT, encode_split, load_splits # our functions from src/data.py
from src.models import build_model, count_parameters # our functions from src/models.py
from src.training import fit, parameter_groups # our training loop and AdamW groups from src/training.py

logger = logging.getLogger("art")  # the same logger as in src/training.py


def run_name(pretrained, lr, batch_size, epochs, seed, limit=None):
    # name of a run in W&B, also the name of its files: checkpoints/<name>.pth and logs/<name>.log
    model_name = "bert-pretrained" if pretrained else "bert-random" # model 2 or model 1
    name = f"{model_name}-lr{lr}-bs{batch_size}-ep{epochs}-seed{seed}" # all settings that differ between runs
    return f"test-n{limit}-{name}" if limit else name # quick tests are kept apart from real runs, with their number of examples


WARMUP = 0.2 # share of warmup steps ("Pretraining and BERT", slide 23: "Use learning rate warmup"); 0.2 as in ART (Bhagavatula et al., 2020, A.3); src/sweep.py uses the same value
EVAL_BATCH_SIZE = 128 #     default batch size of the evaluations; src/sweep.py uses the same value
CLASSIFIER_LR_FACTOR = 10 # model 2: the new random classifier gets 10 times the learning rate of the pretrained layers (Long et al., 2015; Ahmed et al., 2024)


def run_settings(name, patience, warmup, seed, limit, eval_batch_size):
    # the settings a stopped or finished run is compared with (state file, done file, src/sweep.py)
    return f"{name} {patience} {warmup} {seed} {limit} {eval_batch_size} {CLASSIFIER_LR_FACTOR}" # the factor too: a run with another factor is never taken as finished


def wandb_id(name): 
    # W&B id of a stopped run, so the same W&B run continues; None for a new run
    id_path = f"checkpoints/{name}-wandb.txt" # written below when the run starts
    if os.path.exists(f"checkpoints/{name}-state.pth") and os.path.exists(id_path): # the state file only exists while a run is not finished
        with open(id_path) as f:
            return f.read().strip()
    return None


def main():
    parser = argparse.ArgumentParser() # the options of one run
    parser.add_argument("--pretrained", action="store_true") # with the flag: model 2, without: model 1
    parser.add_argument("--lr", type=float, default=3e-5) # highest learning rate of the schedule
    parser.add_argument("--batch_size", type=int, default=32) # examples per training batch
    parser.add_argument("--epochs", type=int, default=4) # planned epochs; the learning rate schedule is made for this number 
    parser.add_argument("--patience", type=int, default=4) # early stopping: epochs without a better validation accuracy; 4 = all epochs of model 2, as in src/sweep.py
    parser.add_argument("--warmup", type=float, default=WARMUP) # share of the training steps with a rising learning rate
    parser.add_argument("--seed", type=int, default=42) # random weights, shuffling, dropout
    parser.add_argument("--limit", type=int, default=None) # only the first examples: a quick test of the whole script
    parser.add_argument("--eval_batch_size", type=int, default=EVAL_BATCH_SIZE) # batches for train and validation accuracy (no gradients, so larger)
    parser.add_argument("--stop_after", type=int, default=None) # only for the check: stop after this epoch, as if the session had ended
    args = parser.parse_args() # the values from the command line
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1") # --limit 0 would otherwise mean "all examples"
    if args.batch_size < 1 or args.eval_batch_size < 1:
        parser.error("--batch_size and --eval_batch_size must be at least 1")

    model_name = "bert-pretrained" if args.pretrained else "bert-random" # for the W&B config
    name = run_name(args.pretrained, args.lr, args.batch_size, args.epochs, args.seed, args.limit) # e.g. bert-pretrained-lr3e-05-bs32-ep4-seed42
    os.makedirs("checkpoints", exist_ok=True)  # folder for the weights
    os.makedirs("logs", exist_ok=True)  # folder for the log files
    logging.basicConfig(filename=f"logs/{name}.log", format="%(asctime)s %(message)s") # all messages go to this file, with the time
    logger.setLevel(logging.INFO) # our own messages from INFO on; other libraries only warnings and errors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # GPU on GPUHub, CPU on the PC

    train, valid = load_splits(["train", "validation"]) # the test split is not loaded here
    if args.limit: # quick test
        train, valid = train.select(range(args.limit)), valid.select(range(args.limit)) # only the first examples
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT) # the same tokenizer for both models
    train_enc, valid_enc = encode_split(train, tokenizer), encode_split(valid, tokenizer)  # 2 pairs per example, not padded
    collator = DataCollatorForMultipleChoice(tokenizer=tokenizer) # pads each batch to its longest pair
    train_loader = DataLoader(train_enc, batch_size=args.batch_size, shuffle=True, collate_fn=collator) # training batches, new order in every epoch
    train_eval_loader = DataLoader(train_enc, batch_size=args.eval_batch_size, collate_fn=collator)  # train accuracy after each epoch, no shuffling
    valid_loader = DataLoader(valid_enc, batch_size=args.eval_batch_size, collate_fn=collator)  # validation batches

    torch.manual_seed(args.seed) # same random weights, shuffling and dropout in every repetition
    model = build_model(args.pretrained).to(device) # model 1 or 2
    # model 2: a larger learning rate for the new random classifier than for the pretrained layers ("Pretraining and BERT", slide 22)
    head_lr = args.lr * CLASSIFIER_LR_FACTOR if args.pretrained else args.lr # model 1: all weights are random, so one learning rate
    optimizer = AdamW(parameter_groups(model, args.lr, head_lr)) # 4 groups: BERT layers and classifier, each with and without weight decay
    total_steps = len(train_loader) * args.epochs  # batches per epoch x epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(args.warmup * total_steps), num_training_steps=total_steps)  # 0 -> lr -> 0

    # all options of the run, plus the model, its number of parameters, the device and the learning rate of the classifier
    config = vars(args) | {"model": model_name, "checkpoint": CHECKPOINT, "parameters": count_parameters(model), "device": str(device), "classifier_lr": head_lr}
    resume_id = wandb_id(name) # id of the W&B run of a stopped run, or None
    # a stopped run continues on its W&B run (resume="allow": the same run if the id exists, otherwise a new run with this id)
    wandb.init(project="nlp-project2-art", name=name, config=config, id=resume_id, resume="allow" if resume_id else None)
    with open(f"checkpoints/{name}-wandb.txt", "w") as f:
        f.write(wandb.run.id)  # read again by wandb_id() if this run stops before the end
    logger.info(config) # the settings also go to the log file
    settings = run_settings(name, args.patience, args.warmup, args.seed, args.limit, args.eval_batch_size) # a stopped run only continues with the same settings
    # training; the weights of the best epoch go to checkpoints/<name>.pth
    result = fit(model, optimizer, scheduler, train_loader, train_eval_loader, valid_loader,
                 f"checkpoints/{name}.pth", settings, args.epochs, args.patience, device, args.stop_after)
    if result is None: # stopped by --stop_after: the state file stays, the same command without --stop_after continues
        wandb.finish() # close the W&B run
        return # no summary for a stopped run
    best_valid_acc, best_valid_loss, best_epoch = result # the epoch whose weights are in checkpoints/<name>.pth (fit() also wrote them to the W&B summary and closed the W&B run)
    logger.info(f"best epoch {best_epoch}: val_acc {best_valid_acc:.4f}, val_loss {best_valid_loss:.4f}")  # last line of the log file


if __name__ == "__main__": # only when the file is run as a script, not when src/sweep.py imports run_name
    try:
        main()  # the whole run
    except Exception: # any error of the run
        logger.exception("run failed") # the error message goes to the log file too
        raise # and is still shown in the terminal

