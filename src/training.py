import json # writes the small file that marks a finished run
import logging # writes the epoch results to the log file of the run
import os  # checks, replaces and removes files
import time  # measures the time of one epoch

import torch  # tensors, saving and loading
import wandb  # experiment tracking

logger = logging.getLogger("art")  # our own logger; train.py sends its messages to the log file


def evaluate(model, loader, device):
    # loss, accuracy and predictions of the model on all batches of a loader
    model.eval() # dropout off
    total_loss, predictions, labels, logits = 0.0, [], [], [] # sum of the losses, predictions and labels of all batches
    with torch.no_grad(): # no gradients needed
        for batch in loader: # one batch = a dictionary of tensors
            batch = {k: v.to(device) for k, v in batch.items()} # input_ids,token_type_ids, attention_mask, labels
            outputs = model(**batch)  # the batch contains labels, so the model also returns the loss
            total_loss += outputs.loss.item() * len(batch["labels"]) # mean loss of the batch X its number of examples
            predictions.append(outputs.logits.argmax(dim=1).cpu())  # index of the higher of the 2 scores
            labels.append(batch["labels"].cpu())  # correct index of each example
            logits.append(outputs.logits.cpu()) # the 2 scores of each example, (batch, 2)
    predictions = torch.cat(predictions) # one tensor for the whole loader
    labels = torch.cat(labels) # same order as the predictions
    accuracy = (predictions == labels).float().mean().item() # share of correct predictions
    return total_loss / len(labels), accuracy, predictions, torch.cat(logits)  # mean loss per example, accuracy, predictions, scores (examples, 2)


def fit(model, optimizer, scheduler, train_loader, train_eval_loader, valid_loader, checkpoint_path, settings, max_epochs, patience, device, stop_after=None):
    # trains the model, keeps the weights of the best epoch (validation accuracy) and can continue a stopped run
    state_path = checkpoint_path.replace(".pth", "-state.pth")  # everything needed to continue the run
    done_path = checkpoint_path.replace(".pth", "-done.json") # written only when the run has really ended
    if not os.path.exists(state_path) and os.path.exists(done_path): # a finished run is started again from the beginning
        with open(done_path) as f:
            done_settings = json.load(f)["settings"] # settings of the finished run with the same name
        if done_settings != settings: # another warmup or patience: stop instead of overwriting its weights
            raise ValueError(f"{done_path} belongs to a finished run with other settings: {done_settings}")
        os.remove(done_path) # same settings: a repetition; it is not finished until this new run ends
    best_valid_acc, best_valid_loss, best_epoch = 0.0, float("inf"), 0  # nothing is best before the first epoch
    epochs_without_improvement = 0 # counter for early stopping 
    history = []  # one row per finished epoch

    if os.path.exists(state_path): # a state file is only left by a run that did not finish
        state = torch.load(state_path, map_location="cpu", weights_only=True) # the saved dictionary
        if state["settings"] != settings: # the file belongs to a run with other settings:  stop instead of overwriting it
            raise ValueError(f"{state_path} was saved by a run with other settings: {state['settings']}") # delete the file or use the old settings
        model.load_state_dict(state["model"])  # weights at the end of the last finished epoch
        optimizer.load_state_dict(state["optimizer"])  # Adam's running averages
        scheduler.load_state_dict(state["scheduler"]) # the position in the learning rate schedule
        best_valid_acc, best_valid_loss, best_epoch = state["best_valid_acc"], state["best_valid_loss"], state["best_epoch"] # best epoch so far
        epochs_without_improvement = state["epochs_without_improvement"]  # early stopping continues to count
        history = state["history"]  # the epochs that are already done
        torch.set_rng_state(state["rng"])  # same shuffling and dropout as without the stop
        if "cuda_rng" in state and torch.cuda.is_available(): # the GPU has its own random number generators
            torch.cuda.set_rng_state_all(state["cuda_rng"])  # restore them too
        if not wandb.run.resumed: # src/train.py continues the old W&B run if it can, only a new W&B run needs the curve so far
            for row in history:
                wandb.log(row, step=row["epoch"])  # one finished epoch
        logger.info(f"continues after epoch {len(history)}") # note in the log file

    for epoch in range(len(history), max_epochs): # a continued run starts after its last finished epoch
        start = time.perf_counter() # clock at the start of the epoch 
        if device.type == "cuda":  # memory is only measured on the GPU
            torch.cuda.reset_peak_memory_stats(device)  # the peak is measured per epoch
        model.train()  # dropout on
        for batch in train_loader: # shuffled batches
            batch = {k: v.to(device) for k, v in batch.items()} # the collator makes the batch on the CPU
            loss = model(**batch).loss  # cross-entropy over the 2 scores of each example
            optimizer.zero_grad() # remove the gradients  of the previous batch
            loss.backward() # gradients of the loss
            optimizer.step() # update the weights
            scheduler.step() #the learning rate changes after every batch

        train_loss, train_acc, _, _ = evaluate(model, train_eval_loader, device) # measured like validation: dropout off, weights at the end of the epoch
        valid_loss, valid_acc, _, _ = evaluate(model, valid_loader, device) # validation loss and accuracy
        row = {"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc, "val_loss": valid_loss, "val_acc": valid_acc} # the metrics of this epoch
        row["epoch_time"] = time.perf_counter() - start # seconds for training and both evaluations
        if device.type == "cuda":
            row["gpu_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1024**3 #peak memory of the tensors in this epoch 
        wandb.log(row, step=epoch + 1) # step = epoch: an epoch that W&B already got before a stop  is not added a second time
        logger.info(row) # the same row in the log file
        history.append(row) # kept in the state file for a continued run
    