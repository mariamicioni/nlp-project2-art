# Largest training batch size that fits in the GPU memory ("Project Discussions", slides 14, 41 and 51). Run it once on the GPUHub:
#   python -m src.batch_size
# Every test batch has the length of the longest training pair (slide 14). The first epoch of the first real run confirms the size (slide 51).
import sys # stops the script on a computer without a GPU

import torch # GPU memory, batches of token ids
from torch.optim import AdamW # the same optimizer as in src/train.py

from src.models import build_model # the same architecture as in src/train.py
from src.training import parameter_groups # the same AdamW groups as in src/train.py

LONGEST_PAIR = 65 # tokens: the longest pair of the training split (01_data.ipynb, "Pair lengths")


def fits(batch_size):
    # True if two training steps with this batch size fit in the GPU memory
    try: # out of memory anywhere in this try means "does not fit", also while the model or the batch is created
        model = build_model(False).to("cuda").train() # model 1; model 2 has exactly the same size.
        # the same 4 groups as in src/train.py: the foreach step makes its temporary copies per group
        optimizer = AdamW(parameter_groups(model, 3e-5, 3e-4)) # state only created at the first step; the learning rates do not change the memory
        shape = (batch_size, 2, LONGEST_PAIR) # examples x hypotheses x tokens
        mask = torch.ones(shape, dtype=torch.long, device="cuda") # 1 = real token
        mask[:, :, -1] = 0 # one padding position per pair, as in real batches: without padding the library uses other attention code
        # (transformers, masking_utils.py, _ignore_bidirectional_mask_sdpa: if the mask has only 1s, no mask is built)
        batch = {"input_ids": torch.ones(shape, dtype=torch.long, device="cuda"), # the values do not change the memory, only the shape
                 "token_type_ids": torch.zeros(shape, dtype=torch.long, device="cuda"), "attention_mask": mask,
                 "labels": torch.zeros(batch_size, dtype=torch.long, device="cuda")}
        for step in range(2): # in the second step the AdamW state and the old gradients are in memory as well
            loss = model(**batch).loss # the same order as in fit(): forward, zero_grad, backward, step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return True
    except torch.cuda.OutOfMemoryError: # the GPU memory is full
        return False # model, optimizer and batch are freed when the function ends


def try_size(batch_size):
    # one try with an empty GPU memory; prints the result and the highest memory use
    torch.cuda.empty_cache() # gives the memory of the last try back to the GPU
    torch.cuda.reset_peak_memory_stats() # measure the peak of this try only
    ok = fits(batch_size)
    peak = torch.cuda.max_memory_allocated() / 1024**3 # GiB, the same unit as gpu_memory_gb in src/training.py
    print(f"batch size {batch_size}: {'fits' if ok else 'out of memory'}, peak {peak:.1f} GiB", flush=True)
    return ok


def main():
    if not torch.cuda.is_available():
        sys.exit("No GPU here: run it on the GPUHub.")
    print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB") # which GPU, how much memory
    largest, size = 0, 32 # largest size that fits so far, next size to try
    while try_size(size): # 32, 64, 128, ... doubles until one does not fit
        largest, size = size, size * 2
    too_large = size # the first size that did not fit
    while too_large - largest > 1: # binary search between the two (slide 14) until they are neighbours: the exact largest size
        middle = (largest + too_large) // 2
        if try_size(middle):
            largest = middle
        else:
            too_large = middle
    if largest == 0: # not even 1 example fits (also sizes below 32 were tried)
        sys.exit("Even batch size 1 does not fit.")
    print("largest batch size:", largest, "| minus 10%:", int(largest * 0.9)) # minus 10% is the fixed batch size of all runs (DECISIONS.md; slide 41: "Keep it fixed")


if __name__ == "__main__": # only when the file is run as a script
    main()
