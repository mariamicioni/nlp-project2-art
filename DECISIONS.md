# Decisions

Each decision with the reason and the source. Course slides are cited by title and slide number.

## Data and preprocessing

| Decision | Why | Source |
|---|---|---|
| Course splits: 16,801 train, 1,000 validation, 1,532 test. Test is used only for the final evaluation; nothing is tuned on it. | Train and validation come from the unfiltered original train split; test is the adversarially filtered original dev split. We therefore expect validation accuracy to be higher than test accuracy, but this is not guaranteed. | "Course Project HS26", slides 8–10; Bhagavatula et al. (2020), Table 6 |
| Tokenizer of `bert-base-uncased` (WordPiece, 30,522 tokens) for models 1 and 2 | Model 2 needs the vocabulary it was pretrained with. Model 1 gets exactly the same input, so only the weights differ. | "NLP Pipeline" (Week 1), slide 14; "Pretraining and BERT" (Week 9), slide 21 |
| Lowercasing only by the uncased tokenizer; no stemming, no lemmatization | The model was pretrained on lowercased text split into words and subwords; the input should look like its pretraining text. | Model card `bert-base-uncased`: "This model is uncased: it does not make a difference between english and English." |
| No stopword or punctuation removal | Small words carry the meaning, e.g. "He was never lost." | First training example |
| No removal of unknown or rare words | WordPiece represents words using subword pieces when possible. Keeping rare words preserves information that could be lost by removing them. | "NLP Pipeline" (Week 1), slides 10–12 |
| No format cleaning | Preserve the supplied sentence text without extra format transformations. The inspected training example is plain text. | `src/data.py`, `encode`; `01_data.ipynb`, first training example |
| Truncation never needed (`truncation=True` only as a safety net) | Longest pair: 65 tokens; BERT reads at most 512. | `01_data.ipynb`, "Pair lengths"; "Transformer" (Week 5), slide 56; "Pretraining and BERT", slide 21 |
| Fully Connected input: one pair per hypothesis, `[CLS] O1 O2 [SEP] h_i [SEP]`; story = segment 0, hypothesis = segment 1 | The model jointly considers both observations and one hypothesis. The same model scores each hypothesis, so swapping h1 and h2 only swaps the scores at inference with dropout disabled. In the ART paper, Fully Connected achieves accuracy close to the best reported BERT-Large variant on BERT-filtered ART: 68.6% versus 68.9%. These are reference results, not expected scores for our BERT-base model. | Bhagavatula et al. (2020), Equation 1, Table 7 (input format), and Table 1 (performance); "Pretraining and BERT", slides 17–18; Hugging Face guide "Multiple choice" |
| All four texts are used (feature selection) | The hypothesis alone is not enough: hypothesis-only BERT gets 59.5% in the ART paper. | Bhagavatula et al. (2020), Table 1 |
| Labels: `label - 1` = index of the correct pair (0 or 1) | `BertForMultipleChoice` gives one score per pair; softmax over the 2 scores, cross-entropy with the index of the correct pair. | Hugging Face docs, `BertForMultipleChoice`; "Project Discussions", slide 22 |
| Dynamic padding per batch (`DataCollatorForMultipleChoice`); `attention_mask` is 0 at `[PAD]` | Mean pair length is 34 tokens; padding everything to 128 would make about 3/4 of the positions padding. | `01_data.ipynb`, "Pair lengths" and "Padding"; "Project Discussions", slide 13; Hugging Face guide "Multiple choice"; feedback on Project 1 |
| Vocabulary and embeddings (token, segment, position) are BERT's own | They are part of the model: pretrained in model 2, random in model 1, same size. | "Pretraining and BERT", slides 18 and 21 |
| Encoding once before training (`Dataset.map`, batched); text columns removed | Tokenizing is done once, not in every epoch. | Course exercise "Experiment Tracking", cell 5; Hugging Face Datasets, "Process" |

## Seeds and final evaluation

| Decision | Why | Source |
|---|---|---|
| Learning rate search with seed 42 only; then the chosen learning rate of models 1 and 2 again with seeds 43–46 (16 BERT runs in total) | The variance between seeds shows how stable a result is; 5 seeds for every learning rate would be 40 runs. Both models get the same number of runs. | "Project Discussions", slides 67 and 95 |
| Main table: validation and test accuracy as mean ± sample standard deviation over seeds 43–46; seed 42 shown separately | Seed 42 took part in choosing the learning rate, so its validation accuracy is optimistically biased. | "Project Discussions", slide 95; Cawley & Talbot (2010), JMLR 11 |
| All 10 BERT checkpoints and the one fixed LLM variant are evaluated on test in one final run; confusion matrix and error analysis on seed 43 only (fixed in advance) | Nothing is chosen on test: learning rate, best epoch, prompt and metrics are fixed before. Validation and test are shown side by side. | "Course Project HS26", slide 10; "Project Discussions", slide 67 |
