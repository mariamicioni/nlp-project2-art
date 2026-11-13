# Expectations

*Written on 13.11.2026, before running any experiments.*

Reference points on ART (Bhagavatula et al., 2020, Table 1) and from my Project 1 (same course test set):

| Model | Test accuracy |
|---|---|
| Random | 50.4% |
| ESIM+ELMo | 58.8% |
| BERT-Large (finetuned) | 68.9% |
| Humans | 91.4% |
| My Project 1, model 1 (averaged GloVe) | 50.29% |
| My Project 1, model 2 (GRU) | 53.09% |

**Model 1 (randomly initialized Transformer, BERT-base configuration): expected test accuracy = 52%**

- It has the same architecture as model 2, but no pretraining.
- We have only 16,801 training examples, about 0.6 million words. BERT was pretrained on 3.3 billion words.
- In Project 1, even with pretrained GloVe embeddings, I got only 50–53%.

So I expect it to be only a little above random.

**Model 2 (pretrained bert-base-uncased, finetuned): expected test accuracy = 60%**

- It is pretrained, so it already knows the language.
- The 68.9% in the paper is BERT-Large (340M parameters). I use the base version (110M).
- The test set was adversarially filtered against BERT.

So I expect it to be clearly better than model 1, but well below 68.9%.

**Model 3 (LLM with 8B+ parameters, prompted, not trained): expected test accuracy = 63%**

- It has many more parameters than BERT and was pretrained on much more data.
- We don't train it on ART, we only use a prompt (zero-shot or few-shot).
- The test set was filtered against BERT, not against this LLM.
- Contamination is possible: ART is public since 2019 and could be in the LLM's training data. This could make the result higher.
- There is a risk that the model doesn't answer in the required format.

So I expect it to be a little better than model 2.

Validation accuracy will be higher than test accuracy, because the test set is adversarially filtered and the validation set is not.

## Sources

- Bhagavatula et al. (2020). *Abductive Commonsense Reasoning*. https://arxiv.org/abs/1908.05739
- NLP HS26 course slides (A. Marfurt): *Pretraining and BERT*, *Pretrained Language Models* (Week 9).
- My Project 1 results: https://github.com/mariamicioni/nlp-project1-art

## Use of AI

I used Claude Code (Anthropic) to collect the reference points and to correct the language. The expected accuracies are my own estimates.
