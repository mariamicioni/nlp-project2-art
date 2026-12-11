# NLP HS26 – Project 2: Transformers

Abductive reasoning on the ART dataset: given the start and the end of a short story (observations O1 and O2), choose the more plausible of two explanations (hypotheses h1 and h2).

## Models

1. **Model 1:** BERT-base with random weights (configuration of `bert-base-uncased`), finetuned on ART; learning rate 1e-4 for all weights, 10 epochs.
2. **Model 2:** pretrained `google-bert/bert-base-uncased`, finetuned on ART; learning rate 3e-5 for the BERT layers and 3e-4 for the new classifier, 4 epochs.
3. **Model 3:** `Qwen/Qwen3-8B` with 8-bit weights, prompted with 4 training examples, not trained; the probabilities of both orders of the hypotheses are averaged. Chosen on validation among 12 configurations: Qwen3-8B or `swiss-ai/Apertus-8B-Instruct-2509`, 8-bit or 4-bit NF4, 0, 2 or 4 examples.

Models 1 and 2 have the same architecture, tokenizer and input: one pair `[CLS] O1 O2 [SEP] h [SEP]` per hypothesis, one score per pair, softmax over the two scores. Batch size: 151 for training models 1 and 2 (the largest that fits on the GPU minus 10 %), 128 for evaluating them, 8 for model 3. The learning rate of each model was chosen with seed 42 from 4 values, then trained again with seeds 43–46. Every decision with its reason and source: [DECISIONS.md](DECISIONS.md).

## Data

Course version of ART on [Hugging Face](https://huggingface.co/datasets/amarfurt/art-nlp-hs26), loaded by the code: 16,801 training, 1,000 validation and 1,532 test examples. The course made these splits from [`allenai/art`](https://huggingface.co/datasets/allenai/art) ("Course Project HS26", slide 8): training and validation come from its train split, which is unfiltered, and test from its validation split, which is adversarially filtered (Bhagavatula et al., 2020, Table 6). So validation accuracy is expected to be higher than test accuracy.

## Results

Accuracy. Models 1 and 2: mean ± sample standard deviation over seeds 43–46; seed 42 took part in choosing the learning rate and is shown separately in `04_results.ipynb`.

| Model | Validation | Test | Expected test accuracy |
|---|---|---|---|
| Model 1: BERT-base, random weights | 65.8 ± 0.7 % | 53.3 ± 0.8 % | 52 % |
| Model 2: BERT-base, pretrained | 84.5 ± 0.4 % | 57.0 ± 0.6 % | 60 % |
| Model 3: Qwen3-8B, 8-bit, 4 examples (one run) | 93.0 % | 78.7 % | 63 % |
| Always h1 | 50.8 % | 51.0 % | |
| Project 1, model 2 (GRU), 5 seeds | | 53.1 % | |

- The BERT learning rates and checkpoints and the LLM configuration were selected on validation; no test result was used for these choices. The 11 final runs were evaluated on test in one run of `src/predict.py --test`. The expected accuracies were written before the experiments ([EXPECTATIONS.md](EXPECTATIONS.md)).
- All models are lower on test than on validation (12.5, 27.5 and 14.3 points), as expected from the splits (see Data). Model 3 was chosen among 12 configurations on validation, so its validation accuracy can also be optimistic.
- Model 3 is right on 71.9 % of the test examples in the original order of the hypotheses and on 78.7 % after averaging both orders.
- Confusion matrices, error analysis, the 12 LLM configurations and the order of the hypotheses: [04_results.ipynb](04_results.ipynb).

W&B: [saved view of the 28 runs and the results](https://forge.coreweave.com/wandb/maria-micioni-hochschule-luzern/nlp-project2-art?nw=bgc2vft7ii0) · [run `results` with all tables](https://forge.coreweave.com/wandb/maria-micioni-hochschule-luzern/nlp-project2-art/runs/5kx0f4tw) · [project](https://forge.coreweave.com/wandb/maria-micioni-hochschule-luzern/nlp-project2-art).

## How to run

The repository contains the predictions of the final runs (`predictions/`), not the weights (`checkpoints/`) or the logs (`logs/`).

**Tables and figures from the saved predictions** (no GPU): `pip install -r requirements.txt`, then run all cells of `04_results.ipynb`. It was last run on a PC with Python 3.12.10, torch 2.15.0, pandas 3.1.1, numpy 2.5.4 and accelerate 1.15.0; all other packages as in `requirements.txt`. With `LOG = True` in its W&B cell, it writes the tables to a new W&B run. `01_data.ipynb` also runs without a GPU.

**The whole experiment** on the HSLU GPUHub: PyTorch image with Python 3.14.10 and torch 2.11.0+cu128, one NVIDIA A16 GPU with 16 GB. The commands rely on this image: `torch==2.11.0` in `requirements.txt` does not choose the CUDA build. In a terminal, in a fresh clone:

```bash
git clone https://github.com/mariamicioni/nlp-project2-art.git
cd nlp-project2-art
mv predictions predictions-reference   # once, before the first GPU command (see below)
mkdir -p logs
python -m pip install --user -r requirements.txt
python -m wandb login
python -m src.batch_size                  # largest batch size minus 10 %: 151 on the A16
python -m src.sweep --batch_size 151      # learning rate search with seed 42: 4 values per model
python -m src.sweep --model random --lr 1e-4 --seeds 43 44 45 46 --batch_size 151
python -m src.sweep --model pretrained --lr 3e-5 --seeds 43 44 45 46 --batch_size 151
python -m src.llm --model Qwen/Qwen3-8B --bits 8    # 3 prompt variants per command
python -m src.llm --model Qwen/Qwen3-8B --bits 4
python -m src.llm --model swiss-ai/Apertus-8B-Instruct-2509 --bits 8
python -m src.llm --model swiss-ai/Apertus-8B-Instruct-2509 --bits 4
python -m src.predict --batch_size 151            # train and validation predictions of the 10 BERT runs
python -m src.predict --batch_size 151 --test     # final evaluation on test, once
```

Without the `mv`, `src.llm` and `src.predict` would skip the saved runs, and `src.predict --test` would stop because the new weights do not match the saved fingerprints. When a stopped job is started again, `src.sweep`, `src.llm` and `src.predict` skip finished runs, and `src.sweep` also continues a stopped run; do not repeat the `mv`. On the GPUHub the long jobs ran in the background, one at a time, e.g. `nohup flock -n logs/sweep.lock python -u -m src.sweep --batch_size 151 </dev/null >> logs/sweep.out 2>&1 &`.

| File | Content |
|---|---|
| `01_data.ipynb` | Input format, pair lengths, padding |
| `src/data.py` | Loading and encoding the data |
| `src/models.py` | Models 1 and 2 |
| `src/training.py`, `src/train.py` | Training loop, checkpoints, W&B logging; one run of model 1 or 2 |
| `src/batch_size.py`, `src/sweep.py` | Batch size; learning rate search and seeds |
| `src/llm.py` | Model 3 |
| `src/predict.py` | Final predictions |
| `src/results.py`, `04_results.ipynb` | Results |
| `DECISIONS.md`, `EXPECTATIONS.md` | Decisions with reasons and sources; expectations |

## References

Library documentation (PyTorch, Hugging Face, pandas, matplotlib, scikit-learn, W&B, Python; accessed November and December 2026) is cited with its links in the code comments and in the Sources cell of each notebook. Course slides are cited there and in `DECISIONS.md` by title and slide number.

### Course materials

Slides and exercise notebooks of the course NLP HS26 (A. Marfurt, Lucerne University of Applied Sciences and Arts), available to course participants on Ilias.

Lecture slides and course documents:

- Marfurt, A. (2026, September 15). *Course Project HS26* [Lecture slides]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026). *Project 2: Transformers* [Project description]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026). *Project Discussions* [Lecture slides]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026). *Grading criteria HS26* [Course document]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026, September 17). *Libraries and Frameworks* [Lecture slides]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026, September 17). *NLP Pipeline* [Lecture slides]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026, October 15). *Transformer* [Lecture slides]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026, November 10). *Pretraining and BERT* [Lecture slides]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026, November 12). *Pretrained Language Models* [Lecture slides]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026, November 17). *Large Language Models* [Lecture slides]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2025, November 27). *Efficiency Techniques* [Lecture slides, MLOps; used in week 10 of NLP HS26]. Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026, November 24). *Text Generation* [Lecture slides]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026, December 3). *Text Classification* [Lecture slides]. NLP HS26, Lucerne University of Applied Sciences and Arts.

Exercise notebooks:

- Marfurt, A. (2026). *NLP Pipeline* [Exercise solution, `nlp_pipeline_solution.ipynb`, Week 1]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026). *Transformer* [Exercise solution, `transformer_solution.ipynb`, Week 6]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026). *Sentiment Analysis* [Exercise, `sentiment_analysis.ipynb`, Week 12]. NLP HS26, Lucerne University of Applied Sciences and Arts.
- Marfurt, A. (2026). *Experiment Tracking* [Exercise solution, `experiment_tracking_solution.ipynb`, Project Discussions]. NLP HS26, Lucerne University of Applied Sciences and Arts.

### Data, models and papers

- Marfurt, A. (2026). *art-nlp-hs26* [Dataset]. Hugging Face. https://huggingface.co/datasets/amarfurt/art-nlp-hs26
- Bhagavatula, C., Le Bras, R., Malaviya, C., Sakaguchi, K., Holtzman, A., Rashkin, H., Downey, D., Yih, W., & Choi, Y. (2020). Abductive Commonsense Reasoning. *International Conference on Learning Representations (ICLR 2020)*. https://arxiv.org/abs/1908.05739
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *Proceedings of NAACL-HLT 2019*. https://arxiv.org/abs/1810.04805
- *google-bert/bert-base-uncased* [Model]. Hugging Face. https://huggingface.co/google-bert/bert-base-uncased
- Yang, A., et al. (2025). Qwen3 Technical Report. *arXiv preprint arXiv:2505.09388*. https://arxiv.org/abs/2505.09388
- *Qwen/Qwen3-8B* [Model]. Hugging Face. https://huggingface.co/Qwen/Qwen3-8B
- *swiss-ai/Apertus-8B-Instruct-2509* [Model]. Hugging Face. https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509
- Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale. *Advances in Neural Information Processing Systems 35 (NeurIPS 2022)*. https://arxiv.org/abs/2208.07339
- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *Advances in Neural Information Processing Systems 36 (NeurIPS 2023)*. https://arxiv.org/abs/2305.14314
- Zheng, C., Zhou, H., Meng, F., Zhou, J., & Huang, M. (2024). Large Language Models Are Not Robust Multiple Choice Selectors. *International Conference on Learning Representations (ICLR 2024)*. https://arxiv.org/abs/2309.03882
- Zhao, T. Z., Wallace, E., Feng, S., Klein, D., & Singh, S. (2021). Calibrate Before Use: Improving Few-Shot Performance of Language Models. *International Conference on Machine Learning (ICML 2021)*. https://arxiv.org/abs/2102.09690
- Perez, E., Kiela, D., & Cho, K. (2021). True Few-Shot Learning with Language Models. *Advances in Neural Information Processing Systems 34 (NeurIPS 2021)*. https://arxiv.org/abs/2105.11447
- Long, M., Cao, Y., Wang, J., & Jordan, M. I. (2015). Learning Transferable Features with Deep Adaptation Networks. *International Conference on Machine Learning (ICML 2015)*. https://arxiv.org/abs/1502.02791
- Ahmed, S. R., Wang, Z. E., Baker, G. A., Stowe, K., & Martin, J. H. (2024). Generating Harder Cross-document Event Coreference Resolution Datasets using Metaphoric Paraphrasing. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, 276–286. https://doi.org/10.18653/v1/2024.acl-short.27
- Malladi, S., Lyu, K., Panigrahi, A., & Arora, S. (2022). On the SDEs and Scaling Rules for Adaptive Gradient Algorithms. *Advances in Neural Information Processing Systems 35 (NeurIPS 2022)*. https://arxiv.org/abs/2205.10287
- Cawley, G. C., & Talbot, N. L. C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. *Journal of Machine Learning Research, 11*(70), 2079–2107. https://jmlr.org/papers/v11/cawley10a.html
- My Project 1 (test accuracies used as reference points): https://github.com/mariamicioni/nlp-project1-art

### Software

- Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. https://pytorch.org/
- Wolf, T., Debut, L., Sanh, V., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. *Proceedings of EMNLP 2020: System Demonstrations*, 38–45. https://aclanthology.org/2020.emnlp-demos.6/
- Lhoest, Q., Villanova del Moral, A., Jernite, Y., et al. (2021). Datasets: A Community Library for Natural Language Processing. *Proceedings of EMNLP 2021: System Demonstrations*, 175–184. (Hugging Face Datasets)
- bitsandbytes [Software]. https://github.com/bitsandbytes-foundation/bitsandbytes
- Accelerate [Software]. Hugging Face. https://github.com/huggingface/accelerate
- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. *Nature, 585*, 357–362. https://doi.org/10.1038/s41586-020-2649-2
- McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61. (pandas)
- Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering, 9*(3), 90–95.
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Biewald, L. (2020). *Experiment Tracking with Weights and Biases*. Software available from https://wandb.ai/

## Use of AI

Claude Code (Anthropic), GPT (OpenAI) and Gemini (Google) were used for code assistance and checking the results.
