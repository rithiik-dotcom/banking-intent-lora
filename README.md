# Banking Intent Classification: Full Fine-Tuning vs. LoRA

Classifies banking customer questions into 77 intents, such as `card_not_working` or `transfer_timing`. The goal is to compare full BERT fine-tuning with LoRA on accuracy, trainable parameters and training time.

> **Status:** In progress. Both methods have been trained once. These are early results from a single seed, without tuning.

---

## Results So Far

Validation set, 995 questions:

| Model | Accuracy | Macro F1 | Trainable parameters | Training time |
|---|---:|---:|---:|---:|
| Most frequent intent | 1.9% | 0.001 | – | – |
| TF-IDF + logistic regression, **shuffled labels** (control) | 1.4% | 0.012 | – | – |
| TF-IDF + logistic regression | 88.0% | 0.878 | – | – |
| BERT, full fine-tuning | **90.9%** | **0.909** | 109,541,453 | 468 s |
| BERT, LoRA (r=8) | 86.2% | 0.864 | 354,125 (0.3%) | 302 s |

Both BERT models were trained for 5 epochs with seed 0 on an Apple M4. Scores are from the last epoch.

- **Full fine-tuning beats the baseline by 2.9 points.** With 995 validation questions, each accuracy has a margin of roughly ±2 points, so this needs more seeds to confirm.
- **LoRA does not beat the baseline yet.** Its accuracy was still rising at the last epoch (81.1%, 84.4%, 86.2%), which suggests it needs more training. The learning rates and rank have not been tuned.
- **LoRA is much smaller.** It trains 0.3% of the parameters, and its saved files take 1.4 MB instead of 418 MB. It still needs the original BERT model to run.

The control trains on randomly reordered labels. Its near-zero score, next to 88.0% on the real labels, shows that the labels do match the text. A fine-tuned model has to beat 88.0% to be worth its cost.

Test scores are not reported yet. The test set is kept for the final comparison.

---

## Data

[Banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI, licensed under CC BY 4.0. It is downloaded at a pinned version with a checksum check, and is not stored in this repo.

| Split | Questions |
|---|---:|
| Train | 8,951 |
| Validation | 995 |
| Test (official, unchanged) | 3,080 |

57 of the 10,003 original training rows were removed: 25 also appear in the test set, 30 are duplicates and 2 have conflicting labels. Case, punctuation and spacing are ignored when comparing questions.

---

## Getting Started

Developed with Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the data and run the baselines:

```bash
python -m intent.baselines
```

Train BERT with each method:

```bash
python -m intent.train --method full
python -m intent.train --method lora
```

Run the tests:

```bash
python -m pytest
```

---

## Project Structure

```text
├── intent/
│   ├── data.py         # Download, cleaning and splits
│   ├── metrics.py      # Accuracy and macro F1
│   ├── baselines.py    # Simple baselines and shuffled-label control
│   └── train.py        # Full fine-tuning and LoRA training
├── results/            # Saved scores
├── tests/
└── requirements.txt
```

---

## Plan

- [x] **Day 1:** Data checks, splits and baselines
- [x] **Day 2:** Full fine-tuning and LoRA training
- [ ] **Day 3:** Train LoRA for longer, repeat with several seeds and ranks, then analyse errors
- [ ] **Day 4:** Final test scores and write-up

---

## Reference

Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", 2020. [arXiv:2003.04807](https://arxiv.org/abs/2003.04807)
