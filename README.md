# Banking Intent Classification: Full Fine-Tuning vs. LoRA

Classifies banking customer questions into 77 intents, such as `card_not_working` or `transfer_timing`. The goal is to compare full BERT fine-tuning with LoRA on accuracy, trainable parameters and training time.

> **Status:** In progress. The data pipeline and baselines are done. No BERT model has been trained in this repo yet.

---

## Results So Far

Validation set, 995 questions:

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Most frequent intent | 1.9% | 0.001 |
| TF-IDF + logistic regression, **shuffled labels** (control) | 1.4% | 0.012 |
| TF-IDF + logistic regression | **88.0%** | **0.878** |

The control trains on randomly reordered labels. Its near-zero score, next to 88.0% on the real labels, shows that the labels do match the text. The fine-tuned models have to beat 88.0% to be worth their cost.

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
│   └── baselines.py    # Simple baselines and shuffled-label control
├── results/            # Saved scores
├── tests/
└── requirements.txt
```

---

## Plan

- [x] **Day 1:** Data checks, splits and baselines
- [ ] **Day 2:** Full fine-tuning and LoRA training
- [ ] **Day 3:** Repeat with several seeds and LoRA ranks, then analyse errors
- [ ] **Day 4:** Final test scores and write-up

---

## Reference

Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", 2020. [arXiv:2003.04807](https://arxiv.org/abs/2003.04807)
