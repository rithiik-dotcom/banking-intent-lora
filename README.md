# Banking Intent Classification: Full Fine-Tuning vs. LoRA

Classifies banking customer questions into 77 intents, such as `card_not_working` or `transfer_timing`. The goal is to compare full BERT fine-tuning with LoRA on accuracy, trainable parameters and training time.

> **Status:** Complete. Full fine-tuning is the most accurate. LoRA lands 2 points behind while training 0.3% of the parameters.

---

## Results

BERT scores are the mean ± standard deviation over three training seeds, measured after the last epoch. The official test set (3,080 questions) was scored once, after every choice had been made on the validation set (995 questions).

| Model | Test accuracy | Test macro F1 | Validation accuracy |
|---|---:|---:|---:|
| TF-IDF + logistic regression | 88.7% | 0.887 | 88.0% |
| BERT, LoRA (r=8), 15 epochs | 90.9% ± 0.2 | 0.910 | 90.0% ± 0.5 |
| BERT, full fine-tuning, 5 epochs | **93.0% ± 0.2** | **0.930** | **91.3% ± 0.5** |

| Model | Trained parameters | Training time (Apple M4) | Saved size |
|---|---:|---:|---:|
| BERT, LoRA (r=8), 15 epochs | 354,125 (0.3%) | 899 s | 1.4 MB, plus the original BERT |
| BERT, full fine-tuning, 5 epochs | 109,541,453 | 497 s | 418 MB |

- **Full fine-tuning is the most accurate**, 2.0 points ahead of LoRA on the test set. Its lowest seed (92.8%) is above LoRA's highest (91.2%).
- **LoRA beats the TF-IDF baseline by 2.2 points**, a modest gain for the extra cost of running BERT.
- **LoRA's advantage is size, not speed.** Each epoch is quicker, but it used three times as many, so training took about 1.8 times as long.

### LoRA Tuning

Validation accuracy, single runs with seed 0:

| Rank | Epochs | Accuracy | Trainable parameters |
|---:|---:|---:|---:|
| 8 | 5 | 86.2% | 354,125 |
| 8 | 15 | 90.0% | 354,125 |
| 32 | 15 | 90.0% | 1,238,861 |

Longer training helped, but a higher rank did not, so the smaller rank was kept.

### Error Analysis

Many mistakes are between intents with similar meanings. On the validation set, all three models often make these:

| True intent | Often predicted as |
|---|---|
| `pending_transfer` | `balance_not_updated_after_bank_transfer` |
| `card_payment_wrong_exchange_rate` | `wrong_exchange_rate_for_cash_withdrawal` |
| `transfer_fee_charged` | `card_payment_fee_charged` |
| `direct_debit_payment_not_recognised` | `card_payment_not_recognised` |

37 validation questions (3.7%) were wrong in every model, including TF-IDF. Many are ambiguous: "pending transaction?" is labelled `pending_card_payment`, but does not mention a card. Some labels look questionable: "want a new card what are the fees" is labelled `card_about_to_expire`. Full details are in `results/comparison_validation.json`.

The test set shows the same pattern. There, 94 questions (3.1%) were wrong in every model. The weakest intents for both BERT models were `pending_transfer`, `balance_not_updated_after_bank_transfer` and `declined_transfer`, at 73–76% correct. LoRA's most common mistake was `why_verify_identity` predicted as `verify_my_identity`: 7 per seed, against 4 for full fine-tuning.

### Limitations

- LoRA was tuned more than full fine-tuning: three setups were tried instead of one. This favours LoRA, yet full fine-tuning still scored higher.
- Learning rates were chosen from common practice, not tuned.
- Three seeds is few, so the standard deviations are rough. They cover training randomness only: with 3,080 questions, each test accuracy also has a margin of about ±1 point.
- Only one BERT model and one dataset were tested, and training times come from a single laptop.

### Label Check

A control trained on randomly reordered labels scores 1.4% on validation, next to 88.0% with the real labels. This shows that the labels do match the text. Always guessing the most frequent intent scores 1.9%.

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
python -m intent.train --method lora --epochs 15
```

Repeat every experiment, then compare them (about 1.5 hours on an Apple M4):

```bash
python -m intent.train --method full
python -m intent.train --method lora
python -m intent.sweep
python -m intent.compare
```

Score the final models on the test set. The script refuses to run while `results/test.json` exists, so move that file away to reproduce it:

```bash
python -m intent.evaluate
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
│   ├── train.py        # Full fine-tuning and LoRA training
│   ├── sweep.py        # LoRA ranks and repeated seeds
│   ├── compare.py      # Validation summary and error analysis
│   └── evaluate.py     # One-time test scores
├── results/            # Saved scores
├── tests/
└── requirements.txt
```

---

## Plan

- [x] **Day 1:** Data checks, splits and baselines
- [x] **Day 2:** Full fine-tuning and LoRA training
- [x] **Day 3:** Train LoRA for longer, repeat with several seeds and ranks, then analyse errors
- [x] **Day 4:** Final test scores and write-up

---

## Reference

Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", 2020. [arXiv:2003.04807](https://arxiv.org/abs/2003.04807)
