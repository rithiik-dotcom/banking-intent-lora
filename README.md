# Banking Intent Classification: Full Fine-Tuning vs. LoRA

Classifies banking customer questions into 77 intents, such as `card_not_working` or `transfer_timing`. The goal is to compare full BERT fine-tuning with LoRA on accuracy, trainable parameters and training time.

> **Status:** Training and validation are done. Final test scores are still to come.

---

## Results So Far

Validation set, 995 questions. BERT scores are the mean ± standard deviation over three seeds, measured after the last epoch on an Apple M4.

| Model | Accuracy | Macro F1 | Trainable parameters | Training time |
|---|---:|---:|---:|---:|
| Most frequent intent | 1.9% | 0.001 | – | – |
| TF-IDF + logistic regression, **shuffled labels** (control) | 1.4% | 0.012 | – | – |
| TF-IDF + logistic regression | 88.0% | 0.878 | – | – |
| BERT, full fine-tuning, 5 epochs | **91.3% ± 0.5** | **0.914** | 109,541,453 | 497 s |
| BERT, LoRA (r=8), 15 epochs | 90.0% ± 0.5 | 0.902 | 354,125 (0.3%) | 899 s |

- **Full fine-tuning is the most accurate**, 1.3 points ahead of LoRA. Its lowest seed (90.9%) is above LoRA's highest (90.5%).
- **LoRA comes close while training 0.3% of the parameters.** Its saved files take 1.4 MB instead of 418 MB, although it still needs the original BERT model to run.
- **LoRA was not faster.** Each epoch is quicker, but it needed three times as many, so training took about 1.8 times as long.
- **Both beat the TF-IDF baseline**, by 3.3 and 2.0 points.

### LoRA Tuning

Single runs with seed 0:

| Rank | Epochs | Accuracy | Trainable parameters |
|---:|---:|---:|---:|
| 8 | 5 | 86.2% | 354,125 |
| 8 | 15 | 90.0% | 354,125 |
| 32 | 15 | 90.0% | 1,238,861 |

Longer training helped, but a higher rank did not, so the smaller rank was kept.

### Error Analysis

Most mistakes are between intents with similar meanings:

| True intent | Often predicted as |
|---|---|
| `pending_transfer` | `balance_not_updated_after_bank_transfer` |
| `card_payment_wrong_exchange_rate` | `wrong_exchange_rate_for_cash_withdrawal` |
| `transfer_fee_charged` | `card_payment_fee_charged` |
| `direct_debit_payment_not_recognised` | `card_payment_not_recognised` |

37 validation questions (3.7%) were wrong in every model, including TF-IDF. Many are ambiguous: "pending transaction?" is labelled `pending_card_payment`, but does not mention a card. Some labels look questionable: "want a new card what are the fees" is labelled `card_about_to_expire`. Full details are in `results/comparison_validation.json`.

### Limitations

- LoRA was tuned more than full fine-tuning: three setups were tried instead of one.
- Learning rates were chosen from common practice, not tuned.
- The LoRA setup was chosen on the same validation set that is reported here. The test set will give the unbiased comparison.

### Label Check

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
python -m intent.train --method lora --epochs 15
```

Repeat every experiment, then compare them (about 1.5 hours on an Apple M4):

```bash
python -m intent.train --method full
python -m intent.train --method lora
python -m intent.sweep
python -m intent.compare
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
│   └── compare.py      # Summary and error analysis
├── results/            # Saved scores
├── tests/
└── requirements.txt
```

---

## Plan

- [x] **Day 1:** Data checks, splits and baselines
- [x] **Day 2:** Full fine-tuning and LoRA training
- [x] **Day 3:** Train LoRA for longer, repeat with several seeds and ranks, then analyse errors
- [ ] **Day 4:** Final test scores and write-up

---

## Reference

Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders", 2020. [arXiv:2003.04807](https://arxiv.org/abs/2003.04807)
