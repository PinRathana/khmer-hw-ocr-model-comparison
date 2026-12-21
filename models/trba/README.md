# TRBA (CTC + Attention): Khmer Handwritten OCR

Training a TRBA model from scratch for line-level Khmer handwritten text recognition. This is the TRBA entry in the
Khmer handwritten OCR model comparison.

## Overview

| Item | Details |
|---|---|
| Task | Line-level Khmer handwritten OCR (one text line per image) |
| Base model | None: trained **from scratch** on the class data (no pretrained weights) |
| Architecture | **TRBA** (Baek et al., 2019): TPS rectification (20 control points) → ResNet feature extractor → 2-layer BiLSTM → attention decoder (LSTM, Bahdanau attention), plus a **CTC head** on the BiLSTM output (joint CTC + attention) |
| Parameters | 29.1M |
| Input | Grayscale, height 48, width 640 (aspect ratio kept, padded with gray, wider lines squeezed) |
| Vocabulary | 156 characters from the training labels + 4 special tokens (PAD/CTC blank, SOS, EOS, UNK) = 160 classes |
| Loss | 0.5 × CTC (blank index 0) + 0.5 × cross-entropy of the attention decoder (label smoothing 0.1) |
| Framework | PyTorch |
| Hardware | One NVIDIA GeForce RTX 5060 Laptop GPU (8 GB), float16 mixed precision |

There is no pretrained Khmer TRBA, so the baseline is a different existing Khmer OCR model run as-is (zero-shot):
**Netra-OCR**, which was trained on printed Khmer.

## Project structure

```
notebooks/
└── khmer-trba-ctc-attention.ipynb   # full pipeline: data, model, training, evaluation, analysis, demo
models/trba/
├── README.md                        # this file
├── run_summary.json                 # best epoch, best val CER, decoding head, Netra val baseline
├── test_results.csv                 # main results table (Netra zero-shot vs TRBA)
├── test_results_all_heads.csv       # test results of the CTC head and the attention head
├── runs_comparison.csv              # test CER of run 1 (attention only) vs run 2 (CTC + attention)
├── predictions.csv                  # TRBA test predictions
├── predictions_zeroshot.csv         # zero-shot Netra-OCR test predictions
├── test_predictions_all.csv         # references + all predictions per line
├── history.csv                      # loss and val CER/WER per epoch
├── zero_shot_val.json               # zero-shot Netra-OCR val metrics
├── curves.png                       # training loss and val CER
└── compare_baseline_vs_trba.png     # CER/WER: Netra zero-shot vs TRBA
```

## Dataset

`khmer_hw_ocr_v1.0_gold`, split by writer (same split as every model in this repo): train 1,606 lines, val 194, test 217.
See [data/](../../data/README.md). Only this dataset was used; no extra data.

| Split | Lines | Pages | Writers |
|---|---|---|---|
| Train | 1,606 | 363 | 36 |
| Val | 194 | 53 | 6 |
| Test | 217 | 51 | 6 |

* Script: train 1,565 Khmer, 34 mixed, 4 Latin, 3 other; test 215 Khmer and 2 mixed (no Latin lines).
* Mean label length is about 33 characters (max 97).
* Every val and test character is in the training vocabulary.

## Pipeline

1. Dataset inspection
2. Build the character vocabulary from the training labels and the TRBA model
3. Baseline: zero-shot Netra-OCR CER/WER on val
4. Preprocessing and augmentation (train only), TPS identity check, CTC frame check (160 columns ≥ 97 characters)
5. Train for 100 epochs, validate both heads every epoch, keep the best checkpoint
6. Test evaluation, run once after training
7. Analysis: overall, Khmer, mixed, clear and partly-unclear subsets, worst and best lines, run 1 vs run 2, speed
8. Demo: read any line image with the trained model

## Preprocessing

All splits: grayscale, invert if the page is dark (mean below 127), resize to height 48 keeping the aspect ratio,
squeeze to width 640 if wider, pad on the right with gray (128), scale to [-1, 1]. With this size 99% of the lines fit
without squeezing (16 of 2,017 are squeezed slightly).

### Augmentation (train only, applied with probability 0.8)

Margin padding, width stretch, small rotation and slant, stroke thickness change, blur, contrast change and noise.

## Training configuration

| Hyperparameter | Value |
|---|---|
| Epochs | 100 (no early stopping, best val CER kept) |
| Batch size | 32 lines (50 iterations per epoch, 5,000 in total) |
| Optimizer | AdamW, weight decay 0.01, betas (0.9, 0.98) |
| Learning rate | 1e-3 (all parameters, trained from scratch) |
| Schedule | 5% linear warmup, then cosine decay |
| Gradient clipping | 5.0 |
| Loss weights | CTC 0.5, attention decoder 0.5 |
| Precision | float16 autocast with gradient scaling |
| Decoding | Greedy (CTC: merge repeats and drop blanks; decoder: until EOS, max 121 characters). The head with the lower val CER is used for test: **CTC** |
| Seed | 42 |
| Data workers | 0 (Jupyter on Windows) |
| Training time | about 43 minutes (about 26 s per epoch) |

## Results

### Validation

| Model | CER | WER |
|---|---|---|
| Zero-shot Netra-OCR (baseline) | 51.75% | 163.89% |
| TRBA run 1, attention only (best epoch 15) | 78.91% | – |
| **TRBA run 2, CTC + attention, CTC head (best epoch 93)** | **16.60%** | 79.96% |
| TRBA run 2, attention head (epoch 93) | 17.79% | 81.75% |

### Test (217 lines, scored once)

| Model | Subset | CER | WER |
|---|---|---|---|
| Zero-shot Netra-OCR | Overall | 50.94% | 156.07% |
| Zero-shot Netra-OCR | Khmer only | 50.82% | 154.88% |
| Zero-shot Netra-OCR | Mixed (2 lines) | 62.86% | 242.86% |
| Zero-shot Netra-OCR | Clear | 52.15% | 151.42% |
| Zero-shot Netra-OCR | Partly unclear | 43.84% | 190.32% |
| **TRBA (CTC + attention)** | **Overall** | **18.87%** | **86.51%** |
| TRBA (CTC + attention) | Khmer only | 18.90% | 86.33% |
| TRBA (CTC + attention) | Mixed (2 lines) | 15.71% | 100.00% |
| TRBA (CTC + attention) | Clear | 19.35% | 86.65% |
| TRBA (CTC + attention) | Partly unclear | 16.05% | 85.48% |

TRBA lowers overall test CER by 32.07 points compared with the zero-shot baseline (a 63.0% relative reduction).
The test set has no Latin lines, so Latin CER cannot be measured. WER above 100% means the prediction contains more
wrong words than the label has words (insertions count as errors).

### Run 1 vs run 2 (test CER)

| Subset | Run 1: attention only | Run 2: CTC + attention |
|---|---|---|
| Overall | 79.44% | 18.87% |
| Khmer only | 79.43% | 18.90% |
| Clear | 79.35% | 19.35% |
| Partly unclear | 79.94% | 16.05% |

Run 1 (attention decoder only, learning rate 5e-4) never learned to read the image: it produced only 12 different
outputs for the 217 test lines (mostly the same few Khmer words). Adding the CTC head (run 2) fixed this: 213 different
outputs for 217 lines.

### Error types (test)

| Model | Substitutions | Deletions | Insertions | Space-only edits | CER | CER ignoring spaces |
|---|---|---|---|---|---|---|
| Zero-shot Netra-OCR | 2,438 | 465 | 761 | 461 | 50.94% | 48.24% |
| TRBA (CTC head) | 856 | 336 | 165 | 119 | 18.87% | 18.17% |

| Property | Value |
|---|---|
| Parameters | 29.1M |
| Inference speed | about 64 ms per line (batch size 1, RTX 5060 Laptop GPU, both heads computed) |
| CER on 20 train lines | 2.14% CTC head, 0.36% attention head (val 16.60%, test 18.87%) |

## Notes

* **Why the CTC head matters.** An attention decoder trained from scratch on 1,606 lines learned only which Khmer
  characters usually follow each other and ignored the image (run 1). The CTC loss makes every part of the image match
  the characters in it from the start. The CTC head first produced only blanks (val CER 100% for 6 epochs), started
  reading at epoch 7, passed the Netra baseline at epoch 23 and kept improving until about epoch 80.
* **CTC vs attention.** The CTC head converged faster and more stably and ended slightly better on val (16.60% vs
  17.79%) and test (18.87% vs 19.10%).
* **Overfitting.** The model fits the training lines far better than new writers (about 2% vs 19% CER).
  Test CER per writer ranges from 12.9% to 28.1%, so handwriting style matters a lot.
* **Spaces** are a small part of the errors here: ignoring spaces, test CER only drops from 18.87% to 18.17%. Most
  errors are substitutions of similar-looking characters, vowels and subscripts.
* **Worst lines** are very short lines (e.g. `នេះ ។`, `ចូរបំភ្លឺ`), partly unclear lines and two long lines of one
  writer (P-YMCDP8). CER is about the same for short and long lines (19.5% for up to 15 characters, 18.9% for over 45).
* **Compared with the fine-tuned pretrained models** in this repo (TrOCR, Kiri-OCR, SVTRv2), TRBA trained from scratch is clearly behind: it has never
  seen Khmer before this training. Pretraining on printed or synthetic Khmer text would be the next step.
* Mixed-script results rest on 2 test lines and should not be over-read.

## Evaluation metrics

* CER: character error rate, computed at corpus level with Levenshtein distance.
* WER: word error rate, the same method on whitespace-split words.
* Both sides are NFC-normalised, stripped of zero-width characters and whitespace-normalised before scoring.

## Usage

### Requirements

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # RTX 50-series needs CUDA 12.8 builds
pip install opencv-python pandas matplotlib tqdm "netra-ocr[gpu]"
```

`netra-ocr` is only needed for the zero-shot baseline.

### Train and evaluate

1. Open `notebooks/khmer-trba-ctc-attention.ipynb` on a machine with a CUDA GPU and select the Python environment
   that has PyTorch with CUDA.
2. In the config cell, set `DATA_DIR` (the folder with `train/ val/ test/`) and `OUT_DIR` (where outputs are written).
3. Run all cells.

| Flag | Effect |
|---|---|
| `SMOKE_TEST = True` | 2 epochs on 64 train / 32 val lines, only to check that everything runs |
| `RESUME = True` | Continue from `OUT_DIR/last.pt` after an interruption |
| `RUN_TEST = False` | Train only, skip test scoring |
| `RUN_BASELINE = False` | Skip the zero-shot Netra-OCR baseline |
| `REQUIRE_CUDA = True` | Stop if no CUDA GPU is found |

If the GPU runs out of memory: `BATCH_SIZE = 16` and `GRAD_ACCUM = 2` (still 32 lines per weight update).

### Outputs (written to `OUT_DIR`)

| File | Content |
|---|---|
| `best_model.pt`, `last.pt` | Best (lowest val CER) and latest checkpoints (`best_model.pt` also stores the vocabulary and the chosen head) |
| `zero_shot_val.json` | Zero-shot Netra-OCR val metrics |
| `history.csv`, `curves.png` | Loss and val CER/WER of both heads per epoch |
| `predictions.csv` | TRBA test predictions (`line_id`, `predicted_text`) |
| `predictions_zeroshot.csv` | Zero-shot Netra-OCR test predictions |
| `test_predictions_all.csv` | References and all predictions per line (CTC head, attention head, Netra) |
| `test_results.csv` | Main results table |
| `test_results_all_heads.csv` | Test results of the CTC head and the attention head |
| `runs_comparison.csv` | Test CER of run 1 vs run 2 |
| `compare_baseline_vs_trba.png` | CER/WER comparison chart |
| `run_summary.json` | Best epoch, best val CER, chosen head |

### Demo

The last cell reads any single-line image with the trained model. Put the image paths in `DEMO_IMAGES`.

## Model weights

`best_model.pt` (119 MB, too large for GitHub): _add Hugging Face / Drive link_

## References

* Baek et al., *What Is Wrong With Scene Text Recognition Model Comparisons? Dataset and Model Analysis*, ICCV 2019 (TRBA).
* Netra-OCR: https://huggingface.co/Darayut/khmer-text-recognition (zero-shot baseline).

## License

TRBA is trained from scratch here, so there is no base-model license. Netra-OCR (baseline only) keeps its own license.
The dataset is not redistributed in this repository.
