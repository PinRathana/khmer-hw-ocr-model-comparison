# SVTRv2-CTC: Khmer Handwritten OCR

Fine-tuning a Khmer SVTRv2-CTC model for line-level handwritten text recognition. This is the SVTRv2-CTC entry in the Khmer handwritten OCR model comparison.

## Overview

| Item | Details |
|------|---------|
| Task | Line-level Khmer handwritten OCR (one text line per image) |
| Base model | [`Sokheng/anaksor-ocr`](https://huggingface.co/Sokheng/anaksor-ocr) (Apache-2.0), recogniser spec `rec-svtrv2-v4`, package `anaksor-ocr==0.5.0` |
| Architecture | SVTRv2-B encoder + RCTC (CTC) head; the SMTR (GTC) head is kept, frozen and unused |
| Parameters | 21.4M |
| Input | Grayscale converted to 3 channels, height 48, aspect-ratio buckets (up to 20x wider than high) |
| Vocabulary | The checkpoint's own character dictionary + space, plus one added CTC output row for a class character the dictionary lacks |
| Loss | CTC (blank index 0) |
| Framework | PyTorch |
| Hardware | One NVIDIA T4 (Google Colab), float16 mixed precision |

The pretrained model already reads Khmer. It is evaluated first as-is (zero-shot), which is the baseline, then fine-tuned on handwriting.

> **About this run.** All numbers, files and weights here come from one complete run of the notebook (best epoch 24).
> An earlier run with the same settings reached test CER 6.26% (best epoch 67), but its checkpoint was lost because
> Google Drive was full, so it was re-run from the start. Seeds are fixed, but GPU training is not bit-exact, so the two
> runs differ slightly. In both, the checkpoint was chosen on val only and the test set was scored once.

## Project structure

```
notebooks/
└── khmer-svtrv2-ctc-finetune.ipynb    # full pipeline with outputs: data, training, evaluation, demo
models/svtrv2/
├── README.md                          # this file
├── predictions.csv                    # best model's test predictions (line_id, predicted_text)
└── test_predictions_all.csv           # test lines with labels, metadata, zero-shot and fine-tuned predictions
```

## Dataset

`khmer_hw_ocr_v1.0_gold`: split by writer, so no writer appears in more than one split. Only this dataset was used; no extra data.

| Split | Lines | Pages | Writers |
|-------|------:|------:|--------:|
| Train | 1,606 | 363 | 36 |
| Val | 194 | 53 | 6 |
| Test | 217 | 51 | 6 |

- Script: train 1,565 Khmer, 34 mixed, 4 Latin, 3 other; test 215 Khmer and 2 mixed (no Latin lines).
- Legibility: `clear` or `partly unclear`.
- Mean label length is about 33 characters (max 97).
- Labels are NFC-normalised with zero-width characters removed and whitespace collapsed.
- All train labels round-trip through the CTC vocabulary without loss; no test character is outside the vocabulary.

## Pipeline

1. Dataset inspection
2. Load the pretrained model and check vocabulary coverage
3. Zero-shot CER/WER on val (also used to choose whether to add anaksor's crop margin: no margin was better)
4. Preprocessing and augmentation (train only), CTC frame check, gradient check
5. Fine-tune for 100 epochs, validate every epoch, keep the best checkpoint
6. Test evaluation, run once after training
7. Analysis: overall, Khmer, mixed, clear and partly-unclear subsets, error types, worst lines, overfitting, speed
8. Gradio demo comparing zero-shot and fine-tuned output

### Preprocessing

All splits: grayscale, invert if the page is dark (mean below 127), resize to the model's aspect-ratio bucket (height 48, width from the line's width/height ratio), scale to [-1, 1], repeat to 3 channels. Lines in a batch share one bucket shape, so there is no padding. For training lines whose label needs more CTC frames than the bucket gives, the bucket is widened.

### Augmentation (train only, applied with probability 0.8)

Margin padding, width stretch, small rotation and slant, stroke thickness change, blur, contrast change and noise.

## Training configuration

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 100 (no early stopping, best val CER kept) |
| Batch size | up to 16 lines (smaller for wide buckets, pixel budget 16 x 384²) |
| Optimizer | AdamW, weight decay 0.05 (not on biases and norms), betas (0.9, 0.999) |
| Learning rate | 5e-5 encoder, 2e-4 CTC head |
| Schedule | 5% linear warmup, then cosine decay |
| Gradient clipping | 5.0 |
| BatchNorm | Frozen (running statistics kept) |
| Precision | float16 autocast with gradient scaling |
| Decoding | Greedy CTC for val and test |
| Seed | 42 |
| Data workers | 2 |

## Results

### Summary

| Model | Val CER | Test CER | Test WER |
|-------|--------:|---------:|---------:|
| Zero-shot baseline | 9.36% | 10.64% | 72.45% |
| **Fine-tuned (best epoch 24)** | **5.74%** | **6.69%** | **55.68%** |

Fine-tuning lowers test CER by 3.95 points (a 37.1% relative reduction) and test WER by 16.77 points.

### Validation

| Model | CER | WER |
|-------|----:|----:|
| Zero-shot | 9.36% | 65.28% |
| Fine-tuned (best epoch 24) | 5.74% | 46.83% |

Val CER improves fast in the first 10 epochs (8.09% after epoch 1, 6.05% after epoch 9), reaches its best at epoch 24, and stays around 6% to epoch 100 while the training loss keeps falling.

### Test (217 lines, scored once)

| Model | Subset | CER | WER |
|-------|--------|----:|----:|
| Zero-shot | Overall | 10.64% | 72.45% |
| Zero-shot | Khmer only | 10.66% | 72.46% |
| Zero-shot | Mixed (2 lines) | 8.57% | 71.43% |
| Zero-shot | Clear | 10.92% | 72.21% |
| Zero-shot | Partly unclear | 8.98% | 74.19% |
| **Fine-tuned** | **Overall** | **6.69%** | **55.68%** |
| **Fine-tuned** | **Khmer only** | **6.71%** | **56.05%** |
| **Fine-tuned** | **Mixed (2 lines)** | **4.29%** | **28.57%** |
| **Fine-tuned** | **Clear** | **7.06%** | **56.67%** |
| **Fine-tuned** | **Partly unclear** | **4.49%** | **48.39%** |

The test set has no Latin lines, so Latin CER cannot be measured.

### Error types (test)

| Model | Substitutions | Deletions | Insertions | Space-only edits | CER | CER ignoring spaces |
|-------|--------------:|----------:|-----------:|-----------------:|----:|--------------------:|
| Zero-shot | 413 | 256 | 96 | 123 | 10.64% | 9.06% |
| Fine-tuned | 257 | 133 | 91 | 81 | 6.69% | 5.67% |

| Property | Value |
|----------|-------|
| Parameters | 21.4M |
| Inference speed | about 18.4 ms per line model only, 22.7 ms end to end (batch size 1, T4 GPU) |
| Training time | about 30 s per epoch, about 53 minutes for 100 epochs (T4) |
| CER on 200 train lines | 0.48% (val 5.74%, test 6.69%) |

### Notes

- Spaces are often optional in Khmer. Much of the WER comes from spacing: ignoring spaces, test CER drops from 6.69% to 5.67%.
- The model fits the training lines far better than new writers (0.48% vs 6.69% CER), so more data would likely help more than more epochs.
- Fine-tuning cuts substitutions by 38% and deletions by 48%; insertions change little.
- The worst lines are short lines, partly unclear lines and proper names.
- Mixed-script results rest on 2 test lines and should not be over-read.

## Evaluation metrics

- **CER**: character error rate, computed at corpus level with Levenshtein distance.
- **WER**: word error rate, the same method on whitespace-split words.
- Both sides are NFC-normalised, stripped of zero-width characters and whitespace-normalised before scoring.

## Usage

### Requirements

```bash
pip install --no-deps "anaksor-ocr==0.5.0"
pip install pyclipper shapely safetensors pyyaml onnxruntime gradio
```

Colab already provides PyTorch, OpenCV, pandas and matplotlib.

### Train and evaluate

1. Open `notebooks/khmer-svtrv2-ctc-finetune.ipynb` in Google Colab with a GPU runtime (T4 is enough).
2. In the config cell, set `DATA_ZIP` (or `DATA_DIR`) and `OUT_DIR`.
3. Run all cells.

| Flag | Effect |
|------|--------|
| `RESUME = True` | Continue from `OUT_DIR/last.pt` after a disconnect |
| `RUN_TEST = False` | Train only, skip test scoring |
| `RUN_OVERFIT_TEST = True` | Re-run the 16-line overfit check (about 1 minute) |

### Outputs (written to `OUT_DIR`)

| File | Content |
|------|---------|
| `best_model.pt`, `last.pt` | Best (lowest val CER) and latest checkpoints |
| `zero_shot_val.json` | Zero-shot val metrics and the margin choice |
| `vocab.json` | CTC classes |
| `history.csv`, `curves.png` | Loss and val CER/WER per epoch |
| `predictions.csv` | Fine-tuned test predictions (`line_id`, `predicted_text`) |
| `predictions_zeroshot.csv` | Zero-shot test predictions |
| `test_predictions_all.csv` | References and both predictions per line |
| `test_results.csv` | Main results table |
| `error_types.csv` | Substitutions, deletions, insertions and space-only edits |
| `worst_lines.png` | The worst test lines |
| `config.json`, `run_summary.json` | Hyper-parameters, best epoch, best val CER, speed |
| `compare_zeroshot_vs_finetuned.png` | CER/WER comparison chart |

### Demo

The last cell launches a Gradio app. Upload one handwritten line and optionally the true text. The app shows the zero-shot and fine-tuned transcriptions and their CER.

## Model weights

`best_model.pt` (best epoch 24, val CER 5.74%, test CER 6.69%): [Download from Google Drive](https://drive.google.com/file/d/1KKWS5Ug8wTpE6lFQOwgBYeHrQzGARv7i/view?usp=sharing)

## License

The base model and the `anaksor-ocr` package are Apache-2.0 licensed. Check the dataset's license before redistributing it.
