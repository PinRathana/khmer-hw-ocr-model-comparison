# Kiri-OCR: Khmer Handwritten OCR

Fine-tuning Kiri-OCR for line-level Khmer handwritten text recognition. This is the Kiri-OCR entry in the Khmer handwritten OCR model comparison.

## Overview

| Item | Details |
|------|---------|
| Task | Line-level Khmer handwritten OCR (one text line per image) |
| Base model | [`mrrtmob/kiri-ocr`](https://huggingface.co/mrrtmob/kiri-ocr) ([code](https://github.com/mrrtmob/kiri-ocr), Apache-2.0), package `kiri-ocr==0.2.15` |
| Architecture | CNN stem, Transformer encoder, CTC head, plus an attention Transformer decoder |
| Parameters | 22.5M |
| Input | 48x640 grayscale (aspect ratio kept, right-padded with gray) |
| Tokenizer | Kiri's own character vocabulary, unchanged |
| Loss | 0.5 x CTC + 0.5 x decoder cross-entropy (label smoothing 0.1) |
| Framework | PyTorch |
| Hardware | Google Colab GPU (T4), fp16 autocast |

The pretrained model was trained mostly on printed Khmer text. It is evaluated first as-is (zero-shot), then fine-tuned on handwriting.

## Project structure

```
notebooks/
└── kiri_finetune.ipynb       # full pipeline: data, training, evaluation, analysis
models/kiri/
├── README.md                 # this file
├── run_summary.json          # best epoch, best val CER, decoding head
├── test_results.csv          # main results table
├── test_results_all_heads.csv
├── predictions.csv           # fine-tuned test predictions
├── predictions_zeroshot.csv  # zero-shot test predictions
├── test_predictions_all.csv  # references + all predictions per line
├── curves.png                # training loss and val CER
├── compare_zeroshot_vs_finetuned.png
└── figures/                  # overall CER, per-line CER distribution, CER by script, line-by-line
```

## Dataset

`khmer_hw_ocr_v1.0_gold`, split by writer (same split as every model in this repo): train 1,606 lines, val 194, test 217. See [data/](../../data/README.md).

## Pipeline

1. Dataset inspection
2. Load pretrained Kiri-OCR, pick the attention-head count on 32 val lines (8 heads chosen), check vocabulary coverage (no train/val character is missing)
3. Zero-shot CER/WER on val (CTC and decoder heads)
4. Preprocessing and augmentation (train only)
5. Fine-tune for 100 epochs, validate every epoch, keep the best checkpoint
6. Test evaluation, run once after training: best fine-tuned checkpoint and zero-shot Kiri
7. Analysis: overall, Khmer-only, clear and partly-unclear subsets, worst lines

### Preprocessing

All splits: grayscale, invert if the page is dark (mean below 127), resize to height 48 keeping aspect ratio (squeezed if wider than 640), pad right with gray 128 to 640, scale to [-1, 1].

### Augmentation (train only, applied with probability 0.8)

Margin padding, width stretch, small rotation and slant, stroke thickness change, blur, contrast change and noise.

## Training configuration

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 100 (no early stopping, best val CER kept), same budget as the other models |
| Batch size | 32 |
| Optimizer | AdamW, weight decay 0.01, betas (0.9, 0.98) |
| Learning rate | 5e-5 backbone (stem + encoder), 2e-4 heads (CTC + decoder) |
| Schedule | 5% linear warmup, then cosine decay |
| Loss weights | CTC 0.5, decoder 0.5 |
| Label smoothing | 0.1 |
| Gradient clipping | 1.0 |
| Precision | fp16 autocast |
| Seed | 42 |

## Results

### Validation

| Model | Head | CER | WER |
|-------|------|----:|----:|
| Zero-shot | CTC | 59.64% | 103.57% |
| Zero-shot | Decoder | 61.00% | 113.69% |
| Fine-tuned (best epoch 95) | CTC | 13.77% | 65.87% |
| **Fine-tuned (best epoch 95)** | **Decoder** | **12.95%** | **57.54%** |

The head used on test was picked on val: decoder for the fine-tuned model, CTC for zero-shot.

### Test (217 lines, scored once)

| Model | Subset | CER | WER |
|-------|--------|----:|----:|
| Zero-shot (CTC) | Overall | 63.95% | 103.66% |
| Zero-shot (CTC) | Khmer only | 64.09% | 103.52% |
| Zero-shot (CTC) | Clear | 65.25% | 103.28% |
| Zero-shot (CTC) | Partly unclear | 56.35% | 106.45% |
| **Fine-tuned (decoder)** | **Overall** | **17.46%** | **72.06%** |
| **Fine-tuned (decoder)** | **Khmer only** | **17.59%** | **72.66%** |
| **Fine-tuned (decoder)** | **Clear** | **18.96%** | **72.87%** |
| **Fine-tuned (decoder)** | **Partly unclear** | **8.69%** | **66.13%** |

Fine-tuning lowers overall test CER by 46.49 points (a 72.7% relative reduction). The fine-tuned CTC head scores 18.96% CER / 82.66% WER overall; all four model/head combinations are in `test_results_all_heads.csv`.

![Zero-shot vs fine-tuned](compare_zeroshot_vs_finetuned.png)

![Training curves](curves.png)

### Notes

- A WER above 100% means the zero-shot model inserted more words than the reference has.
- "Partly unclear" lines score a lower CER than "clear" lines, as with TrOCR.

## Evaluation metrics

- **CER**: character error rate, computed at corpus level with Levenshtein distance.
- **WER**: word error rate, the same method on whitespace-split words.
- Both sides are NFC-normalised, stripped of zero-width characters and whitespace-normalised before scoring. Code: [evaluation/metrics.py](../../evaluation/metrics.py).

## Usage

### Requirements

```bash
pip install --no-deps "kiri-ocr==0.2.15"
pip install safetensors huggingface_hub opencv-python pandas matplotlib tqdm
```

On Colab, `--no-deps` avoids reinstalling torch.

### Train and evaluate

1. Open `notebooks/kiri_finetune.ipynb` in Google Colab with a GPU runtime.
2. In the config cell, set `DATA_ZIP` (or `DATA_DIR`) and `OUT_DIR`.
3. Run all cells.

| Flag | Effect |
|------|--------|
| `RESUME = True` | Continue from `OUT_DIR/last.pt` after a disconnect |
| `RUN_TEST = False` | Train only, skip test scoring |

### Model weights

`best_model.pt` is not stored in this repo. Download: _add Hugging Face / Drive link_

## License

Kiri-OCR is Apache-2.0 licensed. Check the dataset's license before redistributing it.
