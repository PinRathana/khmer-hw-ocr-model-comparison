# TrOCR: Khmer Handwritten OCR

Fine-tuning a Khmer TrOCR model for line-level handwritten text recognition. This is the TrOCR entry in the Khmer handwritten OCR model comparison.

## Overview

| Item | Details |
|------|---------|
| Task | Line-level Khmer handwritten OCR (one text line per image) |
| Base model | [`kcsheang/khmerclipper-trocr-khmer`](https://huggingface.co/kcsheang/khmerclipper-trocr-khmer) (MIT) |
| Architecture | `VisionEncoderDecoderModel`: ViT image encoder, Transformer text decoder |
| Parameters | 334.1M |
| Input | 384x384 RGB (grayscale line image converted to RGB) |
| Tokenizer | The checkpoint's own byte-level BPE with one token per Khmer character (vocab 50,414), unchanged |
| Loss | Cross-entropy with label smoothing 0.1 |
| Framework | PyTorch, Hugging Face Transformers |
| Hardware | One NVIDIA H100 80 GB (Google Colab), bfloat16 |

The pretrained model was trained mostly on printed or screen Khmer text. It is evaluated first as-is (zero-shot), then fine-tuned on handwriting.

## Project structure

```
notebooks/
└── khmer-trocr-finetune.ipynb    # full pipeline: data, training, evaluation, demo
```

## Dataset

`khmer_hw_ocr_v1.0_gold`: split by writer, so no writer appears in more than one split.

| Split | Lines | Pages | Writers |
|-------|------:|------:|--------:|
| Train | 1,606 | 363 | 36 |
| Val | 194 | 53 | 6 |
| Test | 217 | 51 | 6 |

- Each split has a `metadata.csv` with `file_name`, `text`, `script`, `legibility` and the writer ID.
- Script: mostly Khmer, plus a few mixed Khmer/Latin lines.
- Legibility: `clear` or `partly unclear`.
- Mean label length is about 33 characters (max 97). Mean tokens per label is 34.4, and the maximum generation length is set to 103.
- Labels are NFC-normalised with zero-width characters removed.
- All train, val and test labels round-trip through the tokenizer without loss.

## Pipeline

1. Dataset inspection
2. Load the pretrained Khmer TrOCR and check tokenizer coverage
3. Zero-shot CER/WER on val
4. Preprocessing and augmentation (train only)
5. Fine-tune for 100 epochs, validate every epoch, keep the best checkpoint
6. Test evaluation, run once after training
7. Analysis: overall, Khmer-only, clear and partly-unclear subsets, best and worst lines, plots
8. Gradio demo comparing zero-shot and fine-tuned output

### Preprocessing

All splits: grayscale, invert if the page is dark (mean below 127), convert to RGB, then the checkpoint's own image processor (resize to 384x384, rescale, normalise with mean and std 0.5).

### Augmentation (train only, applied with probability 0.8)

Margin padding, width stretch, small rotation and slant, stroke thickness change, blur, contrast change and noise.

## Training configuration

| Hyperparameter | Value |
|----------------|-------|
| Epochs | 100 (no early stopping, best val CER kept) |
| Batch size | 32 |
| Optimizer | AdamW, weight decay 0.01, betas (0.9, 0.98) |
| Learning rate | 3e-5 encoder, 8e-5 decoder |
| Schedule | 5% linear warmup, then cosine decay |
| Label smoothing | 0.1 |
| Precision | bfloat16 autocast (TF32 enabled) |
| Decoding | Greedy (`num_beams=1`) for val and test |
| Seed | 42 |
| Data workers | 4 |

## Results

### Validation

| Model | CER | WER |
|-------|----:|----:|
| Zero-shot | 16.82% | 79.17% |
| Fine-tuned (best epoch 76) | 9.20% | 53.57% |

### Test (217 lines, scored once)

| Model | Subset | CER | WER |
|-------|--------|----:|----:|
| Zero-shot | Overall | 18.71% | 83.24% |
| Zero-shot | Khmer only | 18.83% | 83.40% |
| Zero-shot | Clear | 19.85% | 84.25% |
| Zero-shot | Partly unclear | 12.03% | 75.81% |
| **Fine-tuned** | **Overall** | **12.65%** | **64.55%** |
| **Fine-tuned** | **Khmer only** | **12.72%** | **64.84%** |
| **Fine-tuned** | **Clear** | **13.20%** | **65.65%** |
| **Fine-tuned** | **Partly unclear** | **9.46%** | **56.45%** |

Fine-tuning lowers overall test CER by 6.06 points (a 32.4% relative reduction).

| Property | Value |
|----------|-------|
| Parameters | 334.1M |
| Inference speed | about 648 ms per line (batch size 1, GPU) |

### Notes

- Short lines, digits and mixed-script lines produce the highest per-line CER.
- "Partly unclear" lines score a lower CER than "clear" lines in both the zero-shot and fine-tuned runs. The notebook doesn't say why.

## Evaluation metrics

- **CER**: character error rate, computed at corpus level with Levenshtein distance.
- **WER**: word error rate, the same method on whitespace-split words.
- Both sides are NFC-normalised, stripped of zero-width characters and whitespace-normalised before scoring.

## Usage

### Requirements

```bash
pip install transformers accelerate seaborn tensorboard gradio opencv-python pandas matplotlib tqdm
```

### Train and evaluate

1. Open `notebooks/khmer-trocr-finetune.ipynb` in Google Colab with a GPU runtime.
2. In the config cell, set `DATA_ZIP` (or `DATA_DIR`) and `OUT_DIR`.
3. Run all cells.

| Flag | Effect |
|------|--------|
| `RESUME = True` | Continue from `OUT_DIR/last.pt` after a disconnect |
| `RUN_TEST = False` | Train only, skip test scoring |

### Outputs (written to `OUT_DIR`)

| File | Content |
|------|---------|
| `best_model.pt`, `last.pt` | Best (lowest val CER) and latest checkpoints |
| `zero_shot_val.json` | Zero-shot val metrics |
| `curves.png` | Training loss and val CER curves |
| `predictions.csv` | Fine-tuned test predictions (`line_id`, `predicted_text`) |
| `predictions_zeroshot.csv` | Zero-shot test predictions |
| `test_predictions_all.csv` | References and both predictions per line |
| `test_results.csv` | Main results table |
| `run_summary.json` | Best epoch, best val CER, base model |
| `compare_zeroshot_vs_finetuned.png` | CER/WER comparison chart |
| `tensorboard/` | TensorBoard logs |

### Demo

The last cells launch a Gradio app. Upload one handwritten line and optionally the true text. The app shows the zero-shot and fine-tuned transcriptions and their CER.

## License

The base model is MIT licensed. Check the dataset's license before redistributing it.
