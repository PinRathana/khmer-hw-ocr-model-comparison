# Khmer Handwritten OCR: Model Comparison

Line-level Khmer handwritten text recognition. We train five OCR models on the same writer-split dataset and compare
them with the same metrics (CER and WER) on the same 217-line test set. Four models are fine-tuned from existing
Khmer OCR checkpoints; one (TRBA) is trained from scratch. An existing Khmer OCR model, Netra-OCR, used zero-shot,
is the baseline.

Computer Vision course final project, Cambodia Academy of Digital Technology (CADT), Year 4 Term I. Group G02.

| | |
|---|---|
| Paper | [paper/G02_T03_Paper.pdf](paper/G02_T03_Paper.pdf) |
| Slides | [slide/G02_T03_Slide.pdf](slide/G02_T03_Slide.pdf) |
| Demo | [demo/khmer_ocr_demo.ipynb](demo/khmer_ocr_demo.ipynb): all six models side by side (Gradio, Colab) |

## Results (test set, 217 lines, 6 unseen writers, scored once)

| Rank | Model | Owner | Start | Params | Zero-shot CER | Test CER | Zero-shot WER | Test WER | Best epoch | Details |
|-----:|-------|-------|-------|-------:|--------------:|---------:|--------------:|---------:|-----------:|---------|
| 1 | **SVTRv2-CTC** | Ponh Sorphea | Khmer OCR checkpoint (`Sokheng/anaksor-ocr`) | 21.4M | 10.64% | **6.69%** | 72.45% | **55.68%** | 24 | [models/svtrv2](models/svtrv2/README.md) |
| 2 | TrOCR | Khean Sievlinh | Khmer TrOCR (`kcsheang/khmerclipper-trocr-khmer`) | 334.1M | 18.71% | 12.65% | 83.24% | 64.55% | 76 | [models/trocr](models/trocr/README.md) |
| 3 | Kiri-OCR | Pin Rathana | Printed-Khmer OCR (`mrrtmob/kiri-ocr`) | 22.5M | 63.95% | 17.46% | 103.66% | 72.06% | 95 | [models/kiri](models/kiri/README.md) |
| 4 | TRBA + CTC | Kim Jessica | Random weights (trained from scratch) | 29.1M | – | 18.87% | – | 86.51% | 93 | [models/trba](models/trba/README.md) |
| 5 | CRNN-CTC | Tes Sana | Printed Siemreap/Arial OCR (`KimkosalYon/siemreap-arial-khmer-ocr`) | 13.6M | 93.70% | 34.01% | 100.39% | 96.92% | 82 | [models/CRNN + CTC](models/CRNN%20%2B%20CTC/Readme.md) |
| – | Netra-OCR (baseline) | – | Published model, no training | 19M | 50.52% | – | 155.49% | – | – | [notebooks/netra_ocr_comparison.ipynb](notebooks/netra_ocr_comparison.ipynb) |

- **Zero-shot** = the pretrained checkpoint before any training on our data. TRBA has no pretrained version, so it has
  no zero-shot score.
- **Kiri-OCR** is scored with its attention decoder and greedy decoding, like every other model. The demo runs it with
  beam search, which gives a slightly lower CER (16.40% reported by its owner).
- **Netra-OCR** was scored in its own notebook (50.52% CER, 155.49% WER). The TRBA notebook scores the same model at
  50.94% / 156.07% with a different inference batch; the difference is under half a point.

### Validation results

| Model | Val CER | Val WER |
|-------|--------:|--------:|
| SVTRv2-CTC | 5.74% | 46.83% |
| TrOCR | 9.20% | 53.57% |
| Kiri-OCR | 12.95% | 57.54% |
| TRBA + CTC | 16.60% | 79.96% |
| CRNN-CTC | 29.21% | 93.65% |
| Netra-OCR (zero-shot) | 51.75% | 163.89% |

### Main findings

1. **Every trained model beats the baseline.** The best, SVTRv2-CTC, removes about 87% of Netra-OCR's character errors.
2. **The starting point matters more than size.** SVTRv2-CTC (21.4M parameters) beats TrOCR (334.1M). The four
   fine-tuned models finish in the same order as they started (zero-shot).
3. **Fine-tuning helps most where the start is far from handwriting:** Kiri-OCR 63.95% → 17.46%, CRNN-CTC 93.70% → 34.01%.
4. **Training from scratch works with CTC.** TRBA with an attention decoder only collapsed (79.44% test CER, 12
   distinct outputs for 217 lines). Adding a CTC head brought it to 18.87%, close to the fine-tuned Kiri-OCR.
5. **Writer style is the main source of error,** and WER is high for every model because Khmer has no spaces between
   words: one wrong character makes a whole phrase wrong. CER is the main metric.

## Team

| Member | Model | Notebook | Model folder |
|--------|-------|----------|--------------|
| Ponh Sorphea | SVTRv2-CTC (fine-tuned) | [khmer-svtrv2-ctc-finetune.ipynb](notebooks/khmer-svtrv2-ctc-finetune.ipynb) | [models/svtrv2](models/svtrv2/README.md) |
| Khean Sievlinh | TrOCR (fine-tuned) | [khmer-trocr-finetune.ipynb](notebooks/khmer-trocr-finetune.ipynb) | [models/trocr](models/trocr/README.md) |
| Pin Rathana | Kiri-OCR (fine-tuned) | [kiri_finetune.ipynb](notebooks/kiri_finetune.ipynb) | [models/kiri](models/kiri/README.md) |
| Kim Jessica | TRBA + CTC (from scratch) | [khmer-trba-ctc-attention.ipynb](notebooks/khmer-trba-ctc-attention.ipynb) | [models/trba](models/trba/README.md) |
| Tes Sana | CRNN-CTC (fine-tuned) | [Final_OCR_CRNN.ipynb](notebooks/Final_OCR_CRNN.ipynb) | [models/CRNN + CTC](models/CRNN%20%2B%20CTC/Readme.md) |

## Models

| Model | Architecture | Input | Loss | Learning rate | GPU |
|-------|--------------|-------|------|---------------|-----|
| SVTRv2-CTC | SVTRv2-B encoder + CTC head | Height 48, aspect-ratio buckets | CTC | 5e-5 encoder, 2e-4 head | T4 |
| TrOCR | ViT encoder + Transformer decoder | 384×384 RGB | Cross-entropy | 3e-5 encoder, 8e-5 decoder | H100 |
| Kiri-OCR | CNN + Transformer encoder, CTC head + attention decoder | 48×640 | 0.5 CTC + 0.5 CE | 5e-5 encoder, 2e-4 heads | T4 |
| TRBA + CTC | TPS + ResNet + BiLSTM + attention decoder, plus a CTC head | 48×640 | 0.5 CTC + 0.5 CE | 1e-3 | RTX 5060 Laptop |
| CRNN-CTC | ResNet18 + 2-layer BiGRU + CTC head | 64×1536 | CTC | 1e-4 backbone, 3e-4 head | T4 |

## Shared protocol

Every model follows the same rules, so the numbers can be compared directly:

- **Data:** `khmer_hw_ocr_v1.0_gold`, split by writer: train 1,606 lines (36 writers), val 194 (6), test 217 (6).
  No writer appears in more than one split. See [data/](data/README.md).
- **Text cleaning:** labels and predictions are Unicode NFC-normalised, zero-width characters are removed and spaces
  are collapsed.
- **Images:** grayscale, inverted if the background is dark, then resized to each model's input format.
- **Augmentation (train only, 80% of lines):** margins, width stretch, small rotation and slant, stroke thickness,
  blur, contrast and noise.
- **Training:** 100 epochs, AdamW, 5% warm-up then cosine decay, seed 42; the checkpoint with the lowest validation
  CER is kept.
- **Test:** scored once, after training, with greedy decoding.
- **Metrics:** corpus-level CER (main) and WER with Levenshtein distance. Code: [evaluation/metrics.py](evaluation/metrics.py).

## Repository structure

```
khmer-hw-ocr-model-comparison/
├── README.md                     # this file: overview, results, team
├── requirements.txt              # Python packages for all models
├── notebooks/                    # one training/evaluation notebook per model, plus the baseline
│   ├── khmer-svtrv2-ctc-finetune.ipynb
│   ├── khmer-trocr-finetune.ipynb
│   ├── kiri_finetune.ipynb
│   ├── khmer-trba-ctc-attention.ipynb
│   ├── Final_OCR_CRNN.ipynb
│   └── netra_ocr_comparison.ipynb    # Netra-OCR zero-shot baseline + all-model comparison
├── models/                       # one folder per model: README, results, predictions, plots
│   ├── svtrv2/
│   ├── trocr/
│   ├── kiri/
│   ├── trba/
│   └── CRNN + CTC/
├── evaluation/                   # shared CER/WER code
├── demo/                         # 6-model Gradio demo notebook
├── paper/                        # final paper (PDF)
├── slide/                        # presentation slides (PDF)
├── data/                         # dataset description only (the data itself is private)
└── docs/images/                  # figures
```

## Quick start

**Train or evaluate one model**

1. Open the model's notebook from `notebooks/` (Google Colab with a GPU runtime, or a local CUDA GPU for TRBA).
2. In its config cell, set `DATA_ZIP` or `DATA_DIR` (the folder with `train/ val/ test/`) and `OUT_DIR`.
3. Run all cells. Checkpoints, predictions, results tables and plots are written to `OUT_DIR`.

**Score a predictions file with the shared metric**

```bash
python evaluation/metrics.py path/to/test/metadata.csv models/trba/predictions.csv
```

**Run the demo**

Open [demo/khmer_ocr_demo.ipynb](demo/khmer_ocr_demo.ipynb) in Colab (T4 GPU), run all cells and open the Gradio link.
It shows what each of the six models reads from one handwritten line.

## Model weights

Checkpoints are too large for GitHub (`*.pt` is in `.gitignore`).

| Model | Weights |
|-------|---------|
| SVTRv2-CTC | [best_model.pt (Google Drive)](https://drive.google.com/file/d/1KKWS5Ug8wTpE6lFQOwgBYeHrQzGARv7i/view?usp=sharing) |
| TrOCR | _add link_ |
| Kiri-OCR | _add link_ |
| TRBA + CTC | _add link_ |
| CRNN-CTC | _add link_ |

## References

- Baek et al., *What Is Wrong With Scene Text Recognition Model Comparisons?*, ICCV 2019 (TRBA).
- Shi et al., *An End-to-End Trainable Neural Network for Image-Based Sequence Recognition*, TPAMI 2017 (CRNN).
- Li et al., *TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models*, AAAI 2023.
- Du et al., *SVTRv2: CTC Beats Encoder-Decoder Models in Scene Text Recognition*, arXiv 2411.15858.
- Keo et al., *State-of-the-Art Khmer Text Recognition Using Deep Learning Models*, 2024.

## License

Code in this repository: add a license (for example MIT). Each base model keeps its own license (TrOCR checkpoint:
MIT; Kiri-OCR and anaksor-ocr: Apache-2.0). The dataset is private to the course and is not redistributed here.
