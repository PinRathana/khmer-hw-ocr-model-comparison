<img width="1137" height="60" alt="image" src="https://github.com/user-attachments/assets/f6fc7eab-5a15-4aec-8123-d3366c8b75ce" /># Khmer Handwritten OCR: Model Comparison

Line-level Khmer handwritten text recognition. We fine-tune several OCR models on the same writer-split dataset and compare them with the same metrics (CER and WER), on the same 217-line test set.

Computer Vision course final project.

## Results (test set, 217 lines, scored once)

| Model | Params | Zero-shot CER | Fine-tuned CER | Zero-shot WER | Fine-tuned WER | Details |
|-------|-------:|--------------:|---------------:|--------------:|---------------:|---------|
| TrOCR (`kcsheang/khmerclipper-trocr-khmer`) | 334.1M | 18.71% | **12.65%** | 83.24% | **64.55%** | [models/trocr](models/trocr/README.md) |
| Kiri-OCR (`mrrtmob/kiri-ocr`) | 22.5M | 63.95% | 16.40% | 103.66% | 71.68% | [models/kiri](models/kiri/README.md) |
| TRBA + CTC (trained from scratch) | 29.1M | 50.94%* | 18.87% | 156.07%* | 86.51% | [models/trba](models/trba/README.md) |
| _Model 4_ | | | | | | _coming_ |
| _Model 5_ | | | | | | _coming_ |

\* TRBA has no pretrained model, so its zero-shot column is the zero-shot Netra-OCR baseline (a printed-Khmer OCR model), not TRBA itself.

CER and WER are corpus-level, after NFC normalisation, zero-width removal and whitespace normalisation of both sides. See [evaluation/](evaluation/README.md).

## Repository structure

```
khmer-hw-ocr-model-comparison/
├── README.md                 # this file: overview + results table
├── requirements.txt          # Python packages for all models
├── notebooks/                # one training/evaluation notebook per model
│   ├── khmer-trocr-finetune.ipynb
│   ├── kiri_finetune.ipynb
│   └── khmer-trba-ctc-attention.ipynb
├── models/                   # one folder per model: README, results, predictions, plots
│   ├── trocr/
│   ├── kiri/
│   └── trba/
├── data/                     # dataset description only (the data itself is private)
├── evaluation/               # shared CER/WER code and the comparison table
├── demo/                     # demo app and sample line images
├── paper/                    # report / paper (PDF + source)
└── docs/images/              # figures used in READMEs and the paper
```

## Links

| What | Link |
|------|------|
| Paper / report | [paper/](paper/README.md) |
| Demo | [demo/](demo/README.md) |
| TrOCR weights | _add Hugging Face / Drive link_ |
| Kiri-OCR weights | _add Hugging Face / Drive link_ |
| TRBA weights | _add Hugging Face / Drive link_ |
| Dataset | `khmer_hw_ocr_v1.0_gold` (private, see [data/](data/README.md)) |

## Quick start

1. Open the notebook for a model in `notebooks/` in Google Colab with a GPU runtime.
2. In its config cell, point `DATA_ZIP` (or `DATA_DIR`) at the dataset and set `OUT_DIR`.
3. Run all cells. Outputs (checkpoints, predictions, results tables, plots) are written to `OUT_DIR`.

## Team

| Member | Model |
|--------|-------|
| _name_ | TrOCR |
| _name_ | Kiri-OCR |
| _name_ | TRBA |
| _name_ | _model 4_ |
| _name_ | _model 5_ |

## License

Code in this repository: add a license (for example MIT). Each base model keeps its own license (TrOCR checkpoint: MIT, Kiri-OCR: Apache-2.0). The dataset is not redistributed here.
