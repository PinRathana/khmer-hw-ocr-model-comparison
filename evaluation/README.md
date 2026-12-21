# Evaluation

All models are scored the same way, so their numbers can be compared directly.

- **CER**: corpus-level character error rate (total Levenshtein edits / total reference characters).
- **WER**: the same on whitespace-split words.
- Before scoring, references and predictions are NFC-normalised, zero-width characters (U+200B, U+200C, U+200D, U+FEFF) are removed, and whitespace is collapsed.
- Subsets reported: overall, Khmer only, clear, partly unclear.

## Files

| File | Content |
|------|---------|
| `metrics.py` | `clean_text`, `levenshtein`, `cer_wer` (same code as the notebooks) |
| `comparison.csv` | _to add_: one row per model with test CER/WER (zero-shot and fine-tuned) |

## Scoring a predictions file

```bash
python evaluation/metrics.py path/to/test/metadata.csv models/kiri/predictions.csv
```

Each model's `predictions.csv` has the columns `line_id` and `predicted_text`, where `line_id` is the image file name without `.png`.
