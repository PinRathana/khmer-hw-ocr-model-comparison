# Dataset

`khmer_hw_ocr_v1.0_gold`: line-level Khmer handwriting. **The images are private and are not stored in this repository.** Do not commit them.

## Splits (by writer: no writer appears in more than one split)

| Split | Lines | Pages | Writers |
|-------|------:|------:|--------:|
| Train | 1,606 | 363 | 36 |
| Val | 194 | 53 | 6 |
| Test | 217 | 51 | 6 |

## Layout after unzipping

```
train/  metadata.csv + line images
val/    metadata.csv + line images
test/   metadata.csv + line images
```

`metadata.csv` columns: `file_name`, `text`, `page_id`, `writer_id`, `script`, `legibility`.

- Script: mostly Khmer, plus a few mixed Khmer/Latin lines.
- Legibility: `clear` or `partly unclear`.
- Labels are NFC-normalised with zero-width characters removed.

## Rules for every model

- Train on `train`, choose checkpoints and settings on `val` only.
- Score `test` once, after training.
- Report CER/WER with [evaluation/metrics.py](../evaluation/metrics.py) so numbers are comparable.
