"""Shared CER/WER for the Khmer handwritten OCR comparison.

Usage:
    python evaluation/metrics.py <test/metadata.csv> <predictions.csv>

predictions.csv needs the columns line_id, predicted_text (line_id = image file name without .png).
"""
import sys
import unicodedata

ZERO_WIDTH = ("\u200b", "\u200c", "\u200d", "\ufeff")


def clean_text(t):
    t = unicodedata.normalize("NFC", str(t))
    for zw in ZERO_WIDTH:
        t = t.replace(zw, "")
    return " ".join(t.split())


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer_wer(refs, hyps):
    """Corpus-level CER and WER after normalising both sides."""
    ce = cn = we = wn = 0
    for r, h in zip(refs, hyps):
        r, h = clean_text(r), clean_text(h)
        ce += levenshtein(r, h)
        cn += max(1, len(r))
        we += levenshtein(r.split(), h.split())
        wn += max(1, len(r.split()))
    return {"CER": ce / cn, "WER": we / wn, "n": len(refs)}


def main(metadata_csv, predictions_csv):
    import pandas as pd

    ref = pd.read_csv(metadata_csv, dtype=str, keep_default_na=False)
    ref["line_id"] = ref.file_name.str.replace(r"\.png$", "", regex=True)
    pred = pd.read_csv(predictions_csv, dtype=str, keep_default_na=False)
    df = ref.merge(pred, on="line_id", how="left").fillna({"predicted_text": ""})
    missing = (df.predicted_text == "").sum()
    subsets = {"overall": df}
    if "script" in df:
        subsets["khmer only"] = df[df.script == "khmer"]
    if "legibility" in df:
        subsets["clear"] = df[df.legibility == "clear"]
        subsets["partly unclear"] = df[df.legibility == "partly unclear"]
    for name, sub in subsets.items():
        if len(sub):
            m = cer_wer(sub.text, sub.predicted_text)
            print(f"{name:15s} CER {m['CER']:.2%}  WER {m['WER']:.2%}  (n={m['n']})")
    if missing:
        print(f"warning: {missing} lines have no prediction (scored as empty)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
