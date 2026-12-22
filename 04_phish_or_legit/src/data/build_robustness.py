"""Build the SYNTHETIC robustness sets (never used for training, tuning, thresholds or model selection).

Run:  python -m src.data.build_robustness

  legacy_synthetic : the 2,000 template-generated messages of the original lab (data/messages_synthetic.csv),
                     labels 'phish'/'legit' given by the generator ("phishing-style" vs "legit"), deduplicated.
  hard_cases       : 40 hand-written pedagogical messages (data/raw/hard_cases.csv), label by design,
                     grouped by difficulty (negation, very short, long, spelling variants, URL / no URL...).
Both are clearly marked is_synthetic = 1 and must never be reported as real-world performance.
"""
import json

import pandas as pd

from src.data.build_dataset import _key
from src.paths import DATA, METRICS, RAW, ROBUSTNESS_CSV
from src.preprocessing.text import has_url, mask_pii, normalize, tokenize


def main():
    syn = pd.read_csv(DATA / "messages_synthetic.csv")
    syn = pd.DataFrame({"text": syn["text"].map(mask_pii), "label": (syn["label"] == "phish").astype(int),
                        "label_original": syn["label"], "category": "template_" + syn["label"],
                        "source": "legacy_synthetic_lab04"})
    n0 = len(syn)
    syn = syn[~syn["text"].map(_key).duplicated()]
    hard = pd.read_csv(RAW / "hard_cases.csv")
    hard = pd.DataFrame({"text": hard["text"].map(mask_pii), "label": hard["label"],
                         "label_original": hard["label"].map({0: "legit", 1: "phishing"}),
                         "category": hard["category"], "source": "hard_cases_handwritten"})
    df = pd.concat([syn, hard], ignore_index=True)
    df["id"] = [f"rob_{i:05d}" for i in range(len(df))]
    df["channel"], df["language"], df["is_synthetic"], df["split"] = "sms", "en", 1, "robustness"
    df["has_url"] = df["text"].map(has_url).astype(int)
    df["n_tokens"] = df["text"].map(lambda t: len(tokenize(normalize(t))))
    df.to_csv(ROBUSTNESS_CSV, index=False)
    log = {"legacy_synthetic_raw": n0, "legacy_synthetic_after_dedup": len(syn),
           "hard_cases": len(hard), "counts": {f"{s}/{l}": int(n) for (s, l), n in
                                                df.groupby(["source", "label"]).size().items()}}
    (METRICS / "robustness_build_log.json").write_text(json.dumps(log, indent=2))
    print(log)


if __name__ == "__main__":
    main()
