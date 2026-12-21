"""Build the independent EXTERNAL test set (never used for training, tuning, thresholds or model selection).

Run:  python -m src.data.build_external        (after src.data.build_dataset)

Positives : SmishTank (Timko & Rahman, 2024) - smishing messages reported by the public on smishtank.com,
            2022-2023, mostly United States. Text = `MainText` (message body without the screenshot header).
Negatives : ExAIS_SMS (Abayomi-Alli et al.) - HAM messages *received* by 20 consenting participants of a
            Nigerian university, 2014-2015.
Probe     : ExAIS SPAM messages received (operator promotions...) - spam, NOT phishing; reported separately.

Independence checks: every external message is compared with the WHOLE main corpus (all splits, all labels)
and with the other external sources; exact duplicates and near-duplicates (cosine >= threshold) are removed
and counted.
"""
import glob
import json
import re

import numpy as np
import pandas as pd

from src.data.build_dataset import _key
from src.data.fetch import sha256
from src.data.grouping import near_duplicate_pairs
from src.paths import CORPUS_CSV, EXTERNAL, EXTERNAL_CSV, METRICS, load_config
from src.preprocessing.text import has_url, mask_pii, normalize, tokenize

SMISHTANK = EXTERNAL / "raw" / "smishtank.csv"
EXAIS_DIR = EXTERNAL / "raw" / "ExAIS_SMS_Spam_Dataset" / "ExAIS_SMS Spam Dataset"


def load_smishtank() -> pd.DataFrame:
    raw = pd.read_csv(SMISHTANK, encoding="latin-1")
    df = pd.DataFrame({
        "src_id": raw["messageid"].astype(str),
        "text_raw": raw["MainText"],
        "category": raw["Message Categories"].fillna("Unknown"),
        "date": pd.to_datetime(raw["timeReceived"], format="%m/%d/%Y, %H:%M:%S", errors="coerce"),
        "label_original": "smishing",
        "source": "smishtank_2024",
        "language": "en",
    })
    return df


def load_exais() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(EXAIS_DIR / "USER *.csv"))):
        user = re.search(r"USER (\d+)", f).group(1)
        for i, line in enumerate(open(f, encoding="utf-8").read().splitlines()):
            p = line.split(",")
            if len(p) < 8 or p[6] not in ("HAM", "SPAM"):
                continue                                   # malformed line (commas in metadata)
            text = ",".join(p[7:]).rstrip(",")             # message itself may contain commas
            rows.append({"src_id": f"u{user}_{i}", "text_raw": text, "occasion": p[1],
                         "date": pd.to_datetime(p[4], format="%d/%m/%Y %H:%M", errors="coerce"),
                         "label_original": p[6].lower(), "user": int(user)})
    df = pd.DataFrame(rows)
    df["source"] = "exais_sms_2015"
    df["language"] = "en"          # African (Nigerian) English, with some Pidgin
    df["category"] = df["label_original"]
    return df


def main():
    cfg = load_config()
    thr = cfg["data"]["near_duplicate_threshold"]
    log = {"smishtank_sha256": sha256(SMISHTANK)}
    st, ex = load_smishtank(), load_exais()
    log["smishtank_raw_rows"], log["exais_parsed_rows"] = len(st), len(ex)
    log["exais_by_occasion_label"] = {"/".join(k): int(v) for k, v in
                                      ex.groupby(["occasion", "label_original"]).size().items()}
    # deployment scenario = messages a user RECEIVES; messages the participant sent are excluded
    ex = ex[ex["occasion"] == "receive"].copy()
    df = pd.concat([st, ex], ignore_index=True)
    df["text"] = df["text_raw"].map(mask_pii)
    df = df[df["text"].str.len() > 0].copy()
    log["after_empty_removed"] = df.groupby("source").size().to_dict()
    df["key"] = df["text"].map(_key)

    # within-source and cross-source exact duplicates / conflicts
    n_lab = df.groupby("key")["label_original"].transform("nunique")
    log["external_conflicting_rows_dropped"] = int((n_lab > 1).sum())
    df = df[n_lab == 1]
    dup = df.duplicated("key")
    log["external_exact_duplicates_dropped"] = df[dup].groupby("source").size().to_dict()
    df = df[~dup].reset_index(drop=True)

    # overlap with the main corpus (all rows, all splits): exact, then near-duplicate
    corpus = pd.read_csv(CORPUS_CSV)
    exact = df["key"].isin(set(corpus["text"].map(_key)))
    r, c, _ = near_duplicate_pairs(df["text"].tolist(), corpus["text"].tolist(), threshold=thr)
    near = np.zeros(len(df), bool)
    near[np.unique(r)] = True
    log["overlap_with_main_corpus_exact"] = df[exact].groupby("source").size().to_dict()
    log["overlap_with_main_corpus_near_dup"] = df[near & ~exact].groupby("source").size().to_dict()
    df[exact | near].drop(columns=["text_raw"]).to_csv(EXTERNAL / "removed_overlap_with_corpus.csv", index=False)
    df = df[~(exact | near)].reset_index(drop=True)

    # near-duplicates WITHIN the external set: keep one representative per family is not required for a test
    # set, but we record the group so that metrics can be checked with one message per group.
    from src.data.grouping import group_ids
    df["group_id"], _ = group_ids(df["text"].tolist(), thr)

    df["label"] = df["label_original"].map({"ham": 0, "smishing": 1})          # spam -> NaN (probe only)
    df["id"] = [f"ext_{s.split('_')[0]}_{i:05d}" for i, s in enumerate(df["source"])]
    df["channel"] = "sms"
    df["is_synthetic"] = 0
    df["split"] = "external"
    df["has_url"] = df["text"].map(has_url).astype(int)
    df["has_phone"] = df["text"].str.contains("<phone>").astype(int)
    df["n_chars"] = df["text"].str.len()
    df["n_tokens"] = df["text"].map(lambda t: len(tokenize(normalize(t))))
    df["year"] = df["date"].dt.year
    cols = ["id", "text", "label", "label_original", "source", "category", "channel", "language",
            "is_synthetic", "group_id", "split", "has_url", "has_phone", "n_chars", "n_tokens", "year", "src_id"]
    df = df[cols]
    df.to_csv(EXTERNAL_CSV, index=False)
    log["final_counts"] = df.groupby(["source", "label_original"]).size().pipe(lambda x: {"/".join(k): int(v) for k, v in x.items()})
    log["final_groups"] = int(df["group_id"].nunique())
    log["smishtank_categories"] = df[df.source == "smishtank_2024"]["category"].value_counts().to_dict()
    log["years"] = {f"{s}/{int(y)}": int(n) for (s, y), n in df.groupby(["source", "year"]).size().items()}
    log["external_sha256"] = sha256(EXTERNAL_CSV)
    (METRICS / "external_build_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
