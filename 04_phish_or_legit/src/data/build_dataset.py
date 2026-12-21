"""Build the canonical main corpus from the Mendeley SMS Phishing Dataset (raw -> interim -> processed).

Run:  python -m src.data.build_dataset

Every transformation is counted and written to reports/metrics/data_build_log.json.
Binary task: ham -> 0 (Legit), smishing -> 1 (Phishing). Spam rows are KEPT in the file (label empty,
label_original = 'spam') but excluded from training and evaluation of the binary task: spam is not phishing.
"""
import json
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.fetch import sha256
from src.data.grouping import group_ids
from src.paths import CORPUS_CSV, DATA, INTERIM, METRICS, RAW, load_config
from src.preprocessing.text import clean_text, has_phone, has_url, mask_pii, normalize, tokenize

RAW_MENDELEY = RAW / "mendeley_smishing" / "Mendeley_Dataset_5971.csv"
UCI_TSV = DATA / "sms_spam_collection.tsv"          # legacy file, used only to flag provenance


def _key(text: str) -> str:
    """Exact-duplicate key: normalised text with letters/digits only (case, spacing, punctuation ignored)."""
    return re.sub(r"[^a-z0-9<>]+", " ", normalize(text)).strip()


def load_mendeley() -> pd.DataFrame:
    df = pd.read_csv(RAW_MENDELEY, encoding="utf-8")
    df = df.rename(columns={"LABEL": "label_raw", "TEXT": "text_raw"})
    df["row_raw"] = np.arange(len(df))
    df["label_original"] = df["label_raw"].str.strip().str.lower()      # 'Smishing'/'smishing', 'Spam'/'spam'
    return df


def assign_splits(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Group-aware, stratified 70/15/15 split built from 20 StratifiedGroupKFold folds (14/3/3)."""
    d = cfg["data"]
    sgkf = StratifiedGroupKFold(n_splits=d["split_folds"], shuffle=True, random_state=cfg["seed"])
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["label_original"], groups=df["group_id"])):
        fold[idx] = k
    names = (["train"] * d["train_folds"] + ["val"] * d["val_folds"] + ["test"] * d["test_folds"])
    return pd.Series([names[f] for f in fold], index=df.index)


def main():
    cfg = load_config()
    log = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "raw_file": str(RAW_MENDELEY.relative_to(DATA.parent)), "raw_sha256": sha256(RAW_MENDELEY)}
    df = load_mendeley()
    log["raw_rows"] = len(df)
    log["raw_label_counts"] = df["label_raw"].value_counts().to_dict()
    log["label_case_variants_merged"] = int((df["label_raw"] != df["label_raw"].str.lower()).sum())

    # ---- 1. data-level cleaning + anonymisation (same functions for every source)
    df["text"] = df["text_raw"].map(mask_pii)
    log["rows_changed_by_cleaning"] = int((df["text"] != df["text_raw"].astype(str)).sum())
    log["leading_tab_or_space_removed"] = int(df["text_raw"].astype(str).str.match(r"^\s").sum())
    log["rows_with_U+FFFD_replaced"] = int(df["text_raw"].astype(str).str.contains("\ufffd").sum())
    log["rows_with_phone_masked"] = int(df["text"].str.contains("<phone>").sum())
    log["rows_with_email_masked"] = int(df["text"].str.contains("<email>").sum())
    log["rows_with_secret_masked"] = int(df["text"].str.contains("<secret>").sum())
    log["missing_text"] = int(df["text_raw"].isna().sum())
    empty = df["text"].str.len() == 0
    log["empty_after_cleaning_dropped"] = int(empty.sum())
    df = df[~empty].copy()

    # ---- 2. provenance: which rows also exist in the UCI SMS Spam Collection (2011)?
    uci = pd.read_csv(UCI_TSV, sep="\t", header=None, names=["uci_label", "t"])
    uci_map = dict(zip(uci["t"].map(_key), uci["uci_label"]))
    df["key"] = df["text"].map(_key)
    df["uci_overlap"] = df["key"].map(uci_map).notna()
    df["uci_label"] = df["key"].map(uci_map)
    log["uci_overlap_by_label"] = pd.crosstab(df["label_original"], df["uci_label"].fillna("none")).to_dict()
    df.drop(columns=["text_raw"]).to_csv(INTERIM / "mendeley_clean.csv", index=False)

    # ---- 3. exact-duplicate conflicts: same normalised text, different labels -> drop the whole group
    n_lab = df.groupby("key")["label_original"].transform("nunique")
    conflicts = df[n_lab > 1]
    log["conflicting_texts"] = int(conflicts["key"].nunique())
    log["conflicting_rows_dropped"] = len(conflicts)
    log["conflict_label_pairs"] = (conflicts.groupby("key")["label_original"]
                                   .apply(lambda s: "+".join(sorted(set(s)))).value_counts().to_dict())
    conflicts.drop(columns=["text_raw"]).to_csv(INTERIM / "label_conflicts.csv", index=False)
    df = df[n_lab == 1]

    # ---- 4. exact duplicates with the same label -> keep the first occurrence
    dup = df.duplicated("key", keep="first")
    log["exact_duplicates_dropped"] = int(dup.sum())
    log["exact_duplicates_dropped_by_label"] = df[dup]["label_original"].value_counts().to_dict()
    df = df[~dup].copy()

    # ---- 5. near-duplicate / template groups (label-free)
    df = df.reset_index(drop=True)
    df["group_id"], n_pairs = group_ids(df["text"].tolist(), cfg["data"]["near_duplicate_threshold"])
    sizes = df.groupby("group_id").size()
    log["near_duplicate_pairs"] = int(n_pairs)
    log["groups"] = int(df["group_id"].nunique())
    log["groups_with_more_than_one_message"] = int((sizes > 1).sum())
    log["messages_in_multi_message_groups"] = int(sizes[sizes > 1].sum())
    log["largest_group_size"] = int(sizes.max())
    mixed = df.groupby("group_id")["label_original"].nunique()
    log["groups_with_mixed_original_labels"] = int((mixed > 1).sum())
    log["mixed_groups_label_sets"] = (df[df["group_id"].isin(mixed[mixed > 1].index)].groupby("group_id")
                                      ["label_original"].apply(lambda s: "+".join(sorted(set(s))))
                                      .value_counts().to_dict())

    # ---- 6. canonical schema + split
    df["split"] = assign_splits(df, cfg)
    df["label"] = df["label_original"].map({"ham": 0, "smishing": 1})        # spam -> NaN (excluded)
    df["id"] = [f"mdl_{r:05d}" for r in df["row_raw"]]
    df["source"] = "mendeley_smishing_2022"
    df["origin"] = np.where(df["uci_overlap"], "uci_sms_spam_2011", "mendeley_other")
    df["channel"] = "sms"
    df["language"] = "en"
    df["is_synthetic"] = 0
    df["has_url"] = df["text"].map(has_url).astype(int)
    df["has_phone"] = df["text"].str.contains("<phone>").astype(int)
    df["n_chars"] = df["text"].str.len()
    df["n_tokens"] = df["text"].map(lambda t: len(tokenize(normalize(t))))
    cols = ["id", "text", "label", "label_original", "source", "origin", "channel", "language",
            "is_synthetic", "group_id", "split", "has_url", "has_phone", "n_chars", "n_tokens", "row_raw"]
    df = df[cols]
    df.to_csv(CORPUS_CSV, index=False)
    df[["id", "group_id", "split"]].to_csv(CORPUS_CSV.with_name("splits.csv"), index=False)

    # ---- 7. leakage assertions
    g = df.groupby("group_id")["split"].nunique()
    assert (g == 1).all(), "a near-duplicate group spans several partitions"
    keys = df.assign(k=df["text"].map(_key)).groupby("k")["split"].nunique()
    assert (keys == 1).all(), "an identical normalised text spans several partitions"
    log["final_rows"] = len(df)
    log["final_counts"] = pd.crosstab(df["split"], df["label_original"]).to_dict()
    binary = df[df["label"].notna()]
    log["binary_task_counts"] = {s: {"n": int((binary.split == s).sum()),
                                     "phishing": int(binary[binary.split == s].label.sum()),
                                     "phishing_rate": round(float(binary[binary.split == s].label.mean()), 4)}
                                 for s in ("train", "val", "test")}
    log["corpus_sha256"] = sha256(CORPUS_CSV)
    (METRICS / "data_build_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps({k: log[k] for k in ("raw_rows", "conflicting_rows_dropped", "exact_duplicates_dropped",
                                           "groups", "messages_in_multi_message_groups", "final_rows",
                                           "binary_task_counts")}, indent=2))


if __name__ == "__main__":
    main()
