"""Exploratory data analysis: statistics (JSON) + figures (PNG). Used by notebooks/01_eda.ipynb.

Run:  python -m src.evaluation.eda
Vocabulary / truncation statistics that drive modelling choices are computed on TRAIN only.
"""
import json
import math
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.paths import CORPUS_CSV, EXTERNAL_CSV, FIGURES, METRICS, RAW, ROBUSTNESS_CSV
from src.preprocessing.text import URL_RE, clean_text, normalize, tokenize

COLORS = {"ham": "#4C72B0", "smishing": "#C44E52", "spam": "#DD8452", "legit": "#4C72B0", "phishing": "#C44E52"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def load_all():
    corpus = pd.read_csv(CORPUS_CSV)
    ext = pd.read_csv(EXTERNAL_CSV)
    rob = pd.read_csv(ROBUSTNESS_CSV)
    return corpus, ext, rob


def describe_lengths(s: pd.Series) -> dict:
    q = s.quantile([0.5, 0.75, 0.9, 0.95, 0.99]).to_dict()
    return {"mean": round(float(s.mean()), 2), "std": round(float(s.std()), 2), "min": int(s.min()),
            "median": float(q[0.5]), "p75": float(q[0.75]), "p90": float(q[0.9]), "p95": float(q[0.95]),
            "p99": float(q[0.99]), "max": int(s.max())}


def distinctive_tokens(texts_pos, texts_neg, k=15, alpha=1.0, min_count=5):
    """Log-odds ratio with additive smoothing: tokens most associated with each class."""
    cp, cn = Counter(), Counter()
    for t in texts_pos:
        cp.update(tokenize(normalize(t)))
    for t in texts_neg:
        cn.update(tokenize(normalize(t)))
    vocab = [w for w in set(cp) | set(cn) if cp[w] + cn[w] >= min_count]
    npos, nneg, V = sum(cp.values()), sum(cn.values()), len(vocab)
    lor = {w: math.log((cp[w] + alpha) / (npos + alpha * V)) - math.log((cn[w] + alpha) / (nneg + alpha * V))
           for w in vocab}
    top = sorted(lor.items(), key=lambda kv: -kv[1])
    return ([(w, round(v, 2), cp[w], cn[w]) for w, v in top[:k]],
            [(w, round(v, 2), cp[w], cn[w]) for w, v in top[::-1][:k]])


def top_ngrams(texts, n=2, k=15):
    c = Counter()
    for t in texts:
        toks = [w for w in tokenize(normalize(t)) if re.match(r"^[\w<>']+$", w)]
        c.update(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))
    return c.most_common(k)


def tld(url: str):
    m = re.search(r"\.([a-z]{2,})(?:[/:?]|$)", url.lower().rstrip(".,)"))
    return m.group(1) if m else "?"


def main():
    corpus, ext, rob = load_all()
    raw = pd.read_csv(RAW / "mendeley_smishing" / "Mendeley_Dataset_5971.csv")
    out = {}
    binary = corpus[corpus.label.notna()]
    train = binary[binary.split == "train"]

    # ---------------- sizes and classes
    out["n_messages_corpus"] = len(corpus)
    out["class_counts_corpus"] = corpus.label_original.value_counts().to_dict()
    out["class_share_corpus"] = corpus.label_original.value_counts(normalize=True).round(4).to_dict()
    out["binary_task"] = {"n": len(binary), "phishing": int(binary.label.sum()),
                          "phishing_share": round(float(binary.label.mean()), 4),
                          "imbalance_ratio_legit_per_phishing": round(float((1 - binary.label.mean()) / binary.label.mean()), 2)}
    out["split_counts"] = {f"{s}/{l}": int(n) for (s, l), n in corpus.groupby(["split", "label_original"]).size().items()}
    out["origin_counts"] = {f"{o}/{l}": int(n) for (o, l), n in corpus.groupby(["origin", "label_original"]).size().items()}
    out["missing_values_raw"] = raw.isna().sum().to_dict()
    all_sets = pd.concat([corpus.assign(set="main corpus"), ext.assign(set="external test"),
                          rob.assign(set="robustness (synthetic)")], ignore_index=True)
    out["by_source"] = {f"{s}/{l}": int(n) for (s, l), n in all_sets.groupby(["source", "label_original"]).size().items()}
    out["by_channel"] = all_sets.channel.value_counts().to_dict()
    out["by_language"] = all_sets.language.value_counts().to_dict()
    out["real_vs_synthetic"] = all_sets.is_synthetic.map({0: "real", 1: "synthetic"}).value_counts().to_dict()

    # ---------------- lengths
    out["chars_by_class"] = {l: describe_lengths(g.n_chars) for l, g in corpus.groupby("label_original")}
    out["tokens_by_class"] = {l: describe_lengths(g.n_tokens) for l, g in corpus.groupby("label_original")}
    out["tokens_train_binary"] = describe_lengths(train.n_tokens)
    out["truncation_rate_train"] = {L: round(float((train.n_tokens > L).mean()), 4) for L in (16, 24, 32, 48, 64, 80, 96, 128)}
    out["truncation_rate_train_phishing"] = {L: round(float((train[train.label == 1].n_tokens > L).mean()), 4)
                                             for L in (16, 24, 32, 48, 64, 80, 96, 128)}

    # ---------------- vocabulary (TRAIN only) and OOV on validation / external
    tr_counts = Counter(w for t in train.text for w in tokenize(normalize(t)))
    out["vocab_train_all_types"] = len(tr_counts)
    out["vocab_train_tokens_total"] = int(sum(tr_counts.values()))
    val = binary[binary.split == "val"]
    ext_bin = ext[ext.label.notna()]
    oov = {}
    for mf in (1, 2, 3, 5):
        vocab = {w for w, c in tr_counts.items() if c >= mf}
        def rate(texts):
            toks = [w for t in texts for w in tokenize(normalize(t))]
            return round(sum(w not in vocab for w in toks) / max(1, len(toks)), 4)
        oov[mf] = {"vocab_size": len(vocab), "oov_val": rate(val.text), "oov_external_smishtank":
                   rate(ext_bin[ext_bin.label == 1].text), "oov_external_exais_ham": rate(ext_bin[ext_bin.label == 0].text)}
    out["oov_by_min_freq"] = oov

    # ---------------- frequent / distinctive words and n-grams (train)
    pos, neg = train[train.label == 1].text, train[train.label == 0].text
    out["top_unigrams_phishing"] = top_ngrams(pos, 1)
    out["top_unigrams_legit"] = top_ngrams(neg, 1)
    out["top_bigrams_phishing"] = top_ngrams(pos, 2)
    out["top_bigrams_legit"] = top_ngrams(neg, 2)
    out["top_trigrams_phishing"] = top_ngrams(pos, 3, 10)
    dpos, dneg = distinctive_tokens(pos, neg)
    out["distinctive_phishing"], out["distinctive_legit"] = dpos, dneg

    # ---------------- URLs / phones / artefacts (shortcut audit)
    def url_list(t):
        return URL_RE.findall(clean_text(t))
    corpus["n_urls"] = corpus.text.map(lambda t: len(url_list(t)))
    ext["n_urls"] = ext.text.map(lambda t: len(url_list(t)))
    out["url_rate_by_class"] = corpus.groupby("label_original").has_url.mean().round(4).to_dict()
    out["phone_rate_by_class"] = corpus.groupby("label_original").has_phone.mean().round(4).to_dict()
    out["url_rate_external"] = ext.groupby(["source", "label_original"]).has_url.mean().round(4).pipe(
        lambda s: {"/".join(k): v for k, v in s.items()})
    out["phone_rate_external"] = ext.groupby(["source", "label_original"]).has_phone.mean().round(4).pipe(
        lambda s: {"/".join(k): v for k, v in s.items()})
    out["urls_per_message_by_class"] = {l: g.n_urls.value_counts().sort_index().to_dict()
                                        for l, g in corpus.groupby("label_original")}
    tlds = Counter(tld(u) for t in corpus[corpus.label_original == "smishing"].text for u in url_list(t))
    out["top_tlds_corpus_smishing"] = tlds.most_common(10)
    tlds_ext = Counter(tld(u) for t in ext[ext.label == 1].text for u in url_list(t))
    out["top_tlds_smishtank"] = tlds_ext.most_common(10)
    raw["lab"] = raw.LABEL.str.lower()
    art = pd.DataFrame({
        "leading_whitespace": raw.TEXT.str.match(r"^\s"), "U+FFFD": raw.TEXT.str.contains("\ufffd"),
        "pound_sign": raw.TEXT.str.contains("£"), "uppercase_ratio>0.3": raw.TEXT.map(
            lambda s: sum(c.isupper() for c in s) / max(1, sum(c.isalpha() for c in s)) > 0.3),
        "ends_with_ellipsis": raw.TEXT.str.rstrip().str.endswith("..."), "lab": raw.lab})
    out["raw_artefacts_by_label"] = art.groupby("lab").mean().round(4).to_dict()
    out["duplicates"] = json.loads((METRICS / "data_build_log.json").read_text())
    out["duplicates"] = {k: out["duplicates"][k] for k in ("conflicting_rows_dropped", "conflict_label_pairs",
                                                            "exact_duplicates_dropped", "exact_duplicates_dropped_by_label",
                                                            "groups_with_more_than_one_message",
                                                            "messages_in_multi_message_groups", "largest_group_size")}
    out["external_tokens_by_source"] = {f"{s}/{l}": describe_lengths(g.n_tokens)
                                        for (s, l), g in ext.groupby(["source", "label_original"])}
    (METRICS / "eda_summary.json").write_text(json.dumps(out, indent=2, default=str))
    make_figures(corpus, ext, rob, train, out)
    return out


def make_figures(corpus, ext, rob, train, out):
    # 1. class distribution per split
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ct = pd.crosstab(corpus.split, corpus.label_original).loc[["train", "val", "test"]]
    ct.plot.bar(ax=ax[0], color=[COLORS[c] for c in ct.columns], rot=0)
    ax[0].set_title("Main corpus: messages per split and original label"); ax[0].set_xlabel("")
    for c in ax[0].containers:
        ax[0].bar_label(c, fontsize=8)
    allsets = pd.concat([corpus, ext, rob])
    allsets["class"] = allsets["label"].map({0: "legit", 1: "phishing"}).fillna("spam (excluded)")
    src = allsets.groupby(["source", "class"]).size().unstack(fill_value=0)
    src.plot.barh(ax=ax[1], stacked=True, color=[COLORS.get(c.split()[0], "#999") for c in src.columns])
    ax[1].set_title("All sets: messages per source and binary class"); ax[1].set_ylabel("")
    ax[1].text(0.99, 0.02, "synthetic: legacy_synthetic_lab04, hard_cases_handwritten", transform=ax[1].transAxes,
               ha="right", fontsize=7, color="#555")
    fig.tight_layout(); fig.savefig(FIGURES / "eda_class_source_distribution.png"); plt.close(fig)

    # 2. length distributions
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for l, g in corpus.groupby("label_original"):
        ax[0].hist(g.n_chars.clip(upper=400), bins=40, alpha=0.55, density=True, label=l, color=COLORS[l])
        ax[1].hist(g.n_tokens.clip(upper=100), bins=40, alpha=0.55, density=True, label=l, color=COLORS[l])
    ax[0].set_title("Characters per message (clipped at 400)"); ax[1].set_title("Tokens per message (clipped at 100)")
    for a in ax:
        a.legend(); a.set_ylabel("density")
    fig.tight_layout(); fig.savefig(FIGURES / "eda_length_distributions.png"); plt.close(fig)

    # 3. truncation rate vs max_len (train)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    Ls = sorted(out["truncation_rate_train"])
    ax.plot(Ls, [out["truncation_rate_train"][L] * 100 for L in Ls], "o-", label="all train messages")
    ax.plot(Ls, [out["truncation_rate_train_phishing"][L] * 100 for L in Ls], "s--", color=COLORS["smishing"],
            label="train phishing")
    ax.set_xlabel("max sequence length (tokens)"); ax.set_ylabel("% messages truncated")
    ax.set_title("Truncation rate vs sequence length (train)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGURES / "eda_truncation_rate.png"); plt.close(fig)

    # 4. distinctive tokens
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, data, title, col in ((ax[0], out["distinctive_phishing"], "Most phishing-associated tokens (train)", COLORS["smishing"]),
                                (ax[1], out["distinctive_legit"], "Most legit-associated tokens (train)", COLORS["ham"])):
        w = [d[0] for d in data][::-1]; v = [abs(d[1]) for d in data][::-1]
        a.barh(w, v, color=col); a.set_title(title); a.set_xlabel("|smoothed log-odds ratio|")
    fig.tight_layout(); fig.savefig(FIGURES / "eda_distinctive_tokens.png"); plt.close(fig)

    # 5. shortcut audit: URL / phone rates, corpus vs external (domain shift)
    rows = []
    for name, d in (("corpus ham", corpus[corpus.label_original == "ham"]),
                    ("corpus smishing", corpus[corpus.label_original == "smishing"]),
                    ("corpus spam", corpus[corpus.label_original == "spam"]),
                    ("ExAIS ham (ext.)", ext[(ext.source == "exais_sms_2015") & (ext.label_original == "ham")]),
                    ("SmishTank (ext.)", ext[ext.source == "smishtank_2024"])):
        rows.append({"set": name, "has URL": d.has_url.mean() * 100, "has phone": d.has_phone.mean() * 100,
                     "median tokens": d.n_tokens.median()})
    r = pd.DataFrame(rows).set_index("set")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    r[["has URL", "has phone"]].plot.barh(ax=ax[0], color=["#8172B3", "#937860"])
    ax[0].set_xlabel("% of messages"); ax[0].set_title("URL / phone presence: main corpus vs external")
    r["median tokens"].plot.barh(ax=ax[1], color="#64B5CD"); ax[1].set_title("Median tokens per message")
    for a in ax:
        a.set_ylabel(""); a.invert_yaxis()
    fig.tight_layout(); fig.savefig(FIGURES / "eda_domain_shift.png"); plt.close(fig)

    # 6. OOV vs min_freq
    fig, ax = plt.subplots(figsize=(6, 3.4))
    mfs = sorted(out["oov_by_min_freq"], key=int)
    for key, lab in (("oov_val", "validation"), ("oov_external_smishtank", "SmishTank (ext.)"),
                     ("oov_external_exais_ham", "ExAIS ham (ext.)")):
        ax.plot([out["oov_by_min_freq"][m]["vocab_size"] for m in mfs],
                [out["oov_by_min_freq"][m][key] * 100 for m in mfs], "o-", label=lab)
    for m in mfs:
        ax.annotate(f"min_freq={m}", (out["oov_by_min_freq"][m]["vocab_size"], out["oov_by_min_freq"][m]["oov_val"] * 100),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("vocabulary size (train)"); ax.set_ylabel("% OOV tokens"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("Out-of-vocabulary rate vs vocabulary size")
    fig.tight_layout(); fig.savefig(FIGURES / "eda_oov_vocab.png"); plt.close(fig)


if __name__ == "__main__":
    o = main()
    for k in ("binary_task", "tokens_train_binary", "truncation_rate_train", "truncation_rate_train_phishing",
              "oov_by_min_freq", "url_rate_by_class", "phone_rate_by_class", "url_rate_external", "phone_rate_external",
              "distinctive_phishing", "distinctive_legit", "raw_artefacts_by_label", "top_tlds_corpus_smishing",
              "top_tlds_smishtank", "external_tokens_by_source"):
        print(k, json.dumps(o[k], default=str))
