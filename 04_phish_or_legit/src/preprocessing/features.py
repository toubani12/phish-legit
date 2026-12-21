"""Branch A: TF-IDF features (Logistic Regression and MLP).

The vectoriser is ALWAYS fitted on the training partition only (inside a Pipeline or explicitly), so the
vocabulary and the idf weights never see validation / test / external messages.
"""
from functools import partial

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from src.preprocessing.text import DEFAULT_NORM, normalize, tokenize

FEATURE_SETS = ("word12", "char25", "word12+char25")


def make_preprocessor(norm: dict | None = None):
    """Picklable normaliser (functools.partial of a module-level function)."""
    return partial(normalize, **(norm or DEFAULT_NORM))


def make_tfidf(kind: str = "word12", norm: dict | None = None, min_df: int = 2):
    pre = make_preprocessor(norm)
    word = TfidfVectorizer(preprocessor=pre, tokenizer=tokenize, token_pattern=None, lowercase=False,
                           ngram_range=(1, 2), min_df=min_df, sublinear_tf=True, dtype=np.float64)
    char = TfidfVectorizer(preprocessor=pre, analyzer="char_wb", ngram_range=(2, 5), lowercase=False,
                           min_df=min_df, sublinear_tf=True, dtype=np.float64)
    if kind == "word12":
        return word
    if kind == "char25":
        return char
    if kind == "word12+char25":
        return FeatureUnion([("word", word), ("char", char)])
    raise ValueError(kind)


def feature_names(vec):
    if isinstance(vec, FeatureUnion):
        return [f"{n}:{f}" for n, v in vec.transformer_list for f in v.get_feature_names_out()]
    return list(vec.get_feature_names_out())
