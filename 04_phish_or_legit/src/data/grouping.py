"""Near-duplicate / template grouping (label-free, so it may be computed on the whole corpus).

Two messages belong to the same group when the cosine similarity of their character n-gram TF-IDF vectors
(computed on a 'skeleton': normalised text, URLs/phones/numbers masked) is >= threshold. Groups are the
connected components of that similarity graph (single linkage), which also merges template families such as
"You have won a £900 prize, call <phone>" / "You have won a £1000 prize, call <phone>".
"""
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing.text import normalize


def skeleton(text: str) -> str:
    return normalize(text)


def near_duplicate_pairs(texts_a, texts_b=None, threshold=0.9, chunk=1000):
    """Return (i, j, sim) with sim >= threshold between texts_a[i] and texts_b[j] (or within texts_a)."""
    same = texts_b is None
    sk_a = [skeleton(t) for t in texts_a]
    sk_b = sk_a if same else [skeleton(t) for t in texts_b]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    vec.fit(sk_a + ([] if same else sk_b))
    A, B = vec.transform(sk_a), vec.transform(sk_b)
    rows, cols, sims = [], [], []
    for start in range(0, A.shape[0], chunk):
        S = (A[start:start + chunk] @ B.T).tocoo()
        m = S.data >= threshold
        r, c, d = S.row[m] + start, S.col[m], S.data[m]
        if same:
            keep = r < c
            r, c, d = r[keep], c[keep], d[keep]
        rows.append(r); cols.append(c); sims.append(d)
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(sims)


def group_ids(texts, threshold=0.9):
    """Connected components of the near-duplicate graph -> integer group id per text."""
    n = len(texts)
    r, c, _ = near_duplicate_pairs(texts, threshold=threshold)
    graph = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels, len(r)
