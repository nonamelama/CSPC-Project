import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier

from src import tabular as ml
from src.tabular import MAGIC_FEATURES, MAGIC_CLASS


def _separable(n=300, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.normal(0, 1, (n, len(MAGIC_FEATURES)))
    h = rng.normal(5, 1, (n, len(MAGIC_FEATURES)))
    df = pd.DataFrame(np.vstack([g, h]), columns=MAGIC_FEATURES)
    df[MAGIC_CLASS] = ["g"] * n + ["h"] * n
    return df


def test_confusion_matrix_known_values():
    tn, fp, fn, tp = confusion_matrix([1, 1, 0, 0, 1], [1, 0, 0, 1, 1], labels=[0, 1]).ravel()
    assert (tp, fp, fn, tn) == (2, 1, 1, 1)


def test_knn_sweep_separable_data_is_accurate():
    out = ml.knn_depth_sweep(_separable())
    assert out[out["model"] == "knn"]["test_acc"].max() > 0.95


def test_tree_depth_one_has_two_leaves():
    Xtr, Xte, ytr, yte = ml._split(_separable())
    t = DecisionTreeClassifier(max_depth=1, random_state=0).fit(Xtr, ytr)
    assert t.get_n_leaves() == 2


def test_final_models_shapes():
    metrics, thr, imp = ml.final_models(_separable())
    assert set(metrics["model"]) == {"knn", "tree"}
    assert len(thr) == 8
    assert len(imp) == 2 * len(MAGIC_FEATURES)
    assert metrics["f1"].between(0, 1).all()
