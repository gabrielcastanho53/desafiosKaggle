"""As técnicas comparadas. Cada construtor devolve um Pipeline completo
(pré-processamento + modelo), para que TUDO seja ajustado só no treino."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from . import config as cfg
from .dados import CAT_NATIVAS, pre_arvore, pre_linear


class RegraPorIUCR(ClassifierMixin, BaseEstimator):
    """Baseline 2: para cada código de crime (IUCR), responde a classe mais
    comum no treino. Sem modelo nenhum; serve de régua para saber quanto as
    técnicas acrescentam além do tipo de crime."""

    def __init__(self, coluna: str = "iucr"):
        self.coluna = coluna

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.global_ = float(y.mean())
        g = X[[self.coluna]].assign(_y=y).groupby(self.coluna)["_y"]
        self.taxa_ = g.mean().to_dict()
        return self

    def predict_proba(self, X):
        p = X[self.coluna].map(self.taxa_).astype(float).fillna(self.global_).to_numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def baseline_majoritaria() -> Pipeline:
    return Pipeline([("modelo", DummyClassifier(strategy="most_frequent"))])


def baseline_iucr() -> Pipeline:
    return Pipeline([("modelo", RegraPorIUCR())])


def regressao_logistica(memory=None, interacoes=True, **hp) -> Pipeline:
    base = dict(C=1.0, solver="lbfgs", max_iter=400, class_weight=None)
    base.update(hp)
    return Pipeline([("pre", pre_linear(interacoes=interacoes)),
                     ("modelo", LogisticRegression(**base))],
                    memory=memory)


def rede_neural(memory=None, interacoes=True, **hp) -> Pipeline:
    base = dict(hidden_layer_sizes=(128, 64), activation="relu", solver="adam",
                alpha=1e-4, batch_size=1024, learning_rate_init=1e-3, max_iter=40,
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=4,
                random_state=cfg.SEED)
    base.update(hp)
    if isinstance(base["hidden_layer_sizes"], list):
        base["hidden_layer_sizes"] = tuple(base["hidden_layer_sizes"])
    return Pipeline([("pre", pre_linear(interacoes=interacoes)),
                     ("modelo", MLPClassifier(**base))],
                    memory=memory)


def floresta_aleatoria(memory=None, **hp) -> Pipeline:
    base = dict(n_estimators=300, criterion="gini", max_features="sqrt",
                min_samples_leaf=5, max_depth=None, bootstrap=True,
                n_jobs=cfg.N_JOBS, random_state=cfg.SEED)
    base.update(hp)
    return Pipeline([("pre", pre_arvore()), ("modelo", RandomForestClassifier(**base))],
                    memory=memory)


def gradient_boosting(memory=None, **hp) -> Pipeline:
    base = dict(learning_rate=0.1, max_iter=600, max_leaf_nodes=31, min_samples_leaf=20,
                l2_regularization=0.0, categorical_features=list(range(len(CAT_NATIVAS))),
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                random_state=cfg.SEED)
    base.update(hp)
    return Pipeline([("pre", pre_arvore()),
                     ("modelo", HistGradientBoostingClassifier(**base))], memory=memory)


CONSTRUTORES = {
    "baseline": baseline_majoritaria,
    "regra_iucr": baseline_iucr,
    "logistica": regressao_logistica,
    "mlp": rede_neural,
    "floresta": floresta_aleatoria,
    "boosting": gradient_boosting,
}

NOMES = {
    "baseline": "Baseline: classe majoritária",
    "regra_iucr": "Baseline 2: regra por IUCR",
    "logistica": "Regressão logística",
    "mlp": "Rede neural (MLP)",
    "floresta": "Floresta aleatória",
    "boosting": "Gradient boosting",
    "stacking": "Stacking",
}
