"""02 — Ajuste de hiperparâmetros.

Usa SOMENTE a parte de ajuste (20% do train.csv, estratificada, semente 42),
com validação cruzada estratificada de 3 dobras. A parte de comparação (80%)
e o ranking público do Kaggle não participam da escolha.

Saídas: resultados/ajuste_<técnica>.csv (todas as configurações testadas) e
        resultados/hiperparametros.json (a melhor de cada técnica).
Executar:  python 02_ajuste_hiperparametros.py [logistica,mlp,floresta,boosting]
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src import config as cfg
from src import dados, modelos

X, y = dados.carregar_treino()
idx_aj, _ = dados.dividir_protocolo(y)
Xa, ya = X.iloc[idx_aj].reset_index(drop=True), y[idx_aj]
folds = dados.folds_ajuste(ya)
print(f"parte de ajuste: {len(ya)} linhas, taxa de prisão {ya.mean():.4f}")
memoria = Memory(cfg.CACHE / "joblib", verbose=0)

ESPACOS = {
    # busca em grade: 4 x 2 x 2 = 16 configurações
    "logistica": dict(
        busca="grade",
        construtor=lambda: modelos.regressao_logistica(memory=memoria),
        espaco={"modelo__C": [0.01, 0.1, 1.0, 10.0],
                "modelo__class_weight": [None, "balanced"],
                "pre": [dados.pre_linear(interacoes=False), dados.pre_linear(interacoes=True)]},
        n_jobs=3),
    "mlp": dict(
        busca="aleatoria", n_iter=12,
        construtor=lambda: modelos.rede_neural(memory=memoria),
        espaco={"modelo__hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128), (256, 128, 64)],
                "modelo__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
                "modelo__learning_rate_init": [3e-4, 1e-3, 3e-3],
                "modelo__batch_size": [256, 1024, 4096]},
        n_jobs=3),
    "floresta": dict(
        busca="aleatoria", n_iter=12,
        construtor=lambda: modelos.floresta_aleatoria(memory=memoria, n_estimators=150),
        espaco={"modelo__max_features": ["sqrt", 0.3, 0.5, 0.8],
                "modelo__min_samples_leaf": [3, 5, 10, 30],  # >= 3: limite de memória (16 GB)
                "modelo__max_depth": [None, 16, 24]},
        n_jobs=1),
    "boosting": dict(
        busca="aleatoria", n_iter=20,
        construtor=lambda: modelos.gradient_boosting(memory=memoria),
        espaco={"modelo__learning_rate": [0.03, 0.05, 0.1, 0.2],
                "modelo__max_leaf_nodes": [15, 31, 63, 127, 255],
                "modelo__min_samples_leaf": [20, 50, 100, 300],
                "modelo__l2_regularization": [0.0, 0.1, 1.0, 10.0],
                "modelo__max_features": [1.0, 0.7, 0.4]},
        n_jobs=1),
}


def descrever(valor):
    """Converte objetos (ex.: o pré-processador) em texto legível."""
    if hasattr(valor, "transformers"):
        nomes = [t[0] for t in valor.transformers]
        return "com interações (média do alvo)" if "alvo" in nomes else "sem interações"
    return valor


caminho_hp = cfg.RESULTADOS / "hiperparametros.json"
melhores = json.loads(caminho_hp.read_text()) if caminho_hp.exists() else {}
pedidas = sys.argv[1].split(",") if len(sys.argv) > 1 else list(ESPACOS)

for nome in pedidas:
    e = ESPACOS[nome]
    if e["busca"] == "grade":
        busca = GridSearchCV(e["construtor"](), e["espaco"], scoring="accuracy", cv=folds,
                             refit=False, return_train_score=True, n_jobs=e["n_jobs"])
    else:
        busca = RandomizedSearchCV(e["construtor"](), e["espaco"], n_iter=e["n_iter"],
                                   scoring="accuracy", cv=folds, refit=False,
                                   return_train_score=True, n_jobs=e["n_jobs"],
                                   random_state=cfg.SEED)
    t0 = time.perf_counter()
    busca.fit(Xa, ya)
    duracao = time.perf_counter() - t0

    res = pd.DataFrame(busca.cv_results_)
    res["params"] = res["params"].apply(lambda d: {k: descrever(v) for k, v in d.items()})
    cols = ["params", "mean_train_score", "mean_test_score", "std_test_score",
            "mean_fit_time", "rank_test_score"]
    res[cols].sort_values("rank_test_score").to_csv(cfg.RESULTADOS / f"ajuste_{nome}.csv",
                                                    index=False)
    melhor = res.loc[res["rank_test_score"].idxmin()]
    params = {k.replace("modelo__", ""): v for k, v in busca.best_params_.items()}
    if "pre" in params:
        params["interacoes"] = "alvo" in [t[0] for t in params.pop("pre").transformers]
    for k, v in list(params.items()):
        if isinstance(v, tuple):
            params[k] = list(v)
        elif isinstance(v, np.generic):
            params[k] = v.item()
    melhores[nome] = {
        "params": params,
        "acuracia_ajuste_media": float(melhor["mean_test_score"]),
        "acuracia_ajuste_dp": float(melhor["std_test_score"]),
        "acuracia_ajuste_treino": float(melhor["mean_train_score"]),
        "n_configuracoes": int(len(res)),
        "tempo_busca_s": duracao,
    }
    print(f"[{nome}] melhor={melhor['mean_test_score']:.5f} ± {melhor['std_test_score']:.5f} "
          f"params={params}  ({len(res)} configs, {duracao:.0f}s)", flush=True)
    caminho_hp.write_text(json.dumps(melhores, indent=1, ensure_ascii=False))
