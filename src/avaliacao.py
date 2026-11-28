"""Protocolo único de avaliação: mesmas dobras e mesmas métricas para todos."""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from . import config as cfg


def metricas(y: np.ndarray, p: np.ndarray, limiar: float = 0.5) -> dict:
    """Métrica oficial (acurácia) e complementares, a partir de P(prisão)."""
    pred = (p > limiar).astype(int)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0)
    return {
        "acuracia": float(accuracy_score(y, pred)),
        "acuracia_balanceada": float(balanced_accuracy_score(y, pred)),
        "auc_roc": float(roc_auc_score(y, p)),
        "auc_pr": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        "precisao_0": float(prec[0]), "revocacao_0": float(rec[0]), "f1_0": float(f1[0]),
        "precisao_1": float(prec[1]), "revocacao_1": float(rec[1]), "f1_1": float(f1[1]),
        "suporte_0": int(sup[0]), "suporte_1": int(sup[1]),
        "matriz_confusao": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "taxa_prevista_1": float(pred.mean()),
    }


def avaliar_cv(nome, construtor, X, y, folds, verbose=True) -> dict:
    """Validação cruzada. Para cada dobra ajusta o Pipeline inteiro só no treino.

    Devolve métricas por dobra (treino e validação), tempos e guarda em cache a
    probabilidade fora da amostra (OOF) de cada linha.
    """
    oof = np.full(len(y), np.nan, dtype=np.float32)
    linhas = []
    for k, (itr, iva) in enumerate(folds):
        Xtr, Xva = X.iloc[itr], X.iloc[iva]
        modelo = construtor()
        t0 = time.perf_counter()
        modelo.fit(Xtr, y[itr])
        t_treino = time.perf_counter() - t0

        t0 = time.perf_counter()
        p_va = modelo.predict_proba(Xva)[:, 1]
        t_pred = time.perf_counter() - t0
        p_tr = modelo.predict_proba(Xtr)[:, 1]
        oof[iva] = p_va

        m_tr, m_va = metricas(y[itr], p_tr), metricas(y[iva], p_va)
        extra = {}
        est = modelo.named_steps["modelo"]
        for atrib in ("n_iter_",):
            if hasattr(est, atrib):
                extra[atrib] = int(np.max(getattr(est, atrib)))
        linhas.append({"fold": k, "treino": m_tr, "validacao": m_va,
                       "tempo_treino_s": t_treino, "tempo_predicao_s": t_pred, **extra})
        if verbose:
            print(f"[{nome}] dobra {k + 1}/{len(folds)}: treino={m_tr['acuracia']:.5f} "
                  f"val={m_va['acuracia']:.5f} auc={m_va['auc_roc']:.4f} "
                  f"tempo={t_treino:.1f}s {extra}", flush=True)

    ac_tr = np.array([l["treino"]["acuracia"] for l in linhas])
    ac_va = np.array([l["validacao"]["acuracia"] for l in linhas])
    tempo = np.array([l["tempo_treino_s"] for l in linhas])
    resumo = {
        "tecnica": nome,
        "n_folds": len(folds),
        "acuracia_treino_media": float(ac_tr.mean()),
        "acuracia_treino_dp": float(ac_tr.std(ddof=1)),
        "acuracia_val_media": float(ac_va.mean()),
        "acuracia_val_dp": float(ac_va.std(ddof=1)),
        "tempo_treino_medio_s": float(tempo.mean()),
        "tempo_predicao_medio_s": float(np.mean([l["tempo_predicao_s"] for l in linhas])),
        "oof": metricas(y, oof),
        "folds": linhas,
    }
    np.save(cfg.CACHE / f"oof_{nome}.npy", oof)
    salvar_json(f"cv_{nome}.json", resumo)
    return resumo


def salvar_json(nome: str, obj) -> None:
    with open(cfg.RESULTADOS / nome, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def ler_json(nome: str):
    with open(cfg.RESULTADOS / nome, encoding="utf-8") as f:
        return json.load(f)
