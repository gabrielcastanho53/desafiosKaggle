"""04 — Modelos finais e arquivos de submissão para o Kaggle.

Cada técnica é reajustada com os hiperparâmetros escolhidos em 02, agora em
100% do train.csv, e prevê o test.csv. Também monta a tentativa extra
(stacking): uma regressão logística que combina as probabilidades fora da
amostra das quatro técnicas (obtidas em 03).

Saídas: submissoes/<técnica>.csv, resultados/final_<técnica>.json,
        resultados/cv_stacking.json, resultados/cv_media_simples.json
Executar:  python 04_submissoes.py [baseline,regra_iucr,logistica,mlp,floresta,boosting,stacking]
"""
import json
import sys
import time
from functools import partial

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import config as cfg
from src import dados, modelos
from src.avaliacao import metricas, salvar_json

BASES = ["logistica", "mlp", "floresta", "boosting"]
pedidas = (sys.argv[1].split(",") if len(sys.argv) > 1 else
           ["baseline", "regra_iucr", "logistica", "boosting", "floresta", "mlp", "stacking"])

X, y = dados.carregar_treino()
bruto_teste = dados.carregar_bruto_teste()
Xt = dados.engenharia(bruto_teste)
hp = json.loads((cfg.RESULTADOS / "hiperparametros.json").read_text())

# formato exigido pelo Kaggle: o mesmo de y_test_mock.csv
mock = pd.read_csv(cfg.DADOS / "y_test_mock.csv")
col_id = next(c for c in mock.columns if c.lower() == "id")
col_alvo = next(c for c in mock.columns if c != col_id)
assert set(mock[col_id]) == set(bruto_teste["ID"]), "IDs do teste não batem com o mock"
valores_mock = mock[col_alvo].dropna().unique()
usa_texto = mock[col_alvo].dtype == object
print(f"formato: {col_id},{col_alvo}  exemplo de valor: {valores_mock[:2]}")


def escrever(nome: str, p: np.ndarray) -> None:
    pred = p > 0.5
    valor = np.where(pred, "True", "False") if usa_texto else pred.astype(int)
    sub = pd.DataFrame({col_id: bruto_teste["ID"].to_numpy(), col_alvo: valor})
    sub = sub.set_index(col_id).loc[mock[col_id]].reset_index()  # mesma ordem do mock
    sub.to_csv(cfg.SUBMISSOES / f"{nome}.csv", index=False)
    np.save(cfg.CACHE / f"teste_{nome}.npy", p.astype(np.float32))
    print(f"[{nome}] submissão salva: taxa prevista de prisão {pred.mean():.4f}")


for nome in pedidas:
    if nome == "stacking":
        continue
    params = hp.get(nome, {}).get("params", {})
    modelo = modelos.CONSTRUTORES[nome](**params)
    t0 = time.perf_counter()
    modelo.fit(X, y)
    t_fit = time.perf_counter() - t0
    p_tr = modelo.predict_proba(X)[:, 1]
    p_te = modelo.predict_proba(Xt)[:, 1]
    escrever(nome, p_te)
    salvar_json(f"final_{nome}.json", {
        "tecnica": nome, "params": params, "n_treino": int(len(y)),
        "acuracia_treino_completo": float(metricas(y, p_tr)["acuracia"]),
        "tempo_treino_s": t_fit, "taxa_prevista_teste": float((p_te > 0.5).mean()),
    })

if "stacking" in pedidas:
    # Probabilidades fora da amostra (OOF) da parte de comparação, das 4 técnicas
    _, idx_comp = dados.dividir_protocolo(y)
    yc = y[idx_comp]
    folds = dados.folds_comparacao(yc)
    P = np.column_stack([np.load(cfg.CACHE / f"oof_{b}.npy") for b in BASES])
    logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
    Z = logit(P)

    # Avaliação honesta do combinador: para cada dobra, o meta-modelo é ajustado
    # nas OOF das outras dobras e avaliado na dobra que ficou de fora.
    for nome_comb in ("stacking", "media_simples"):
        linhas, oof = [], np.zeros(len(yc))
        for k, (itr, iva) in enumerate(folds):
            t0 = time.perf_counter()
            if nome_comb == "stacking":
                meta = LogisticRegression(C=1.0, max_iter=1000).fit(Z[itr], yc[itr])
                p_va, p_tr = meta.predict_proba(Z[iva])[:, 1], meta.predict_proba(Z[itr])[:, 1]
            else:
                p_va, p_tr = P[iva].mean(1), P[itr].mean(1)
            oof[iva] = p_va
            linhas.append({"fold": k, "treino": metricas(yc[itr], p_tr),
                           "validacao": metricas(yc[iva], p_va),
                           "tempo_treino_s": time.perf_counter() - t0})
        ac_tr = np.array([l["treino"]["acuracia"] for l in linhas])
        ac_va = np.array([l["validacao"]["acuracia"] for l in linhas])
        np.save(cfg.CACHE / f"oof_{nome_comb}.npy", oof.astype(np.float32))
        salvar_json(f"cv_{nome_comb}.json", {
            "tecnica": nome_comb, "n_folds": len(folds), "bases": BASES,
            "acuracia_treino_media": float(ac_tr.mean()), "acuracia_treino_dp": float(ac_tr.std(ddof=1)),
            "acuracia_val_media": float(ac_va.mean()), "acuracia_val_dp": float(ac_va.std(ddof=1)),
            "tempo_treino_medio_s": float(np.mean([l["tempo_treino_s"] for l in linhas])),
            "oof": metricas(yc, oof), "folds": linhas,
            "observacao": "treino = acurácia do combinador nas OOF usadas para ajustá-lo",
        })
        print(f"[{nome_comb}] validação {ac_va.mean():.5f} ± {ac_va.std(ddof=1):.5f}")

    meta = LogisticRegression(C=1.0, max_iter=1000).fit(Z, yc)
    Pt = np.column_stack([np.load(cfg.CACHE / f"teste_{b}.npy") for b in BASES])
    escrever("stacking", meta.predict_proba(logit(Pt))[:, 1])
    salvar_json("final_stacking.json", {
        "tecnica": "stacking", "bases": BASES,
        "pesos": dict(zip(BASES, meta.coef_[0].round(4).tolist())),
        "intercepto": float(meta.intercept_[0]),
        "tempo_treino_s": float(sum(json.loads((cfg.RESULTADOS / f"final_{b}.json").read_text())
                                    ["tempo_treino_s"] for b in BASES)),
    })
