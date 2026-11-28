"""05 — Análises complementares usadas na discussão do relatório.

Todas usam a parte de comparação (80%) e as mesmas dobras de 03, exceto a
validação temporal (que separa por ano de propósito).

  curvas    curva de aprendizado (dobra 1) das quatro técnicas
  epocas    perda e acurácia por época da rede neural (dobra 1)
  importancia  importância por permutação (boosting e floresta) e coeficientes (logística)
  ablacao   gradient boosting sem grupos de atributos, e com Updated On
  temporal  treino até 2015 e validação em 2016–2017
  erros     testes de McNemar, acurácia por tipo de crime e por limiar

Executar:  python 05_analises.py [curvas,epocas,importancia,ablacao,temporal,erros]
"""
import json
import sys
import time
from functools import partial

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, log_loss

from src import config as cfg
from src import dados, modelos
from src.avaliacao import metricas, salvar_json

BASES = ["logistica", "mlp", "floresta", "boosting"]
pedidas = (sys.argv[1].split(",") if len(sys.argv) > 1 else
           ["erros", "importancia", "epocas", "curvas", "temporal", "ablacao"])

bruto, y = dados.carregar_bruto_treino()
X = dados.engenharia(bruto)
_, idx_comp = dados.dividir_protocolo(y)
Xc, yc = X.iloc[idx_comp].reset_index(drop=True), y[idx_comp]
folds = dados.folds_comparacao(yc)
itr, iva = folds[0]
hp = json.loads((cfg.RESULTADOS / "hiperparametros.json").read_text())


def construir(nome, **extra):
    params = dict(hp.get(nome, {}).get("params", {}))
    params.update(extra)
    return modelos.CONSTRUTORES[nome](**params)


# --------------------------------------------------------------------------
if "erros" in pedidas:
    oof = {n: np.load(cfg.CACHE / f"oof_{n}.npy") for n in BASES + ["stacking", "regra_iucr"]
           if (cfg.CACHE / f"oof_{n}.npy").exists()}
    acertos = {n: (p > 0.5) == yc for n, p in oof.items()}
    # McNemar: as duas técnicas erram nos mesmos exemplos ou não?
    mcnemar = []
    nomes = list(acertos)
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            n01 = int((acertos[a] & ~acertos[b]).sum())
            n10 = int((~acertos[a] & acertos[b]).sum())
            est = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
            mcnemar.append({"a": a, "b": b, "so_a_acerta": n01, "so_b_acerta": n10,
                            "estatistica": est, "p_valor": float(chi2.sf(est, 1))})
    # acurácia por tipo de crime (melhor técnica individual)
    tipo = Xc["tipo"].to_numpy()
    tab = pd.DataFrame({"tipo": tipo, "y": yc, **{n: acertos[n] for n in acertos}})
    por_tipo = tab.groupby("tipo").agg(n=("y", "size"), taxa_prisao=("y", "mean"),
                                       **{f"acc_{n}": (n, "mean") for n in acertos})
    por_tipo["erros_boosting"] = (1 - por_tipo["acc_boosting"]) * por_tipo["n"]
    por_tipo["frac_erros_boosting"] = por_tipo["erros_boosting"] / por_tipo["erros_boosting"].sum()
    por_tipo = por_tipo.sort_values("erros_boosting", ascending=False)
    por_tipo.to_csv(cfg.RESULTADOS / "erros_por_tipo.csv")
    # acurácia em função do limiar (confirma que 0,5 é o ponto certo para acurácia)
    limiares = np.round(np.arange(0.2, 0.81, 0.02), 2)
    curva_limiar = {n: [float(accuracy_score(yc, oof[n] > t)) for t in limiares] for n in oof}
    # quanto as técnicas concordam
    concordancia = {f"{a}|{b}": float(((oof[a] > .5) == (oof[b] > .5)).mean())
                    for i, a in enumerate(BASES) for b in BASES[i + 1:]}
    # calibração (decis de probabilidade)
    calib = {}
    for n in BASES:
        bins = np.clip((oof[n] * 10).astype(int), 0, 9)
        g = pd.DataFrame({"b": bins, "p": oof[n], "y": yc}).groupby("b").mean()
        calib[n] = {"previsto": g["p"].round(4).tolist(), "observado": g["y"].round(4).tolist()}
    salvar_json("analise_erros.json", {
        "mcnemar": mcnemar, "limiares": limiares.tolist(), "acuracia_limiar": curva_limiar,
        "concordancia": concordancia, "calibracao": calib,
        "por_tipo_top": por_tipo.head(12).round(4).reset_index().to_dict(orient="records"),
    })
    print("erros: ok")

# --------------------------------------------------------------------------
if "importancia" in pedidas:
    rng = np.random.default_rng(cfg.SEED)
    amostra = rng.choice(iva, size=min(60000, len(iva)), replace=False)
    saida = {}
    for nome in ("boosting", "floresta"):
        m = construir(nome).fit(Xc.iloc[itr], yc[itr])
        Zv = m.named_steps["pre"].transform(Xc.iloc[amostra])
        t0 = time.perf_counter()
        pi = permutation_importance(m.named_steps["modelo"], Zv, yc[amostra],
                                    scoring="accuracy", n_repeats=5,
                                    random_state=cfg.SEED, n_jobs=1)
        saida[nome] = {"atributos": dados.NOMES_ARVORE,
                       "media": pi.importances_mean.tolist(),
                       "dp": pi.importances_std.tolist(),
                       "tempo_s": time.perf_counter() - t0}
        if nome == "floresta":
            saida["floresta_impureza"] = m.named_steps["modelo"].feature_importances_.tolist()
        print(f"importância {nome}: ok")
    # coeficientes da regressão logística (atributos padronizados)
    m = construir("logistica").fit(Xc.iloc[itr], yc[itr])
    nomes = m.named_steps["pre"].get_feature_names_out()
    coef = m.named_steps["modelo"].coef_[0]
    ordem = np.argsort(coef)
    saida["logistica_coef"] = {
        "negativos": [[nomes[i], float(coef[i])] for i in ordem[:12]],
        "positivos": [[nomes[i], float(coef[i])] for i in ordem[::-1][:12]],
        "n_coeficientes": int(len(coef)),
    }
    salvar_json("importancia.json", saida)

# --------------------------------------------------------------------------
if "epocas" in pedidas:
    # Mesma arquitetura escolhida em 02, treinada época a época com partial_fit
    # para registrar perda e acurácia no treino e na validação (dobra 1).
    m = construir("mlp")
    pre, mlp = m.named_steps["pre"], m.named_steps["modelo"]
    Ztr = pre.fit_transform(Xc.iloc[itr], yc[itr])
    Zva = pre.transform(Xc.iloc[iva])
    mlp.set_params(early_stopping=False)
    rng = np.random.default_rng(cfg.SEED)
    sub_tr = rng.choice(Ztr.shape[0], size=100000, replace=False)  # medir treino sem custo alto
    hist = []
    n_epocas = int(__import__("os").environ.get("EPOCAS", 30))
    for ep in range(n_epocas):
        t0 = time.perf_counter()
        mlp.partial_fit(Ztr, yc[itr], classes=np.array([0, 1]))
        dur = time.perf_counter() - t0
        p_tr = mlp.predict_proba(Ztr[sub_tr])[:, 1]
        p_va = mlp.predict_proba(Zva)[:, 1]
        hist.append({"epoca": ep + 1, "tempo_s": dur,
                     "perda_treino": float(log_loss(yc[itr][sub_tr], p_tr)),
                     "perda_val": float(log_loss(yc[iva], p_va)),
                     "acc_treino": float(accuracy_score(yc[itr][sub_tr], p_tr > .5)),
                     "acc_val": float(accuracy_score(yc[iva], p_va > .5))})
        print(hist[-1], flush=True)
    salvar_json("mlp_epocas.json", hist)

# --------------------------------------------------------------------------
if "curvas" in pedidas:
    rng = np.random.default_rng(cfg.SEED)
    fracoes = [0.01, 0.03, 0.1, 0.3, 1.0]
    ordem = rng.permutation(itr)
    rng_av = rng.choice(iva, size=min(100000, len(iva)), replace=False)
    curvas = {}
    for nome in BASES:
        curvas[nome] = []
        for f in fracoes:
            sub = ordem[: int(len(ordem) * f)]
            m = construir(nome)
            t0 = time.perf_counter()
            m.fit(Xc.iloc[sub], yc[sub])
            dur = time.perf_counter() - t0
            med = sub[:100000]
            curvas[nome].append({
                "n": int(len(sub)), "tempo_s": dur,
                "acc_treino": float(accuracy_score(yc[med], m.predict(Xc.iloc[med]))),
                "acc_val": float(accuracy_score(yc[rng_av], m.predict(Xc.iloc[rng_av])))})
            print(nome, curvas[nome][-1], flush=True)
        salvar_json("curvas_aprendizado.json", curvas)

# --------------------------------------------------------------------------
if "temporal" in pedidas:
    # Validação "do futuro": treina com ocorrências até 2015 (de todo o train.csv)
    # e valida em 2016–2017. Mostra o quanto a divisão aleatória é otimista.
    ano = X["ano"].to_numpy()
    tr, va = np.where(ano <= 2015)[0], np.where(ano >= 2016)[0]
    res = {"n_treino": int(len(tr)), "n_val": int(len(va)),
           "taxa_val": float(y[va].mean()), "taxa_treino": float(y[tr].mean())}
    for nome in ["baseline", "regra_iucr"] + BASES:
        m = construir(nome)
        t0 = time.perf_counter()
        m.fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        res[nome] = {"acuracia": float(accuracy_score(y[va], p > .5)),
                     "auc": metricas(y[va], p)["auc_roc"], "tempo_s": time.perf_counter() - t0}
        print("temporal", nome, res[nome], flush=True)
    salvar_json("validacao_temporal.json", res)

# --------------------------------------------------------------------------
if "ablacao" in pedidas:
    # Gradient boosting (melhor custo/benefício) com grupos de atributos
    # removidos. Usa 3 das 5 dobras para caber no tempo; mesma semente.
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer

    upd = pd.to_datetime(bruto["Updated On"], format=dados.FORMATO_DATA).iloc[idx_comp]
    dt = pd.to_datetime(bruto["Date"], format=dados.FORMATO_DATA).iloc[idx_comp]
    Xu = Xc.copy()
    Xu["upd_atraso_dias"] = (upd.to_numpy() - dt.to_numpy()) / np.timedelta64(1, "D")
    Xu["upd_dia"] = (upd - pd.Timestamp("2015-01-01")).dt.days.to_numpy()

    grupos = {
        "tipo de crime": ["iucr", "tipo", "fbi", "iucr_local", "iucr_ano", "iucr_beat"],
        "local da ocorrência (Location Description)": ["local", "iucr_local"],
        "geografia": ["distrito", "ala", "area", "beat", "bloco", "latitude", "longitude",
                      "iucr_beat", "coord_ausente"],
        "tempo": ["hora", "dia_semana", "mes", "ano", "dia_mes", "dia_ano", "minuto_zero",
                  "meia_noite", "dia_um", "fim_semana", "iucr_ano"],
        "doméstico": ["domestico"],
    }
    hp_b = {k: v for k, v in hp["boosting"]["params"].items()}
    cat_nativas = dados.CAT_NATIVAS

    def pipeline_sem(removidos, com_updated=False):
        cat = [c for c in cat_nativas if c not in removidos]
        alvo = [c for c in ["iucr", "beat"] + dados.ALTA_CARD if c not in removidos]
        num = [c for c in dados.NUM_ARVORE + dados.BINARIAS if c not in removidos]
        if com_updated:
            num = num + ["upd_atraso_dias", "upd_dia"]
        base = dados.pre_arvore()
        blocos = []
        for nome_b, tr_b, cols in base.transformers:
            cols = {"cat": cat, "alvo": alvo, "num": num}[nome_b]
            if cols:
                blocos.append((nome_b, clone(tr_b), cols))
        pre = ColumnTransformer(blocos, sparse_threshold=0.0)
        modelo = HistGradientBoostingClassifier(
            **{**dict(max_iter=600, early_stopping=True, validation_fraction=0.1,
                      n_iter_no_change=20, random_state=cfg.SEED), **hp_b},
            categorical_features=list(range(len(cat))))
        return Pipeline([("pre", pre), ("modelo", modelo)])

    variantes = {"completo": ([], False), "com Updated On": ([], True)}
    for g, cols in grupos.items():
        variantes[f"sem {g}"] = (cols, False)
    res = {}
    for nome_v, (rem, upd_flag) in variantes.items():
        accs = []
        for k in range(3):
            a, b = folds[k]
            m = pipeline_sem(set(rem), upd_flag).fit(Xu.iloc[a], yc[a])
            accs.append(float(accuracy_score(yc[b], m.predict(Xu.iloc[b]))))
        res[nome_v] = {"acc_media": float(np.mean(accs)), "acc_dp": float(np.std(accs, ddof=1)),
                       "folds": accs, "removidos": sorted(rem)}
        print("ablação", nome_v, res[nome_v]["acc_media"], flush=True)
        salvar_json("ablacao.json", res)
