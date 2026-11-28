"""06 — Figuras e tabelas de comparação (Seções 5 e 6 do relatório).

Lê apenas os arquivos de resultados/ gerados por 02–05 e por kaggle.json
(pontuações copiadas da página My Submissions). Não treina nada.
Executar:  python 06_figuras.py
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve

from src import config as cfg
from src import dados
from src.graficos import (AZUL, CINZA, COR_TECNICA, GRADE, LARANJA, TEXTO, TEXTO2,
                          salvar)
from src.modelos import NOMES

R = cfg.RESULTADOS
BASES = ["logistica", "mlp", "floresta", "boosting"]
TODAS = ["baseline", "regra_iucr"] + BASES + ["stacking"]


def ler(nome):
    p = R / nome
    return json.loads(p.read_text()) if p.exists() else None


def virgula(x, casas=4):
    return f"{x:.{casas}f}".replace(".", ",")


cv = {n: ler(f"cv_{n}.json") for n in TODAS + ["media_simples"]}
final = {n: ler(f"final_{n}.json") for n in TODAS}
kaggle = ler("kaggle.json") or {}

_, y = dados.carregar_bruto_treino()
_, idx_comp = dados.dividir_protocolo(y)
yc = y[idx_comp]
oof = {n: np.load(cfg.CACHE / f"oof_{n}.npy") for n in TODAS
       if (cfg.CACHE / f"oof_{n}.npy").exists()}

# ---------------------------------------------------------------------------
# Tabela 2 (números) -> resultados/tabela_comparacao.csv
linhas = []
for n in TODAS:
    if not cv.get(n):
        continue
    k = kaggle.get(n, {})
    ac_base = cv["baseline"]["acuracia_val_media"]
    linhas.append({
        "chave": n, "tecnica": NOMES[n],
        "treino": cv[n]["acuracia_treino_media"],
        "val_media": cv[n]["acuracia_val_media"], "val_dp": cv[n]["acuracia_val_dp"],
        "kaggle_publico": k.get("publico"), "kaggle_privado": k.get("privado"),
        "data_submissao": k.get("data"),
        "ganho_sobre_baseline_pp": (cv[n]["acuracia_val_media"] - ac_base) * 100,
        "tempo_treino_dobra_s": cv[n]["tempo_treino_medio_s"],
        "tempo_treino_final_s": (final.get(n) or {}).get("tempo_treino_s"),
        "auc_roc": cv[n]["oof"]["auc_roc"], "log_loss": cv[n]["oof"]["log_loss"],
        "f1_prisao": cv[n]["oof"]["f1_1"], "revocacao_prisao": cv[n]["oof"]["revocacao_1"],
        "precisao_prisao": cv[n]["oof"]["precisao_1"],
        "acuracia_balanceada": cv[n]["oof"]["acuracia_balanceada"],
    })
tab = pd.DataFrame(linhas)
tab.to_csv(R / "tabela_comparacao.csv", index=False)
print(tab[["tecnica", "treino", "val_media", "val_dp", "kaggle_publico", "tempo_treino_dobra_s"]]
      .to_string())

# ---------------------------------------------------------------------------
# Figura: comparação (a) todas as técnicas, (b) zoom nos folds
modelos_plot = [n for n in BASES + ["stacking"] if cv.get(n)]
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1, 1.45]})
ax = axs[0]
ordem = [n for n in TODAS if cv.get(n)]
vals = [cv[n]["acuracia_val_media"] for n in ordem]
ax.barh(range(len(ordem)), vals, color=[COR_TECNICA[n] for n in ordem], height=0.62)
for i, v in enumerate(vals):
    ax.text(v + 0.003, i, virgula(v), va="center", fontsize=7, color=TEXTO2)
ax.set_yticks(range(len(ordem)), [NOMES[n].replace("Baseline: ", "").replace("Baseline 2: ", "")
                                  for n in ordem], fontsize=7.5)
ax.invert_yaxis()
ax.set_xlim(0.70, 0.94)
ax.set_xlabel("Acurácia de validação (média de 5 dobras)")
ax.set_title("(a) Todas as tentativas e baselines", fontsize=9)

ax = axs[1]
for i, n in enumerate(modelos_plot):
    va = [f["validacao"]["acuracia"] for f in cv[n]["folds"]]
    tr = [f["treino"]["acuracia"] for f in cv[n]["folds"]]
    jit = np.linspace(-0.12, 0.12, len(va))
    ax.scatter(np.full(len(va), i) + jit, va, s=16, color=COR_TECNICA[n], zorder=3,
               edgecolor="white", linewidth=0.6, label="validação (cada dobra)" if i == 0 else None)
    if n != "stacking":  # no stacking, "treino" seria o combinador nas OOF: não comparável
        ax.scatter(i + 0.3, np.mean(tr), marker="^", s=28, color=COR_TECNICA[n], alpha=0.45,
                   zorder=3, label="treino (média)" if i == 0 else None)
    if kaggle.get(n, {}).get("publico"):
        ax.scatter(i - 0.3, kaggle[n]["publico"], marker="D", s=22, facecolor="white",
                   edgecolor=COR_TECNICA[n], linewidth=1.4, zorder=3,
                   label="Kaggle público" if i == 0 else None)
ax.set_xticks(range(len(modelos_plot)), [NOMES[n].replace(" (MLP)", "\n(MLP)")
                                         .replace(" aleatória", "\naleatória")
                                         .replace(" boosting", "\nboosting")
                                         .replace(" logística", "\nlogística")
                                         for n in modelos_plot], fontsize=7)
ax.set_ylabel("Acurácia")
ax.set_title("(b) Detalhe: treino, dobras e Kaggle", fontsize=9)
ax.legend(fontsize=6.5, loc="upper left", ncols=1)
fig.tight_layout()
salvar(fig, "comparacao_tecnicas")

# ---------------------------------------------------------------------------
# Matrizes de confusão (OOF, normalizadas pela classe real)
fig, axs = plt.subplots(1, len(BASES), figsize=(7.4, 2.15))
for ax, n in zip(axs, BASES):
    if not cv.get(n):
        continue
    m = np.array(cv[n]["oof"]["matriz_confusao"])
    mn = m / m.sum(1, keepdims=True)
    ax.imshow(mn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            milhar = f"{m[i, j]:,}".replace(",", ".")
            ax.text(j, i, f"{virgula(mn[i, j] * 100, 1)}%\n({milhar})",
                    ha="center", va="center", fontsize=6.5,
                    color="white" if mn[i, j] > 0.6 else TEXTO)
    ax.set_xticks([0, 1], ["prev. 0", "prev. 1"], fontsize=7)
    ax.set_yticks([0, 1], ["real 0", "real 1"], fontsize=7)
    ax.set_title(NOMES[n], fontsize=8)
    ax.grid(False)
fig.tight_layout()
salvar(fig, "matrizes_confusao")

# ---------------------------------------------------------------------------
# ROC, precisão-revocação e calibração (OOF)
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
for n in BASES:
    if n not in oof:
        continue
    fpr, tpr, _ = roc_curve(yc, oof[n])
    pr, rc, _ = precision_recall_curve(yc, oof[n])
    rot = f"{NOMES[n]} ({virgula(cv[n]['oof']['auc_roc'], 3)})"
    axs[0].plot(fpr, tpr, color=COR_TECNICA[n], lw=1.3, label=rot)
    axs[1].plot(rc, pr, color=COR_TECNICA[n], lw=1.3)
    cal = ler("analise_erros.json")
    if cal:
        c = cal["calibracao"][n]
        axs[2].plot(c["previsto"], c["observado"], color=COR_TECNICA[n], lw=1.3, marker="o", ms=2.5)
axs[0].plot([0, 1], [0, 1], color=GRADE, lw=1)
axs[2].plot([0, 1], [0, 1], color=GRADE, lw=1)
axs[0].set(xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos", title="ROC (AUC)")
axs[1].set(xlabel="Revocação (classe 1)", ylabel="Precisão (classe 1)", title="Precisão × revocação")
axs[2].set(xlabel="Probabilidade prevista", ylabel="Frequência observada", title="Calibração")
axs[0].legend(fontsize=5.8, loc="lower right")
for a in axs:
    a.title.set_fontsize(8.5)
fig.tight_layout()
salvar(fig, "roc_pr_calibracao")

# ---------------------------------------------------------------------------
# Curvas de aprendizado
ca = ler("curvas_aprendizado.json")
if ca:
    fig, axs = plt.subplots(1, len(BASES), figsize=(7.4, 2.3), sharey=True)
    for ax, n in zip(axs, BASES):
        if n not in ca:
            continue
        ns = [p["n"] for p in ca[n]]
        ax.plot(ns, [p["acc_treino"] for p in ca[n]], color=COR_TECNICA[n], alpha=0.4,
                marker="^", ms=3, lw=1.4, label="treino")
        ax.plot(ns, [p["acc_val"] for p in ca[n]], color=COR_TECNICA[n], marker="o", ms=3,
                lw=1.6, label="validação")
        ax.set_xscale("log")
        ax.set_title(NOMES[n], fontsize=8)
        ax.set_xlabel("Exemplos de treino", fontsize=7.5)
        ax.legend(fontsize=6, loc="lower right")
    axs[0].set_ylabel("Acurácia")
    fig.tight_layout()
    salvar(fig, "curvas_aprendizado")

# ---------------------------------------------------------------------------
# Rede neural por época
ep = ler("mlp_epocas.json")
if ep:
    e = [h["epoca"] for h in ep]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.4))
    axs[0].plot(e, [h["perda_treino"] for h in ep], color=LARANJA, alpha=0.45, lw=1.6, label="treino")
    axs[0].plot(e, [h["perda_val"] for h in ep], color=LARANJA, lw=1.8, label="validação")
    axs[0].set(xlabel="Época", ylabel="Perda (log loss) — menor é melhor", title="Perda por época")
    axs[1].plot(e, [h["acc_treino"] for h in ep], color=LARANJA, alpha=0.45, lw=1.6, label="treino")
    axs[1].plot(e, [h["acc_val"] for h in ep], color=LARANJA, lw=1.8, label="validação")
    melhor = int(np.argmax([h["acc_val"] for h in ep]))
    axs[1].axvline(e[melhor], color=CINZA, lw=0.8)
    axs[1].set(xlabel="Época", ylabel="Acurácia — maior é melhor", title="Acurácia por época")
    for a in axs:
        a.legend(fontsize=7)
        a.title.set_fontsize(8.5)
        a.yaxis.label.set_fontsize(7.5)
    fig.tight_layout()
    salvar(fig, "mlp_epocas")

# ---------------------------------------------------------------------------
# Importância dos atributos (permutação) — boosting e floresta
imp = ler("importancia.json")
if imp:
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for ax, n in zip(axs, ("boosting", "floresta")):
        d = pd.DataFrame({"atr": imp[n]["atributos"], "m": imp[n]["media"], "dp": imp[n]["dp"]})
        d = d.sort_values("m", ascending=False).head(12).iloc[::-1]
        ax.barh(d["atr"], d["m"] * 100, xerr=d["dp"] * 100, color=COR_TECNICA[n], height=0.65,
                error_kw={"elinewidth": 0.8, "ecolor": TEXTO2})
        ax.set_xlabel("Queda de acurácia ao embaralhar (p.p.)", fontsize=7.5)
        ax.set_title(NOMES[n], fontsize=8.5)
        ax.tick_params(axis="y", labelsize=6.8)
    fig.tight_layout()
    salvar(fig, "importancia_atributos")

# ---------------------------------------------------------------------------
# Ablação e validação temporal
ab = ler("ablacao.json")
if ab:
    base = ab["completo"]["acc_media"]
    itens = [(k, (v["acc_media"] - base) * 100, v["acc_dp"] * 100) for k, v in ab.items()
             if k != "completo"]
    itens.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    cores = [AZUL if d < 0 else LARANJA for _, d, _ in itens]
    ax.barh([k for k, _, _ in itens], [d for _, d, _ in itens], color=cores, height=0.6)
    for i, (_, d, _) in enumerate(itens):
        ax.text(d + (0.05 if d >= 0 else -0.05), i, virgula(d, 2), va="center",
                ha="left" if d >= 0 else "right", fontsize=7, color=TEXTO2)
    ax.axvline(0, color=TEXTO2, lw=0.8)
    ax.set_xlabel("Diferença de acurácia para o modelo completo (p.p.)")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlim(min(d for _, d, _ in itens) * 1.18, max(d for _, d, _ in itens) + 1.2)
    salvar(fig, "ablacao")


# ---------------------------------------------------------------------------
# Acurácia × limiar e erros por tipo
er = ler("analise_erros.json")
if er:
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
    for n in BASES:
        axs[0].plot(er["limiares"], er["acuracia_limiar"][n], color=COR_TECNICA[n], lw=1.4,
                    label=NOMES[n])
    axs[0].axvline(0.5, color=CINZA, lw=0.8)
    axs[0].set(xlabel="Limiar de decisão sobre P(prisão)", ylabel="Acurácia (validação, OOF)")
    axs[0].legend(fontsize=6)
    axs[0].title.set_text("(a) Acurácia por limiar")
    d = pd.DataFrame(er["por_tipo_top"]).head(8).iloc[::-1]
    axs[1].barh(d["tipo"].str.title(), d["frac_erros_boosting"] * 100, color=COR_TECNICA["boosting"],
                height=0.6)
    for i, (f, a) in enumerate(zip(d["frac_erros_boosting"], d["acc_boosting"])):
        axs[1].text(f * 100 + 0.5, i, f"{virgula(f * 100, 1)}% dos erros · acc {virgula(a, 3)}",
                    va="center", fontsize=6.3, color=TEXTO2)
    axs[1].set_xlabel("Parcela dos erros do gradient boosting (%)")
    axs[1].tick_params(axis="y", labelsize=6.8)
    axs[1].set_xlim(0, d["frac_erros_boosting"].max() * 100 * 1.75)
    axs[1].title.set_text("(b) Onde o melhor modelo erra")
    for a in axs:
        a.title.set_fontsize(8.5)
    fig.tight_layout()
    salvar(fig, "limiar_e_erros")

# ---------------------------------------------------------------------------
# Sensibilidade a hiperparâmetros (busca da Seção 4)
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.2), sharey=False)
for ax, n in zip(axs, BASES):
    p = R / f"ajuste_{n}.csv"
    if not p.exists():
        continue
    a = pd.read_csv(p).sort_values("mean_test_score")
    ax.scatter(range(len(a)), a["mean_test_score"], s=10, color=COR_TECNICA[n], zorder=3,
               label="validação")
    ax.scatter(range(len(a)), a["mean_train_score"], s=8, color=COR_TECNICA[n], alpha=0.35,
               marker="^", label="treino")
    ax.set_title(NOMES[n], fontsize=7.5)
    ax.set_xlabel("Configurações (ordenadas)", fontsize=6.5)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.tick_params(labelsize=6)
axs[0].set_ylabel("Acurácia (3 dobras)", fontsize=7)
axs[0].legend(fontsize=5.5)
fig.tight_layout()
salvar(fig, "sensibilidade_hiperparametros")
print("figuras: ok")
