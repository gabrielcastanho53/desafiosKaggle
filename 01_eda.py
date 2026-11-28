"""01 — Análise exploratória (EDA).

Gera as tabelas/figuras da Seção 2 do relatório e o arquivo
resultados/eda.json com todos os números citados no texto.
Executar:  python 01_eda.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config as cfg
from src import dados
from src.avaliacao import salvar_json
from src.graficos import AZUL, CINZA, LARANJA, TEXTO2, salvar

bruto, y = dados.carregar_bruto_treino()
teste = dados.carregar_bruto_teste()
X = dados.engenharia(bruto)
bruto = bruto.assign(Arrest=y)
X = X.assign(Arrest=y)
R = {}

# --- 1. Tamanho, período e forma da divisão treino/teste -------------------
dt_tr = pd.to_datetime(bruto["Date"], format=dados.FORMATO_DATA)
dt_te = pd.to_datetime(teste["Date"], format=dados.FORMATO_DATA)
R["n_treino"], R["n_teste"] = len(bruto), len(teste)
R["n_colunas_treino"], R["n_colunas_teste"] = bruto.shape[1] - 1, teste.shape[1]
R["fracao_teste"] = len(teste) / (len(teste) + len(bruto))
R["periodo_treino"] = [str(dt_tr.min()), str(dt_tr.max())]
R["periodo_teste"] = [str(dt_te.min()), str(dt_te.max())]
R["ids_em_comum"] = int(np.intersect1d(bruto["ID"], teste["ID"]).size)
anos = pd.DataFrame({"treino": dt_tr.dt.year.value_counts(normalize=True),
                     "teste": dt_te.dt.year.value_counts(normalize=True)}).sort_index()
R["proporcao_ano"] = anos.round(4).to_dict()
R["max_dif_proporcao_ano"] = float((anos["treino"] - anos["teste"]).abs().max())
R["colunas_so_no_treino"] = sorted(set(bruto.columns) - set(teste.columns))

# --- 2. Dicionário de atributos: tipo, ausentes, cardinalidade -------------
dic = pd.DataFrame({
    "tipo_pandas": bruto.dtypes.astype(str),
    "ausentes_pct": bruto.isna().mean() * 100,
    "ausentes_pct_teste": teste.reindex(columns=bruto.columns).isna().mean() * 100,
    "unicos": bruto.nunique(),
})
dic.to_csv(cfg.RESULTADOS / "eda_dicionario.csv")
R["dicionario"] = dic.round(4).reset_index(names="coluna").to_dict(orient="records")

# --- 3. Alvo ---------------------------------------------------------------
R["taxa_prisao"] = float(y.mean())
R["acuracia_classe_majoritaria"] = float(max(y.mean(), 1 - y.mean()))

# --- 4. Tipo de crime -------------------------------------------------------
por_tipo = (X.groupby("tipo")["Arrest"].agg(n="size", taxa="mean")
            .sort_values("n", ascending=False))
por_tipo.to_csv(cfg.RESULTADOS / "eda_por_tipo.csv")
R["por_tipo_top"] = por_tipo.head(15).round(4).reset_index().to_dict(orient="records")
por_iucr = X.groupby("iucr")["Arrest"].agg(n="size", taxa="mean")
pureza = np.maximum(por_iucr["taxa"], 1 - por_iucr["taxa"])
# acurácia máxima usando só o IUCR (regra da classe mais comum por código)
R["acuracia_teto_so_iucr"] = float((pureza * por_iucr["n"]).sum() / len(X))
R["n_iucr"] = int(len(por_iucr))
quase_puro = (por_iucr["taxa"] <= 0.05) | (por_iucr["taxa"] >= 0.95)
R["frac_linhas_iucr_quase_puro"] = float(por_iucr.loc[quase_puro, "n"].sum() / len(X))
ambiguo = por_iucr["taxa"].between(0.2, 0.8)
R["frac_linhas_iucr_ambiguo"] = float(por_iucr.loc[ambiguo, "n"].sum() / len(X))
por_il = X.groupby("iucr_local")["Arrest"].agg(n="size", taxa="mean")
R["acuracia_teto_iucr_local"] = float(
    (np.maximum(por_il["taxa"], 1 - por_il["taxa"]) * por_il["n"]).sum() / len(X))
R["n_iucr_local"] = int(len(por_il))
R["n_iucr_local_raros"] = int((por_il["n"] < 20).sum())

fig, ax = plt.subplots(figsize=(6.6, 4.2))
top = por_tipo.head(15).iloc[::-1]
ax.barh(top.index, top["taxa"] * 100, color=AZUL, height=0.7)
ax.axvline(y.mean() * 100, color=CINZA, lw=1)
ax.text(y.mean() * 100 + 1, -0.9, f"média geral {y.mean() * 100:.1f}%".replace(".", ","),
        color=TEXTO2, fontsize=8)
for i, (tx, n) in enumerate(zip(top["taxa"], top["n"])):
    ax.text(tx * 100 + 1, i, f"{tx:.0%}  (n={n:,})".replace(",", "."), va="center",
            fontsize=7, color=TEXTO2)
ax.set_xlabel("Taxa de prisão (%)")
ax.set_xlim(0, 118)
ax.set_title("Taxa de prisão pelos 15 tipos de crime mais frequentes (treino)")
salvar(fig, "eda_taxa_por_tipo")

# --- 5. Tempo ---------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, col, rot in ((axs[0], "hora", "Hora do dia"), (axs[1], "dia_semana", "Dia da semana (0 = seg.)"),
                     (axs[2], "ano", "Ano")):
    g = X.groupby(col)["Arrest"].mean() * 100
    ax.plot(g.index, g.values, color=AZUL, marker="o", ms=3)
    ax.set_xlabel(rot)
    if col == "ano":  # anos sem separador de milhar
        ax.set_xticks(g.index[::2], [str(int(a)) for a in g.index[::2]])
axs[0].set_ylabel("Taxa de prisão (%)")
fig.suptitle("Taxa de prisão ao longo do dia, da semana e dos anos", fontsize=10)
salvar(fig, "eda_taxa_tempo")
R["taxa_por_hora"] = (X.groupby("hora")["Arrest"].mean()).round(4).to_dict()
R["taxa_por_ano"] = (X.groupby("ano")["Arrest"].mean()).round(4).to_dict()
R["n_por_ano"] = X["ano"].value_counts().sort_index().to_dict()
tipos_ano = ["NARCOTICS", "THEFT", "BATTERY", "CRIMINAL TRESPASS", "WEAPONS VIOLATION"]
ta = (X[X["tipo"].isin(tipos_ano)].groupby(["tipo", "ano"])["Arrest"].mean()
      .unstack(0))
R["taxa_tipo_ano"] = ta.round(4).to_dict()
R["frac_narcoticos_ano"] = (X.groupby("ano")["tipo"]
                            .apply(lambda s: (s == "NARCOTICS").mean()).round(4).to_dict())
R["frac_minuto_zero"] = float(X["minuto_zero"].mean())
R["taxa_minuto_zero"] = X.groupby("minuto_zero")["Arrest"].mean().round(4).to_dict()
R["taxa_meia_noite"] = X.groupby("meia_noite")["Arrest"].mean().round(4).to_dict()

# --- 6. Local e espaço -------------------------------------------------------
por_local = (X.groupby("local")["Arrest"].agg(n="size", taxa="mean")
             .sort_values("n", ascending=False))
R["n_locais"] = int(len(por_local))
R["por_local_top"] = por_local.head(12).round(4).reset_index().to_dict(orient="records")
R["n_blocos"] = int(X["bloco"].nunique())
R["blocos_com_menos_de_5"] = float((X["bloco"].value_counts() < 5).mean())
por_distrito = X.groupby("distrito")["Arrest"].agg(n="size", taxa="mean")
R["taxa_distrito_min_max"] = [float(por_distrito.loc[por_distrito.n > 1000, "taxa"].min()),
                              float(por_distrito.loc[por_distrito.n > 1000, "taxa"].max())]
R["coord_ausente_pct"] = float(X["coord_ausente"].mean() * 100)
R["coord_fora_chicago"] = int((bruto["Latitude"].notna() & X["latitude"].isna()).sum())
R["taxa_coord_ausente"] = X.groupby("coord_ausente")["Arrest"].mean().round(4).to_dict()
R["coord_ausente_por_ano"] = X.groupby("ano")["coord_ausente"].mean().round(4).to_dict()
R["corr_x_longitude"] = float(bruto.loc[X["latitude"].notna(), ["X Coordinate", "Longitude"]]
                              .corr().iloc[0, 1])

ok = X["latitude"].notna()
fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True, layout="constrained")
hb = axs[0].hexbin(X.loc[ok, "longitude"], X.loc[ok, "latitude"], gridsize=60,
                   mincnt=30, cmap="Blues", bins="log", linewidths=0)
axs[0].set_title("Volume de ocorrências")
fig.colorbar(hb, ax=axs[0], shrink=0.8, pad=0.02, label="ocorrências (escala log)")
hb2 = axs[1].hexbin(X.loc[ok, "longitude"], X.loc[ok, "latitude"],
                    C=X.loc[ok, "Arrest"] * 100, gridsize=60, mincnt=30,
                    reduce_C_function=np.mean, cmap="Blues", linewidths=0)
axs[1].set_title("Taxa de prisão")
fig.colorbar(hb2, ax=axs[1], shrink=0.8, pad=0.02, label="taxa de prisão (%)")
for ax in axs:
    ax.set_xlabel("Longitude")
    ax.set_aspect(1 / np.cos(np.deg2rad(41.85)))
    ax.grid(False)
axs[0].set_ylabel("Latitude")
salvar(fig, "eda_mapa")

# --- 7. Doméstico -------------------------------------------------------------
R["frac_domestico"] = float(X["domestico"].mean())
R["taxa_domestico"] = X.groupby("domestico")["Arrest"].mean().round(4).to_dict()

# --- 8. Updated On: informação posterior ao fato ------------------------------
upd = pd.to_datetime(bruto["Updated On"], format=dados.FORMATO_DATA)
atraso = (upd - dt_tr).dt.days
dia_upd = upd.dt.strftime("%Y-%m-%d")
lote = dia_upd.value_counts()
R["updated_dias_mais_comuns"] = lote.head(5).to_dict()
R["updated_frac_lote_principal"] = float(lote.iloc[0] / len(X))
fora_lote = ~dia_upd.isin(lote.head(2).index)
R["taxa_updated_lote"] = float(y[~fora_lote].mean())
R["taxa_updated_fora_lote"] = float(y[fora_lote].mean())
R["frac_updated_fora_lote"] = float(fora_lote.mean())
recente = dt_tr.dt.year >= 2015
R["taxa_updated_atraso_curto_recente"] = float(y[recente & (atraso <= 30)].mean())
R["taxa_updated_atraso_longo_recente"] = float(y[recente & (atraso > 30)].mean())

# --- 9. Identificadores ------------------------------------------------------
R["case_number_repetidos_treino"] = int(bruto["Case Number"].duplicated().sum())
R["case_number_em_comum_teste"] = int(np.intersect1d(
    bruto["Case Number"].dropna().astype(str), teste["Case Number"].dropna().astype(str)).size)
R["case_number_ausente_treino"] = int(bruto["Case Number"].isna().sum())
R["iucr_determina_tipo"] = bool((bruto.groupby("IUCR")["Primary Type"].nunique() == 1).all())
R["iucr_determina_descricao"] = bool(
    (bruto.groupby("IUCR")["Description"].nunique() == 1).mean() > 0.99)
R["frac_iucr_com_descricao_unica"] = float(
    (bruto.groupby("IUCR")["Description"].nunique() == 1).mean())
R["year_igual_data"] = bool((bruto["Year"] == dt_tr.dt.year).all())

# --- 10. Figura do alvo e do desbalanceamento ---------------------------------
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.bar(["Sem prisão (False)", "Com prisão (True)"], [(1 - y.mean()) * 100, y.mean() * 100],
       color=[CINZA, AZUL], width=0.55)
for i, v in enumerate([(1 - y.mean()) * 100, y.mean() * 100]):
    ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
ax.set_ylabel("Ocorrências (%)")
ax.set_ylim(0, 90)
ax.set_title("Distribuição do alvo Arrest (treino)")
salvar(fig, "eda_alvo")

# taxa por tipo ao longo dos anos (deriva)
fig, ax = plt.subplots(figsize=(4.6, 2.8))
for tipo, cor in zip(tipos_ano, [AZUL, LARANJA, "#1baf7a", "#6250d6", "#e34948"]):
    s = ta[tipo]
    ax.plot(s.index, s.values * 100, color=cor, marker="o", ms=3, label=tipo.title())
anos_eixo = sorted(ta.index.get_level_values("ano").unique())
ax.set_xticks(anos_eixo, [str(int(a)) for a in anos_eixo])
ax.set_ylabel("Taxa de prisão (%)")
ax.set_xlabel("Ano")
ax.legend(fontsize=7, ncols=2, loc="center left", bbox_to_anchor=(0, 0.42))
ax.set_title("Taxa de prisão por ano em tipos selecionados")
salvar(fig, "eda_deriva_tipos")

salvar_json("eda.json", R)
print({k: v for k, v in R.items() if not isinstance(v, (dict, list))})
