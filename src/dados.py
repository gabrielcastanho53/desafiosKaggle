"""Leitura dos dados, engenharia de atributos e pré-processamento.

Regra seguida aqui para não haver vazamento:
- `engenharia()` só faz contas linha a linha (hora a partir da data, limites
  geográficos fixos etc.). Não olha o alvo nem estatísticas de outras linhas,
  por isso pode ser aplicada antes da divisão treino/validação.
- Tudo que aprende algo dos dados (medianas, médias, escalas, vocabulários,
  codificação pela média do alvo) fica dentro de um ColumnTransformer, que só é
  ajustado com a parte de treino de cada divisão, via Pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

from . import config as cfg

# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------
TIPOS = {"IUCR": str, "FBI Code": str, "Beat": str, "District": str,
         "Ward": str, "Community Area": str}
FORMATO_DATA = "%m/%d/%Y %I:%M:%S %p"


def _ler_csv(nome: str) -> pd.DataFrame:
    for candidato in (nome, nome + ".zip"):
        caminho = cfg.DADOS / candidato
        if caminho.exists():
            return pd.read_csv(caminho, dtype=TIPOS, low_memory=False)
    raise FileNotFoundError(
        f"{nome} não encontrado em {cfg.DADOS}. Baixe os dados do desafio em "
        "https://www.kaggle.com/competitions/chicagocrimesbanana/data"
    )


def carregar_bruto_treino() -> tuple[pd.DataFrame, np.ndarray]:
    """train.csv e o alvo (y_train.csv), alinhados pelo ID."""
    cache = cfg.CACHE / "treino.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        X = _ler_csv("train.csv")
        y = _ler_csv("y_train.csv")
        df = juntar_alvo(X, y)
        df.to_parquet(cache)
    return df.drop(columns="Arrest"), df["Arrest"].to_numpy().astype(np.int8)


def juntar_alvo(X: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    """Junta o alvo pelo ID (nunca pela posição, para não trocar linhas)."""
    col_id = next(c for c in y.columns if c.lower() == "id")
    col_alvo = next(c for c in y.columns if c != col_id)
    if y[col_id].duplicated().any():
        raise ValueError("ID repetido em y_train.csv")
    df = X.merge(
        y.rename(columns={col_id: "ID", col_alvo: "Arrest"})[["ID", "Arrest"]],
        on="ID", how="left", validate="one_to_one",
    )
    if df["Arrest"].isna().any():
        raise ValueError("há linhas de train.csv sem alvo em y_train.csv")
    df["Arrest"] = df["Arrest"].astype(bool)
    return df


def carregar_bruto_teste() -> pd.DataFrame:
    return _ler_csv("test.csv")


# ---------------------------------------------------------------------------
# Engenharia de atributos (linha a linha, sem alvo)
# ---------------------------------------------------------------------------
AUSENTE = "AUSENTE"

# categóricas de baixa/média cardinalidade
CATEGORICAS = ["iucr", "tipo", "local", "fbi", "distrito", "ala", "area", "beat"]
# alta cardinalidade ou interação: só entram codificadas pela média do alvo
ALTA_CARD = ["bloco", "iucr_local", "iucr_ano", "iucr_beat"]
BINARIAS = ["domestico", "minuto_zero", "meia_noite", "dia_um", "fim_semana",
            "coord_ausente"]
CICLICAS = ["hora_sen", "hora_cos", "dia_sen", "dia_cos", "mes_sen", "mes_cos"]
NUM_ARVORE = ["hora", "dia_semana", "mes", "ano", "dia_mes", "dia_ano",
              "latitude", "longitude"]
COORD = ["latitude", "longitude"]


def engenharia(df: pd.DataFrame) -> pd.DataFrame:
    """Transforma as colunas originais nos atributos usados pelos modelos.

    Ficam de fora, de propósito:
    - ID e Case Number: identificadores;
    - Location, X/Y Coordinate: repetem Latitude/Longitude;
    - Description: determinada pelo IUCR;
    - Year: igual ao ano de Date;
    - Updated On: registrada depois do fato (ver ablação em 05_analises.py).
    """
    dt = pd.to_datetime(df["Date"], format=FORMATO_DATA)
    out = pd.DataFrame(index=df.index)

    out["iucr"] = df["IUCR"].astype(str)
    out["tipo"] = df["Primary Type"].astype(str)
    out["local"] = df["Location Description"].fillna(AUSENTE).astype(str)
    out["fbi"] = df["FBI Code"].astype(str)
    for novo, orig in (("distrito", "District"), ("ala", "Ward"),
                       ("area", "Community Area"), ("beat", "Beat")):
        out[novo] = (df[orig].astype("string").str.replace(r"\.0$", "", regex=True)
                     .fillna(AUSENTE).astype(str))
    out["bloco"] = df["Block"].astype(str)

    out["hora"] = dt.dt.hour.astype("int16")
    out["dia_semana"] = dt.dt.dayofweek.astype("int16")
    out["mes"] = dt.dt.month.astype("int16")
    out["ano"] = dt.dt.year.astype("int16")
    out["dia_mes"] = dt.dt.day.astype("int16")
    out["dia_ano"] = dt.dt.dayofyear.astype("int16")
    for nome, valor, periodo in (("hora", dt.dt.hour + dt.dt.minute / 60, 24),
                                 ("dia", dt.dt.dayofweek, 7),
                                 ("mes", dt.dt.month - 1, 12)):
        out[f"{nome}_sen"] = np.sin(2 * np.pi * valor / periodo).astype("float32")
        out[f"{nome}_cos"] = np.cos(2 * np.pi * valor / periodo).astype("float32")

    out["domestico"] = df["Domestic"].astype("int8")
    out["minuto_zero"] = (dt.dt.minute == 0).astype("int8")
    out["meia_noite"] = ((dt.dt.hour == 0) & (dt.dt.minute <= 1)).astype("int8")
    out["dia_um"] = (dt.dt.day == 1).astype("int8")
    out["fim_semana"] = (dt.dt.dayofweek >= 5).astype("int8")

    # coordenada fora de Chicago (ex.: 36.6, -91.7) é erro de cadastro -> ausente
    lat, lon = df["Latitude"], df["Longitude"]
    valida = (lat.between(cfg.LAT_MIN, cfg.LAT_MAX)
              & lon.between(cfg.LON_MIN, cfg.LON_MAX))
    out["latitude"] = lat.where(valida).astype("float32")
    out["longitude"] = lon.where(valida).astype("float32")
    out["coord_ausente"] = (~valida).astype("int8")

    # interações (chaves de texto; viram número só na codificação pelo alvo)
    out["iucr_local"] = out["iucr"] + "|" + out["local"]
    out["iucr_ano"] = out["iucr"] + "|" + out["ano"].astype(str)
    out["iucr_beat"] = out["iucr"] + "|" + out["beat"]
    return out


def carregar_treino() -> tuple[pd.DataFrame, np.ndarray]:
    X, y = carregar_bruto_treino()
    return engenharia(X), y


# ---------------------------------------------------------------------------
# Pré-processadores (ajustados só com a parte de treino de cada divisão)
# ---------------------------------------------------------------------------
def _codificador_alvo() -> TargetEncoder:
    """Média do alvo com suavização e ajuste cruzado interno.

    No treino, cada linha é codificada com médias calculadas em OUTRAS dobras
    internas; assim o modelo não vê a própria resposta da linha.
    """
    return TargetEncoder(
        target_type="binary", smooth="auto",
        cv=StratifiedKFold(5, shuffle=True, random_state=cfg.SEED),
    )


def _float32(X):
    return X.astype(np.float32)


def pre_linear(min_frequency: int = 50, interacoes: bool = True) -> ColumnTransformer:
    """Para regressão logística e rede neural: one-hot + padronização."""
    ohe = OneHotEncoder(handle_unknown="infrequent_if_exist",
                        min_frequency=min_frequency, dtype=np.float32)
    blocos = [
        ("ohe", ohe, CATEGORICAS + ["hora", "ano"]),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              FunctionTransformer(_float32, feature_names_out="one-to-one")), COORD),
        ("bin", make_pipeline(StandardScaler(), FunctionTransformer(_float32, feature_names_out="one-to-one")),
         BINARIAS + CICLICAS),
    ]
    if interacoes:
        blocos.append(
            ("alvo", make_pipeline(_codificador_alvo(), StandardScaler(),
                                   FunctionTransformer(_float32, feature_names_out="one-to-one")), ALTA_CARD))
    return ColumnTransformer(blocos, sparse_threshold=1.0)


CAT_NATIVAS = ["tipo", "local", "fbi", "distrito", "ala", "area"]


def pre_arvore() -> ColumnTransformer:
    """Para floresta aleatória e gradient boosting: ordinal + média do alvo.

    Não há escala: árvores só usam a ordem dos valores. As primeiras colunas
    (CAT_NATIVAS) podem ser tratadas como categóricas nativas no boosting.
    """
    return ColumnTransformer(
        [
            ("cat", make_pipeline(
                OrdinalEncoder(handle_unknown="use_encoded_value",
                               unknown_value=np.nan, encoded_missing_value=np.nan),
                FunctionTransformer(_float32, feature_names_out="one-to-one")), CAT_NATIVAS),
            ("alvo", make_pipeline(_codificador_alvo(), FunctionTransformer(_float32, feature_names_out="one-to-one")),
             ["iucr", "beat"] + ALTA_CARD),
            ("num", FunctionTransformer(_float32, feature_names_out="one-to-one"), NUM_ARVORE + BINARIAS),
        ],
        sparse_threshold=0.0,
    )


NOMES_ARVORE = (CAT_NATIVAS + [f"{c} (média do alvo)" for c in ["iucr", "beat"] + ALTA_CARD]
                + NUM_ARVORE + BINARIAS)


# ---------------------------------------------------------------------------
# Protocolo
# ---------------------------------------------------------------------------
def dividir_protocolo(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Índices da parte de ajuste (20%) e da parte de comparação (80%)."""
    idx = np.arange(len(y))
    comparacao, ajuste = train_test_split(
        idx, test_size=cfg.FRACAO_AJUSTE, stratify=y, random_state=cfg.SEED)
    return np.sort(ajuste), np.sort(comparacao)


def folds_comparacao(y_comp: np.ndarray):
    skf = StratifiedKFold(cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED)
    return list(skf.split(np.zeros(len(y_comp)), y_comp))


def folds_ajuste(y_aj: np.ndarray):
    skf = StratifiedKFold(cfg.N_FOLDS_AJUSTE, shuffle=True, random_state=cfg.SEED)
    return list(skf.split(np.zeros(len(y_aj)), y_aj))
