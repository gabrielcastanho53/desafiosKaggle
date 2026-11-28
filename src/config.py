"""Configuração única do projeto: caminhos, semente e protocolo.

Todos os scripts importam daqui. Se um número do protocolo mudar, muda em um
lugar só e vale para todas as técnicas.
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DADOS = Path(os.environ.get("CHICAGO_DADOS", RAIZ / "dados"))  # CSVs do Kaggle (não entregues)
_SAIDA = Path(os.environ.get("CHICAGO_SAIDA", RAIZ))
RESULTADOS = _SAIDA / "resultados"   # números (json/csv) lidos pelo relatório
FIGURAS = _SAIDA / "figuras"
SUBMISSOES = _SAIDA / "submissoes"
CACHE = _SAIDA / ".cache"            # probabilidades fora da amostra e dados já lidos

for _p in (RESULTADOS, FIGURAS, SUBMISSOES, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# --- Protocolo de avaliação ------------------------------------------------
SEED = 42
FRACAO_AJUSTE = 0.20   # parte do treino usada SÓ para escolher hiperparâmetros
N_FOLDS_AJUSTE = 3     # validação cruzada dentro da parte de ajuste
N_FOLDS = 5            # validação cruzada que compara as técnicas (nos outros 80%)

# Núcleos usados nos modelos paralelos (None = todos)
N_JOBS = -1

# Limites geográficos de Chicago: coordenadas fora deles são erro de cadastro
LAT_MIN, LAT_MAX = 41.60, 42.05
LON_MIN, LON_MAX = -87.95, -87.50
