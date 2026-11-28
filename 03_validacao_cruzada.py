"""03 — Comparação das técnicas sob o MESMO protocolo.

Validação cruzada estratificada de 5 dobras (semente 42) na parte de
comparação (80% do train.csv, que não foi usada no ajuste). Cada técnica usa
os hiperparâmetros escolhidos em 02_ajuste_hiperparametros.py.

Saídas: resultados/cv_<técnica>.json e .cache/oof_<técnica>.npy
Executar:  python 03_validacao_cruzada.py [baseline,regra_iucr,logistica,mlp,floresta,boosting]
"""
import json
import sys
from functools import partial

from src import config as cfg
from src import dados, modelos
from src.avaliacao import avaliar_cv

X, y = dados.carregar_treino()
_, idx_comp = dados.dividir_protocolo(y)
Xc, yc = X.iloc[idx_comp].reset_index(drop=True), y[idx_comp]
folds = dados.folds_comparacao(yc)
hp = json.loads((cfg.RESULTADOS / "hiperparametros.json").read_text())
print(f"parte de comparação: {len(yc)} linhas; {cfg.N_FOLDS} dobras")

pedidas = (sys.argv[1].split(",") if len(sys.argv) > 1 else
           ["baseline", "regra_iucr", "logistica", "boosting", "floresta", "mlp"])
for nome in pedidas:
    params = hp.get(nome, {}).get("params", {})
    construtor = partial(modelos.CONSTRUTORES[nome], **params)
    r = avaliar_cv(nome, construtor, Xc, yc, folds)
    print(f"==> {nome}: treino {r['acuracia_treino_media']:.5f} | validação "
          f"{r['acuracia_val_media']:.5f} ± {r['acuracia_val_dp']:.5f} | "
          f"{r['tempo_treino_medio_s']:.1f}s por dobra", flush=True)
