# Previsão de prisões — Chicago Crimes (Banana #2)

Trabalho prático de Machine Learning (UPF) — Gabriel Castanho da Rosa e Mariane.

Desafio: <https://www.kaggle.com/competitions/chicagocrimesbanana> (classificação binária do
alvo `Arrest`, métrica oficial **acurácia**, submissão tardia).

Comparamos, sob o mesmo protocolo, dois baselines (classe majoritária e regra por IUCR),
regressão logística, rede neural (MLP), floresta aleatória, gradient boosting por histogramas
e um stacking das quatro técnicas.

## Dados (não incluídos)

Baixe os arquivos na aba *Data* do desafio (é preciso aceitar as regras) e coloque os quatro
CSVs em `dados/`:

```
dados/train.csv  dados/y_train.csv  dados/test.csv  dados/y_test_mock.csv
```

## Instalação

Python 3.12. Em um ambiente virtual:

```bash
pip install -r requirements.txt
```

O `typst` (incluído no requirements) só é usado para gerar o PDF do relatório.

## Ordem de execução

| Passo | Arquivo | O que faz | Tempo* |
|---|---|---|---|
| 1 | `01_eda.py` | Análise exploratória: figuras `figuras/eda_*` e `resultados/eda.json` | 1 min |
| 2 | `02_ajuste_hiperparametros.py` | Busca de hiperparâmetros só na parte de ajuste (20% do treino) | 28 min |
| 3 | `03_validacao_cruzada.py` | Validação cruzada de 5 dobras (80% restantes), mesmas dobras para todos | 70 min |
| 4 | `04_submissoes.py` | Modelos finais em 100% do treino, stacking e `submissoes/*.csv` | 40 min |
| 5 | `05_analises.py` | Curvas de aprendizado, épocas da MLP, importância, ablação, validação temporal, McNemar | 2 h 15 min |
| 6 | `06_figuras.py` | Figuras e `resultados/tabela_comparacao.csv` | 1 min |
| 7 | `07_relatorio.py` | Gera `ML_Kaggle_CastanhoDaRosa_Mariane.pdf` a partir de `resultados/` | 10 s |

\* Intel Core i7-9750H, 16 GB de RAM, sem GPU.

A versão editável em Word é gerada a partir do mesmo texto com
`node relatorio/para_docx.js . ML_Kaggle_CastanhoDaRosa_Mariane.docx` (requer Node.js e
`npm install docx`; rode depois do passo 7).

Cada script aceita uma lista de técnicas para rodar só parte, por exemplo
`python 03_validacao_cruzada.py boosting,floresta`.

## Reprodutibilidade

- Semente única `SEED = 42` em `src/config.py`, usada na divisão ajuste/comparação, nas dobras,
  na codificação pela média do alvo e em todos os modelos.
- Todo pré-processamento que aprende com os dados fica dentro de um `Pipeline` do scikit-learn,
  ajustado só com a parte de treino de cada divisão.
- Todos os números do relatório são lidos dos arquivos de `resultados/`; nenhum é digitado à mão.

## Estrutura

```
src/config.py      caminhos, semente e parâmetros do protocolo
src/dados.py       leitura, engenharia de atributos, pré-processadores, divisões
src/modelos.py     construtores das técnicas (Pipeline completo) e a regra por IUCR
src/avaliacao.py   métricas e validação cruzada
src/graficos.py    estilo único das figuras
relatorio/modelo.typ       texto do relatório com marcadores «nome»
relatorio/dados_dupla.json nomes, matrículas e links da dupla
relatorio/para_docx.js     converte o relatório para Word (.docx)
resultados/        números (json/csv) produzidos pelos scripts
figuras/           figuras (png) produzidas pelos scripts
submissoes/        arquivos enviados ao Kaggle
```

## Pontuações do Kaggle

Depois de submeter, registre as pontuações em `resultados/kaggle.json` e rode
`python 06_figuras.py && python 07_relatorio.py`:

```json
{
  "boosting": {"publico": 0.0, "privado": 0.0, "data": "dd/mm/aaaa"}
}
```

(troque os zeros e a data pelos valores mostrados no Kaggle; um campo zerado aparece como
"pendente" no PDF).

As chaves são `baseline`, `regra_iucr`, `logistica`, `mlp`, `floresta`, `boosting` e `stacking`.
A captura de tela da página *My Submissions* vai em `figuras/kaggle_my_submissions.png`.

## Código de terceiros e IA

Nenhum notebook público ou tutorial foi copiado. O uso de IA generativa está declarado no
Apêndice C do relatório.

## Pacote de entrega

```bash
zip -r ML_Kaggle_CastanhoDaRosa_Mariane.zip README.md requirements.txt 0*.py src relatorio resultados figuras submissoes roteiro_video.md -x "*/__pycache__/*" "relatorio/relatorio.typ"
```
