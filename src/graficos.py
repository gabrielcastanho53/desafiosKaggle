"""Estilo único dos gráficos (mesmas cores e fontes em todas as figuras)."""
import locale

import matplotlib

matplotlib.use("Agg")
try:  # eixos com vírgula decimal (padrão brasileiro)
    locale.setlocale(locale.LC_NUMERIC, "pt_BR.UTF-8")
    _USA_LOCALE = True
except locale.Error:
    _USA_LOCALE = False
import matplotlib.pyplot as plt  # noqa: E402

from . import config as cfg  # noqa: E402

# Paleta categórica (ordem fixa; cada técnica tem sempre a mesma cor)
AZUL, LARANJA, AQUA, AMARELO, MAGENTA, VERDE, VIOLETA, VERMELHO = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
CINZA = "#8d8c87"
TEXTO, TEXTO2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"

COR_TECNICA = {
    "baseline": CINZA, "regra_iucr": "#b9b8b2", "logistica": AZUL, "mlp": LARANJA,
    "floresta": AQUA, "boosting": VIOLETA, "stacking": MAGENTA,
}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO2, "axes.titlecolor": TEXTO,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "text.color": TEXTO,
    "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2,
    "axes.formatter.use_locale": _USA_LOCALE,
})


def salvar(fig, nome: str) -> None:
    fig.savefig(cfg.FIGURAS / f"{nome}.png")
    plt.close(fig)
