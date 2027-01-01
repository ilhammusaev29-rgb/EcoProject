"""Общий стиль графиков: цвета, сетка, сохранение."""
import matplotlib

matplotlib.use("Agg")  # рисуем сразу в файл, без окна
import matplotlib.pyplot as plt

from load_data import ROOT

FIGURES = ROOT / "figures"

BLUE = "#257de0"    # зима и основной цвет
ORANGE = "#f47230"  # лето
GRAY = "#666666"    # подписи и вспомогательные линии

WHO_LIMIT = 15  # суточный ориентир ВОЗ для PM2.5, µg/m³

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e8e8e8",
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "legend.frameon": False,
})


def save(fig, name):
    """Сохраняет график в figures/."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("сохранён", f"figures/{name}")


def who_line(ax):
    """Пунктир на уровне ориентира ВОЗ."""
    ax.axhline(WHO_LIMIT, color=GRAY, linestyle="--", linewidth=1.2,
               label=f"Ориентир ВОЗ, {WHO_LIMIT} µg/m³ за сутки")
