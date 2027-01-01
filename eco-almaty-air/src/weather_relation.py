"""Шаг 3. Связь суточного PM2.5 с погодой.

Запуск: python src/weather_relation.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_data import SEASON_ORDER, load_daily
from style import BLUE, GRAY, ORANGE, save

WEATHER = {
    "temp_mean_c": "Температура, °C",
    "wind_speed_mean_ms": "Ветер, м/с",
    "rel_humidity_mean_pct": "Влажность, %",
    "precip_mm": "Осадки, мм",
}


def correlations(daily):
    """Корреляция Спирмена PM2.5 с погодой: за весь год и внутри сезонов.

    Спирмен сравнивает порядок значений, поэтому редкие пики его не искажают.
    """
    table = {"Весь год": daily[list(WEATHER)].corrwith(daily["pm25_mean"], method="spearman")}
    for season in SEASON_ORDER:
        part = daily[daily["season"] == season]
        table[season] = part[list(WEATHER)].corrwith(part["pm25_mean"], method="spearman")
    return pd.DataFrame(table).rename(index=WEATHER)


def plot_scatter(daily):
    """Каждая точка — один день. Чёрная линия — медиана по группам дней."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for ax, (col, title) in zip(axes.flat, WEATHER.items()):
        for season, color in [(None, "#bbbbbb"), ("Лето", ORANGE), ("Зима", BLUE)]:
            if season is None:
                part = daily[daily["season"].isin(["Весна", "Осень"])]
            else:
                part = daily[daily["season"] == season]
            ax.scatter(part[col], part["pm25_mean"], s=14, alpha=0.5, color=color,
                       edgecolor="none", label=season or "Весна и осень")
        if col == "precip_mm":
            groups = pd.cut(daily[col], [-0.1, 0, 2, 5, 10, 40])
        else:
            groups = pd.qcut(daily[col], 8, duplicates="drop")
        line = daily.groupby(groups, observed=True)[[col, "pm25_mean"]].median()
        ax.plot(line[col], line["pm25_mean"], color="#191919", linewidth=2, label="Медиана")
        ax.set_title(title)
    for ax in axes[:, 0]:
        ax.set_ylabel("PM2.5 за сутки, µg/m³")
    axes[0, 1].legend(loc="upper right", markerscale=2)
    fig.tight_layout()
    save(fig, "05_pm25_vs_weather.png")


def plot_correlations(table):
    """Сравнение силы связи за весь год и только зимой."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    y = np.arange(len(table))
    for shift, col, color in [(-0.2, "Весь год", GRAY), (0.2, "Зима", BLUE)]:
        bars = ax.barh(y + shift, table[col], height=0.36, color=color, label=col)
        ax.bar_label(bars, fmt="%+.2f", padding=4, color=GRAY)
    ax.axvline(0, color="#191919", linewidth=1)
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.grid(axis="y", visible=False)
    ax.set_title("Связь PM2.5 с погодой: весь год и только зима")
    ax.set_xlabel("Корреляция Спирмена (−1 … +1, 0 — связи нет)")
    ax.legend(loc="lower right")
    save(fig, "06_correlations.png")


def winter_groups(daily):
    """Зимние дни по группам: наглядная проверка корреляций."""
    w = daily[(daily["season"] == "Зима") & daily["pm25_mean"].notna()]
    groups = {
        "холоднее −5 °C": w["temp_mean_c"] < -5,
        "от −5 до 0 °C": w["temp_mean_c"].between(-5, 0, inclusive="left"),
        "0 °C и теплее": w["temp_mean_c"] >= 0,
        "ветер меньше 0,3 м/с": w["wind_speed_mean_ms"] < 0.3,
        "ветер 0,6 м/с и больше": w["wind_speed_mean_ms"] >= 0.6,
        "без осадков": w["precip_mm"] == 0,
        "осадки 2 мм и больше": w["precip_mm"] >= 2,
    }
    return pd.DataFrame({name: {"дней": mask.sum(), "среднее PM2.5": w.loc[mask, "pm25_mean"].mean()}
                         for name, mask in groups.items()}).T


def main():
    daily = load_daily()
    # Оставляем дни, где есть и PM2.5, и погода.
    daily = daily.dropna(subset=["pm25_mean", *WEATHER])
    table = correlations(daily)
    plot_scatter(daily)
    plot_correlations(table)
    print(f"\nДней с PM2.5 и погодой: {len(daily)}")
    print("\nКорреляция Спирмена:\n" + table.round(2).to_string())
    print("\nЗимние дни:\n" + winter_groups(daily).round(0).astype(int).to_string())


if __name__ == "__main__":
    main()
