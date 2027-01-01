"""Шаг 2. Как PM2.5 меняется по месяцам, сезонам и часам суток.

Запуск: python src/plot_pm25.py
"""
import matplotlib.pyplot as plt
import numpy as np

from load_data import SEASON_ORDER, load_daily, load_hourly
from style import BLUE, GRAY, ORANGE, WHO_LIMIT, save, who_line

MONTHS = ["янв", "фев", "мар", "апр", "май", "июн",
          "июл", "авг", "сен", "окт", "ноя", "дек"]


def plot_months(daily):
    """Среднее PM2.5 для каждого месяца."""
    mean = daily.groupby("month")["pm25_mean"].mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(MONTHS, mean, color=BLUE, width=0.7)
    ax.bar_label(bars, fmt="%.0f", padding=-15, color="white", fontweight="bold")
    who_line(ax)
    ax.set_ylim(0, 75)
    ax.grid(axis="x", visible=False)
    ax.set_title("PM2.5 по месяцам, 2020–2025")
    ax.set_ylabel("Среднее PM2.5, µg/m³")
    ax.legend(loc="upper center")
    save(fig, "01_pm25_by_month.png")
    return mean


def plot_seasons(daily):
    """Разброс суточных значений в каждом сезоне."""
    groups = [daily.loc[daily["season"] == s, "pm25_mean"].dropna() for s in SEASON_ORDER]
    labels = [f"{s}\n(дней: {len(g)})" for s, g in zip(SEASON_ORDER, groups)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot(groups, tick_labels=labels, widths=0.5, patch_artist=True,
               boxprops={"facecolor": BLUE, "alpha": 0.35, "edgecolor": BLUE},
               medianprops={"color": "#191919", "linewidth": 2},
               whiskerprops={"color": BLUE}, capprops={"color": BLUE},
               flierprops={"marker": "o", "markersize": 4, "alpha": 0.4,
                           "markerfacecolor": BLUE, "markeredgecolor": "none"})
    who_line(ax)
    ax.grid(axis="x", visible=False)
    ax.set_title("Суточный PM2.5 по сезонам")
    ax.set_ylabel("PM2.5 за сутки, µg/m³")
    ax.legend(loc="upper right")
    save(fig, "02_pm25_by_season.png")


def plot_hours(hourly):
    """Средний суточный ход за весь год."""
    mean = hourly.groupby("hour")["pm25"].mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(mean.index, mean, color=BLUE, linewidth=2)
    ax.set_ylim(0)
    ax.set_xticks(range(0, 24, 3))
    ax.set_title("PM2.5 по часам суток, все сезоны")
    ax.set_xlabel("Час, местное время")
    ax.set_ylabel("Среднее PM2.5, µg/m³")
    save(fig, "03_pm25_by_hour.png")
    return mean


def plot_winter_summer(daily, hourly):
    """Зима против лета: слева суточный ход, справа распределение дней."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))
    bins = np.arange(0, 240, 10)
    for season, color in [("Зима", BLUE), ("Лето", ORANGE)]:
        by_hour = hourly[hourly["season"] == season].groupby("hour")["pm25"].mean()
        left.plot(by_hour.index, by_hour, color=color, linewidth=2, label=season)

        days = daily.loc[daily["season"] == season, "pm25_mean"].dropna()
        # Доля дней, а не их число: зимних и летних дней разное количество.
        right.hist(days, bins=bins, weights=np.full(len(days), 100 / len(days)),
                   color=color, alpha=0.65, edgecolor="white", label=season)

    left.set_ylim(0)
    left.set_xticks(range(0, 24, 3))
    left.set_title("Суточный ход")
    left.set_xlabel("Час, местное время")
    left.set_ylabel("Среднее PM2.5, µg/m³")
    left.legend(loc="center right")

    right.axvline(WHO_LIMIT, color=GRAY, linestyle="--", linewidth=1.2,
                  label=f"Ориентир ВОЗ, {WHO_LIMIT} µg/m³")
    right.set_title("Сколько дней с каким уровнем")
    right.set_xlabel("PM2.5 за сутки, µg/m³")
    right.set_ylabel("Доля дней сезона, %")
    right.legend()
    fig.tight_layout()
    save(fig, "04_winter_vs_summer.png")


def main():
    daily, hourly = load_daily(), load_hourly()
    months = plot_months(daily)
    plot_seasons(daily)
    hours = plot_hours(hourly)
    plot_winter_summer(daily, hourly)

    print("\nСреднее по месяцам:\n" + months.round(1).to_string())
    stats = daily.groupby("season")["pm25_mean"].agg(["mean", "median", "max", "count"])
    valid = daily.dropna(subset=["pm25_mean"])
    above = valid["pm25_mean"] > WHO_LIMIT
    stats["дней выше ВОЗ, %"] = above.groupby(valid["season"]).mean() * 100
    print("\nПо сезонам:\n" + stats.loc[SEASON_ORDER].round(1).to_string())
    print(f"Весь период: {above.mean() * 100:.0f}% дней выше ориентира ВОЗ")
    print(f"\nПо часам: минимум в {hours.idxmin()}:00 ({hours.min():.0f}), "
          f"максимум в {hours.idxmax()}:00 ({hours.max():.0f})")
    for season in ["Зима", "Лето"]:
        h = hourly[hourly["season"] == season].groupby("hour")["pm25"].mean()
        print(f"{season}: минимум в {h.idxmin()}:00 ({h.min():.0f}), "
              f"максимум в {h.idxmax()}:00 ({h.max():.0f})")


if __name__ == "__main__":
    main()
