"""Шаг 1. Загрузка и очистка данных, проверка пропусков и выбросов.

Запуск: python src/load_data.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Физически возможные пределы. Всё, что вне их, считаем ошибкой прибора.
LIMITS = {
    "pm25_mean": (0, 1000),
    "pm25_max": (0, 1000),
    "temp_mean_c": (-45, 50),
    "rel_humidity_mean_pct": (0, 100),
    "wind_speed_mean_ms": (0, 50),
    "precip_mm_reported": (0, 200),
}

SEASONS = {12: "Зима", 1: "Зима", 2: "Зима", 3: "Весна", 4: "Весна", 5: "Весна",
           6: "Лето", 7: "Лето", 8: "Лето", 9: "Осень", 10: "Осень", 11: "Осень"}
SEASON_ORDER = ["Зима", "Весна", "Лето", "Осень"]


def load_daily():
    """Суточная таблица: PM2.5, погода и календарь."""
    df = pd.read_csv(DATA / "almaty_air_weather_daily.csv", parse_dates=["date"])
    df = df.drop_duplicates("date").set_index("date").sort_index()

    # В файле нет нескольких дат. Добавляем их пустыми строками,
    # чтобы «следующая строка» всегда означала «завтра» (важно для модели).
    df = df.asfreq("D")

    # Значения вне физических пределов заменяем на пропуск.
    for col, (low, high) in LIMITS.items():
        df[col] = df[col].where(df[col].between(low, high))

    # Станция сообщает осадки не каждый день. Если погода за день есть, а осадков
    # нет, считаем день сухим. Это допущение, оно описано в README.
    has_weather = df["temp_mean_c"].notna()
    df["precip_mm"] = df["precip_mm_reported"].mask(
        df["precip_mm_reported"].isna() & has_weather, 0)

    df["month"] = df.index.month
    df["season"] = df["month"].map(SEASONS)
    return df


def load_hourly():
    """Почасовой PM2.5 с местным временем."""
    df = pd.read_csv(DATA / "almaty_pm25_hourly.csv")
    df = df.drop_duplicates("datetime_utc")
    # Берём местное время без смещения: в 2024 году оно сменилось с +06 на +05.
    df["time"] = pd.to_datetime(df["datetime_local"].str[:19])
    df["pm25"] = df["pm25"].where(df["pm25"].between(0, 1000))
    df["hour"] = df["time"].dt.hour
    df["season"] = df["time"].dt.month.map(SEASONS)
    return df


def find_spikes(hourly):
    """Одиночные пики: час в 4 раза и на 100 µg/m³ выше медианы соседних часов."""
    pm = hourly.set_index("time")["pm25"]
    around = pm.rolling(5, center=True, min_periods=3).median()
    is_spike = (pm > 4 * around) & (pm - around > 100)
    return pd.DataFrame({"pm25": pm[is_spike], "медиана рядом": around[is_spike]})


def main():
    daily, hourly = load_daily(), load_hourly()
    print(f"Суточные данные: {len(daily)} дней, "
          f"{daily.index.min():%d.%m.%Y} – {daily.index.max():%d.%m.%Y}")

    print("\nПропуски по колонкам, % дней:")
    cols = ["pm25_mean", "temp_mean_c", "rel_humidity_mean_pct",
            "wind_speed_mean_ms", "precip_mm_reported"]
    print((daily[cols].isna().mean() * 100).round(1).to_string())

    print("\nСколько дней с PM2.5 есть в каждом месяце:")
    print(daily.groupby([daily.index.year, "month"])["pm25_mean"].count()
          .unstack(fill_value=0).to_string())

    # Правило 1,5 межквартильных размахов (IQR), отдельно для каждого сезона:
    # иначе почти вся обычная зима выглядела бы выбросом.
    print("\nВыбросы PM2.5 по правилу 1,5·IQR внутри сезона:")
    for season in SEASON_ORDER:
        pm = daily.loc[daily["season"] == season, "pm25_mean"].dropna()
        q1, q3 = pm.quantile([0.25, 0.75])
        limit = q3 + 1.5 * (q3 - q1)
        print(f"  {season}: {(pm > limit).sum()} из {len(pm)} дней выше {limit:.0f} µg/m³")

    print("\nОдиночные часовые пики (оставлены в данных):")
    print(find_spikes(hourly).to_string())


if __name__ == "__main__":
    main()
