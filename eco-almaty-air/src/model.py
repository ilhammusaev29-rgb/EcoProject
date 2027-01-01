"""Шаг 4. Простая модель: PM2.5 на завтра по погоде.

Запуск: python src/model.py
"""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from load_data import load_daily
from style import BLUE, save

# Всё до этой даты — обучение, после — проверка. Делим по времени, а не случайно:
# соседние дни похожи, и случайное деление завысило бы оценку.
TEST_START = "2024-09-01"

WEATHER = ["temp_mean_c", "temp_min_c", "wind_speed_mean_ms",
           "rel_humidity_mean_pct", "pressure_slp_mean_hpa", "precip_mm"]
SEASON = ["year_sin", "year_cos"]


def make_table(daily):
    """Признаки известны сегодня, цель — PM2.5 завтра."""
    df = daily.copy()
    df["target"] = df["pm25_mean"].shift(-1)

    # День года в виде точки на круге: 31 декабря и 1 января оказываются рядом.
    angle = 2 * np.pi * df.index.day_of_year / 365.25
    df["year_sin"], df["year_cos"] = np.sin(angle), np.cos(angle)
    # Один набор дней для всех вариантов, чтобы сравнение было честным.
    return df.dropna(subset=["target", "pm25_mean", *WEATHER])


def choose_model(train, features):
    """Выбирает модель только по обучающим данным, не глядя на проверочный год."""
    models = {
        "линейная регрессия": LinearRegression(),
        "случайный лес": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, random_state=42),
    }
    cv_mae = {name: -cross_val_score(model, train[features], train["target"],
                                     cv=TimeSeriesSplit(5),
                                     scoring="neg_mean_absolute_error").mean()
              for name, model in models.items()}
    best = min(cv_mae, key=cv_mae.get)
    print("  MAE на кросс-валидации:", {k: round(float(v), 1) for k, v in cv_mae.items()}, "→", best)
    return best, models[best].fit(train[features], train["target"])


def score(y_true, y_pred):
    winter = y_true.index.month.isin([12, 1, 2])
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "R²": r2_score(y_true, y_pred),
            "MAE зимой": mean_absolute_error(y_true[winter], y_pred[winter])}


def plot_forecast(test, pred):
    """Прогноз и факт на проверочном периоде."""
    # asfreq оставляет разрывы там, где данных нет, вместо соединения их линией.
    days = test.index + pd.Timedelta(days=1)  # дата, на которую сделан прогноз
    fact = pd.Series(test["target"].values, index=days).asfreq("D")
    forecast = pd.Series(pred, index=days).asfreq("D")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(fact.index, fact, color="#999999", linewidth=1.6, label="Факт")
    ax.plot(forecast.index, forecast, color=BLUE, linewidth=2, label="Прогноз по погоде")
    ax.set_ylim(0)
    ax.set_title("PM2.5 на следующий день: прогноз по погоде и факт")
    ax.set_ylabel("PM2.5 за сутки, µg/m³")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    ax.legend()
    save(fig, "07_model_forecast.png")


def main():
    df = make_table(load_daily())
    train, test = df[df.index < TEST_START], df[df.index >= TEST_START]
    # У последнего дня обучения цель — уже первый день проверки. Убираем его.
    train = train[train.index < pd.Timestamp(TEST_START) - pd.Timedelta(days=1)]
    print(f"Обучение: {len(train)} дней, проверка: {len(test)} дней "
          f"({test.index.min():%d.%m.%Y} – {test.index.max():%d.%m.%Y})")

    results = {}
    # Два простых правила, которые модель должна обогнать.
    month_mean = train.groupby("month")["target"].mean()
    results["Правило: среднее за месяц"] = score(test["target"], test["month"].map(month_mean))
    results["Правило: завтра как сегодня"] = score(test["target"], test["pm25_mean"])

    variants = {
        "Погода": WEATHER + SEASON,
        "Погода + PM2.5 сегодня": WEATHER + SEASON + ["pm25_mean"],
    }
    for title, features in variants.items():
        print(f"\n{title}:")
        name, model = choose_model(train, features)
        pred = np.clip(model.predict(test[features]), 0, None)  # PM2.5 не бывает меньше нуля
        results[f"{title} ({name})"] = score(test["target"], pred)
        if title == "Погода":
            plot_forecast(test, pred)

    print("\nОшибка на проверочном периоде, µg/m³:")
    print(pd.DataFrame(results).T.round(2).to_string())


if __name__ == "__main__":
    main()
