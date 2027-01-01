"""Build Almaty air + weather dataset.
Usage: python build_dataset.py RAW_DIR OUT_DIR
RAW_DIR/pm25/*.csv.gz  - OpenAQ archive, location 8876 (US Embassy Almaty, PM2.5)
RAW_DIR/isd/36870_YYYY.csv - NOAA Global Hourly (ISD), station 36870 ALMATY
RAW_DIR/ghcn.csv - NOAA GHCN-Daily, station KZ000036870
"""
import sys, glob, os
import numpy as np, pandas as pd
raw, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
TZ = "Asia/Almaty"
BAD_Q = set("2367")

# ---------- PM2.5 ----------
pm = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{raw}/pm25/*.csv.gz"))])
pm["datetime_utc"] = pd.to_datetime(pm["datetime"], utc=True)
pm = pm.drop_duplicates("datetime_utc").sort_values("datetime_utc")
n_neg = int((pm["value"] < 0).sum())
pm["pm25"] = pm["value"].where(pm["value"] >= 0)
pmh = pm[["datetime_utc", "pm25"]].copy()
pmh["datetime_local"] = pmh["datetime_utc"].dt.tz_convert(TZ)
pmh = pmh[["datetime_utc", "datetime_local", "pm25"]]

# ---------- ISD weather (3-hourly) ----------
w = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(f"{raw}/isd/36870_*.csv"))])
w["datetime_utc"] = pd.to_datetime(w["DATE"]).dt.tz_localize("UTC")
w = w.drop_duplicates("datetime_utc").sort_values("datetime_utc").reset_index(drop=True)

def val_q(col, missing, scale):
    p = w[col].fillna("").str.split(",", expand=True)
    v = pd.to_numeric(p[0], errors="coerce")
    q = p[1].fillna("9")
    v = v.where((v.abs() != missing) & (~q.isin(BAD_Q)))
    return v / scale

w["temp_c"] = val_q("TMP", 9999, 10)
w["dewpoint_c"] = val_q("DEW", 9999, 10)
w["pressure_slp_hpa"] = val_q("SLP", 99999, 10)
wn = w["WND"].fillna("").str.split(",", expand=True)
d = pd.to_numeric(wn[0], errors="coerce"); s = pd.to_numeric(wn[3], errors="coerce")
dq, sq, typ = wn[1].fillna("9"), wn[4].fillna("9"), wn[2].fillna("9")
w["wind_speed_ms"] = (s.where((s != 9999) & ~sq.isin(BAD_Q))) / 10
w["wind_dir_deg"] = d.where((d != 999) & ~dq.isin(BAD_Q) & (typ != "C"))
w.loc[typ == "C", "wind_speed_ms"] = 0.0
vs = w["VIS"].fillna("").str.split(",", expand=True)
v = pd.to_numeric(vs[0], errors="coerce")
w["visibility_m"] = v.where((v != 999999) & ~vs[1].fillna("9").isin(BAD_Q))
aa = w["AA1"].fillna("").str.split(",", expand=True)
pr = pd.to_numeric(aa[1], errors="coerce") if 1 in aa else pd.Series(np.nan, index=w.index)
w["precip_mm_reported"] = (pr.where((pr != 9999) & ~aa[3].fillna("9").isin(BAD_Q))) / 10 if 3 in aa else np.nan
# relative humidity (Magnus formula)
a_, b_ = 17.625, 243.04
w["rel_humidity_pct"] = (100 * np.exp(a_ * w.dewpoint_c / (b_ + w.dewpoint_c)) / np.exp(a_ * w.temp_c / (b_ + w.temp_c))).round(1)
w["datetime_local"] = w["datetime_utc"].dt.tz_convert(TZ)
wcols = ["datetime_utc", "datetime_local", "temp_c", "dewpoint_c", "rel_humidity_pct", "wind_speed_ms",
         "wind_dir_deg", "pressure_slp_hpa", "visibility_m", "precip_mm_reported"]
w3 = w[wcols].copy()

# ---------- 3-hourly merged ----------
m3 = w3.merge(pmh[["datetime_utc", "pm25"]], on="datetime_utc", how="left")
m3 = m3[(m3.datetime_utc >= pmh.datetime_utc.min().floor("D"))]

# ---------- daily (local date) ----------
pmh["date"] = pmh["datetime_local"].dt.date
dpm = pmh.groupby("date").agg(pm25_mean=("pm25", "mean"), pm25_max=("pm25", "max"), pm25_hours=("pm25", "count"))
dpm.loc[dpm.pm25_hours < 18, "pm25_mean"] = np.nan  # need >=75% of hours
w3["date"] = w3["datetime_local"].dt.date
dw = w3.groupby("date").agg(temp_mean_c=("temp_c", "mean"), temp_min_c=("temp_c", "min"), temp_max_c=("temp_c", "max"),
                            rel_humidity_mean_pct=("rel_humidity_pct", "mean"), wind_speed_mean_ms=("wind_speed_ms", "mean"),
                            pressure_slp_mean_hpa=("pressure_slp_hpa", "mean"), visibility_min_m=("visibility_m", "min"),
                            precip_mm_reported=("precip_mm_reported", lambda x: x.sum(min_count=1)),
                            weather_obs=("temp_c", "count"))
dw.loc[dw.weather_obs < 6, ["temp_mean_c", "rel_humidity_mean_pct", "wind_speed_mean_ms", "pressure_slp_mean_hpa"]] = np.nan
g = pd.read_csv(f"{raw}/ghcn.csv", dtype={"DATE": str})
g = g[g.ELEMENT.isin(["TMAX", "TMIN", "TAVG"]) & g.Q_FLAG.isna()]
g["date"] = pd.to_datetime(g.DATE).dt.date
gd = g.pivot_table(index="date", columns="ELEMENT", values="DATA_VALUE") / 10
gd.columns = [f"ghcn_{c.lower()}_c" for c in gd.columns]
day = dpm.join(dw, how="outer").join(gd, how="left")
day = day[day.index >= pmh.date.min()]
day = day[day.index <= pmh.date.max()]
day.index = pd.to_datetime(day.index)
day["month"] = day.index.month
day["weekday"] = day.index.dayofweek  # 0 = Monday
day["above_who_24h"] = (day.pm25_mean > 15).where(day.pm25_mean.notna())  # WHO 2021 24-h guideline 15 ug/m3
day.index.name = "date"
for c in ("pm25_hours", "weather_obs"):
    day[c] = day[c].astype("Int64")
for c in day.columns:
    if day[c].dtype.kind == "f" and c not in ("above_who_24h",):
        day[c] = day[c].round(2)

fmt = "%Y-%m-%dT%H:%M:%S%z"
for df in (pmh, w3, m3):
    df["datetime_utc"] = df["datetime_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["datetime_local"] = pd.to_datetime(df["datetime_local"]).apply(lambda x: x.isoformat())
pmh.drop(columns="date").to_csv(f"{out}/almaty_pm25_hourly.csv", index=False)
w3.drop(columns="date").to_csv(f"{out}/almaty_weather_3h.csv", index=False)
m3.to_csv(f"{out}/almaty_air_weather_3h.csv", index=False)
day.to_csv(f"{out}/almaty_air_weather_daily.csv")
print("negatives removed:", n_neg)
print("pm hourly", len(pmh), pmh.datetime_utc.min(), pmh.datetime_utc.max(), "non-null", pmh.pm25.notna().sum())
print("weather 3h", len(w3), w3.datetime_utc.min(), w3.datetime_utc.max())
print("merged 3h", len(m3), "with pm", m3.pm25.notna().sum())
print("daily", len(day), "with pm25_mean", day.pm25_mean.notna().sum(), "with temp", day.temp_mean_c.notna().sum(), "with ghcn tavg", day.ghcn_tavg_c.notna().sum() if "ghcn_tavg_c" in day else None)
