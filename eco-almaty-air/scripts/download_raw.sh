#!/usr/bin/env bash
# Download raw data into RAW_DIR (default ./raw). Needs curl and python3.
set -euo pipefail
RAW="${1:-raw}"; mkdir -p "$RAW/pm25" "$RAW/isd"
python3 "$(dirname "$0")/dl_pm25.py" "$RAW/pm25"
for y in 2020 2021 2022 2023 2024 2025; do
  curl -sSf -o "$RAW/isd/36870_$y.csv" "https://noaa-global-hourly-pds.s3.amazonaws.com/$y/36870099999.csv"
done
curl -sSf -o "$RAW/ghcn.csv" "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/KZ000036870.csv"
