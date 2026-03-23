import os
import csv
from datetime import datetime, timedelta

RAW_FILE = "data/raw-data(20 SATs).txt"
OUTPUT_FILE = "NOAA 19.csv"

TARGET_NORAD = "33591"  # NOAA-19


def parse_epoch(epoch_str):
    year = int(epoch_str[:2])
    year += 2000 if year < 57 else 1900
    day_of_year = float(epoch_str[2:])
    base_date = datetime(year, 1, 1)
    dt = base_date + timedelta(days=day_of_year - 1)
    return year, day_of_year, dt.date(), dt


def parse_bstar(bstar_str):
    bstar_str = bstar_str.strip()
    if not bstar_str or len(bstar_str) < 6:
        return 0.0
    mantissa = float("0." + bstar_str[:5])
    exponent = int(bstar_str[5:])
    return mantissa * (10**exponent)


rows = []

with open(RAW_FILE, "r") as f:
    lines = [l.strip() for l in f.readlines() if l.strip()]

i = 0
while i < len(lines) - 1:
    l1 = lines[i]
    l2 = lines[i + 1]

    if l1.startswith("1 ") and l2.startswith("2 "):
        norad_id = l1[2:7].strip()

        if norad_id == TARGET_NORAD:
            intl_designator = l1[9:17].strip()
            epoch_str = l1[18:32].strip()
            fd = float(l1[33:43].strip() or 0.0)
            bstar = parse_bstar(l1[53:61])

            epoch_year, epoch_day, date, dt = parse_epoch(epoch_str)

            inclination = float(l2[8:16])
            raan = float(l2[17:25])
            eccentricity = float("0." + l2[26:33])
            arg_perigee = float(l2[34:42])
            mean_anomaly = float(l2[43:51])
            mean_motion = float(l2[52:63])
            rev_num = int(l2[63:68])

            rows.append(
                [
                    norad_id,
                    "NOAA 19",
                    intl_designator,
                    date,
                    dt,
                    epoch_year,
                    epoch_day,
                    inclination,
                    raan,
                    eccentricity,
                    arg_perigee,
                    mean_anomaly,
                    mean_motion,
                    fd,
                    bstar,
                    rev_num,
                ]
            )
        i += 2
    else:
        i += 1

# Write CSV
with open(OUTPUT_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "norad_id",
            "name",
            "intl_designator",
            "date",
            "datetime",
            "epoch_year",
            "epoch_day",
            "inclination",
            "raan",
            "eccentricity",
            "arg_perigee",
            "mean_anomaly",
            "mean_motion",
            "first_derivative",
            "bstar_drag",
            "revolution_number",
        ]
    )
    writer.writerows(rows)

print(f"✅ NOAA-19 CSV created with {len(rows)} rows")
