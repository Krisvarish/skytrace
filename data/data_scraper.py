import os
import csv
from datetime import datetime, timedelta

RAW_FILE = "raw-data(20 SATs).txt"
OUTPUT_DIR = "train_dataset/"


def parse_epoch(epoch_str):
    epoch_str = epoch_str.strip()
    if not epoch_str or len(epoch_str) < 5:
        raise ValueError("Invalid epoch")

    year = int(epoch_str[:2])
    year += 2000 if year < 57 else 1900

    day_of_year = float(epoch_str[2:])

    base_date = datetime(year, 1, 1)
    dt = base_date + timedelta(days=day_of_year - 1)

    return year, day_of_year, dt.date(), dt


def parse_bstar(bstar_str):
    """
    Converts BSTAR string like '27794-3' to float
    """
    bstar_str = bstar_str.strip()
    if not bstar_str or len(bstar_str) < 6:
        return 0.0

    try:
        mantissa = float("0." + bstar_str[:5])
        exponent = int(bstar_str[5:])
        return mantissa * (10**exponent)
    except:
        return 0.0


current_sat = None
tle_buffer = []

with open(RAW_FILE, "r") as f:
    lines = [l.rstrip("\n") for l in f.readlines()]

for line in lines:
    line = line.strip()

    if line.startswith("0 "):
        current_sat = line[2:].strip()
        continue

    if not line:
        continue

    tle_buffer.append(line)

    if len(tle_buffer) < 2:
        continue

    l1, l2 = tle_buffer
    tle_buffer = []

    if not l1.startswith("1 ") or not l2.startswith("2 "):
        continue

    try:
        norad_id = l1[2:7].strip()
        intl_designator = l1[9:17].strip()

        epoch_str = l1[18:32].strip()
        if not epoch_str:
            continue

        epoch_year, epoch_day, date, dt = parse_epoch(epoch_str)

        fd_str = l1[33:43].strip()
        first_derivative = float(fd_str) if fd_str else 0.0

        bstar_raw = l1[53:61]
        bstar_drag = parse_bstar(bstar_raw)

        inclination = float(l2[8:16].strip())
        raan = float(l2[17:25].strip())
        eccentricity = float("0." + l2[26:33].strip())
        arg_perigee = float(l2[34:42].strip())
        mean_anomaly = float(l2[43:51].strip())
        mean_motion = float(l2[52:63].strip())
        revolution_number = int(l2[63:68].strip())

    except Exception:
        continue

    csv_path = os.path.join(OUTPUT_DIR, f"{current_sat}.csv")
    file_exists = os.path.isfile(csv_path)

    with open(csv_path, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)

        if not file_exists:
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

        writer.writerow(
            [
                norad_id,
                current_sat,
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
                first_derivative,
                bstar_drag,
                revolution_number,
            ]
        )

print("TLE parsing complete. CSV files generated successfully.")
