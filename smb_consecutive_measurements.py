# -*- coding: utf-8 -*-
"""
SMB: find series of consecutive measurements (e.g. stake or weather-station records).

Input : SUMup_2026_SMB_greenland.nc, loaded with sumup_io.load().
Does  : for each source and measurement name with at least 5 measurements, sorts them by
        start_date and splits them into runs where each start_date equals the previous
        end_date; prints, for every run of 2 or more, its first start date, last end date,
        number of measurements and mean smb (m w.e. per measurement), and collects the runs
        in the DataFrame `runs`.

@author: bav@geus.dk
"""
import pandas as pd
from sumup_io import load

df = load("SMB", "greenland")
df = df.dropna(subset=["start_date", "end_date"])  # runs need dates, not only years

runs = []
# groupby splits the table once: much faster than filtering it for each of the names
for (ref_key, name_key), group in df.groupby(["reference_key", "name_key"], sort=False):
    if len(group) < 5:
        continue
    group = group.sort_values("start_date")
    run_id = (group.start_date != group.end_date.shift()).cumsum()
    for _, run in group.groupby(run_id):
        if len(run) < 2:
            continue
        runs.append({"reference_short": run.reference_short.iloc[0],
                     "name": run["name"].iloc[0],
                     "first_start_date": run.start_date.min(),
                     "last_end_date": run.end_date.max(),
                     "number_of_measurements": len(run),
                     "mean_smb": run.smb.mean()})

runs = pd.DataFrame(runs)
pd.set_option("display.width", 200)
print(runs.to_string(max_rows=60))
# runs.to_csv("smb_consecutive_measurements.csv", index=False)
