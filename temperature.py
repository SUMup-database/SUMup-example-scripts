# -*- coding: utf-8 -*-
"""
Temperature: read and explore the SUMup 2026 subsurface temperature of Greenland.

Input : SUMup_2026_temperature_greenland.nc, or the CSV release (fmt = "csv"), loaded with
        sumup_io.load(): one row per reading with name, method, reference_short, reference,
        bibtex_key, timestamp, latitude, longitude, elevation, depth [m],
        temperature [deg C], duration, error.
Does  : maps all sites (lat/lon and EPSG:3413); selects the sites within 20 km of a target
        (Camp Century, DYE-2...) and plots their temperature against time, as a time-depth
        section and as profiles on two dates; interpolates every profile to 20 m depth and
        plots the series with its linear trend (deg C per decade).

Cells (# %%) are meant to be run one at a time (Spyder, VS Code, Jupyter); run from
this folder (maps read ancil/). @author: bav@geus.dk
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sumup_io import load, sites, within

fmt = "netcdf"  # or "csv"
df = load("temperature", "greenland", fmt)
site_table = sites(df)  # one row per station / borehole and position
print(f"{len(df):,} temperature readings at {len(site_table):,} positions "
      f"from {df.reference_short.nunique()} sources")

# %% map of all sites (EPSG:4326)
import geopandas as gpd

ice = gpd.read_file("ancil/greenland_ice_3413.shp")
land = gpd.read_file("ancil/greenland_land_3413.shp")
ax = land.to_crs(4326).plot()
ice.to_crs(4326).plot(ax=ax, color="lightblue")
ax.plot(site_table.longitude, site_table.latitude, "k.", ms=2)

# %% map in polar stereographic projection (EPSG:3413)
# (PROMICE stations have one row per GPS position: one row per name is enough for a map)
one_per_name = sites(df, by=["name_key"])
gdf = gpd.GeoDataFrame(one_per_name,
                       geometry=gpd.points_from_xy(one_per_name.longitude, one_per_name.latitude),
                       crs=4326).to_crs(3413)
ax = land.plot()
ice.plot(ax=ax, color="lightblue")
gdf.plot(ax=ax, color="k", marker=".", markersize=4)
ax.set_axis_off()

# %% sites near a target
target, (lat0, lon0) = "Camp Century", (77.1667, -61.1333)
# other site: DYE-2 (66.4823, -46.2933)
radius_km = 20
near = within(site_table, lat0, lon0, radius_km)
print(near.drop_duplicates("name_key")[["name", "reference_short", "distance_km", "n_rows",
                                        "first", "last"]])
sel = df.loc[df.name_key.isin(near.name_key)]

ax = site_table.plot.scatter(x="longitude", y="latitude", s=2, label="all sites")
ax.plot(lon0, lat0, "^", color="tab:red", label="target")
ax.plot(near.longitude, near.latitude, "d", color="tab:orange", label="selected")
ax.legend()

# %% temperature against time, one colour per source
fig, ax = plt.subplots(figsize=(10, 5))
cmap = plt.get_cmap("tab10")
for i, (ref, d) in enumerate(sel.groupby("reference_short", observed=True)):
    ax.plot(d.timestamp, d.temperature, ".", color=cmap(i % 10), alpha=0.5, label=ref)
ax.set_ylabel("temperature (°C)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), title="Sources:", fontsize=8)
ax.set_title(f"Observations within {radius_km} km of {target}")
fig.tight_layout()

# %% time-depth section
fig, ax = plt.subplots(figsize=(10, 5))
sc = ax.scatter(sel.timestamp, sel.depth, 20, sel.temperature, cmap="viridis")
ax.invert_yaxis()
ax.set_ylabel("depth (m)")
plt.colorbar(sc, label="temperature (°C)")
ax.grid()
ax.set_title(f"Observations within {radius_km} km of {target}")

# %% profiles on given dates
fig, ax = plt.subplots(figsize=(4, 6))
for date in ["2017-09-01", "2026-09-01"]:
    d = sel.loc[sel.timestamp == pd.Timestamp(date)].sort_values("depth")
    ax.plot(d.temperature, d.depth, "o-", label=date)
ax.set_ylim(70, 0)
ax.set_xlabel("temperature (°C)")
ax.set_ylabel("depth (m)")
ax.grid()
ax.legend()

# %% temperature interpolated at a fixed depth
target_depth = 20  # m


def at_depth(profile):
    """Linear interpolation of one profile (one name, one timestamp) at target_depth;
    NaN when the profile does not reach above and below it."""
    p = profile.dropna(subset=["depth", "temperature"]).sort_values("depth")
    if len(p) < 2 or not (p.depth.iloc[0] <= target_depth <= p.depth.iloc[-1]):
        return np.nan
    return np.interp(target_depth, p.depth, p.temperature)


t_at_depth = (sel.groupby(["name", "timestamp"], observed=True)[["depth", "temperature"]]
              .apply(at_depth).dropna().rename("temperature").reset_index())

fig, ax = plt.subplots(figsize=(10, 5))
for i, (name, d) in enumerate(t_at_depth.groupby("name", observed=True)):
    color = cmap(i % 10)
    # 7-value running mean, to smooth daily records
    smooth = d.temperature.rolling(7, min_periods=1, center=True).mean()
    ax.plot(d.timestamp, smooth, "o", ms=3, color=color, alpha=0.7, label=name)
    if d.timestamp.max() - d.timestamp.min() > pd.Timedelta("1000 days"):
        years = (d.timestamp - d.timestamp.min()).dt.days / 365.25
        slope, intercept = np.polyfit(years, d.temperature, 1)
        ax.plot(d.timestamp, intercept + slope * years, "-", color=color,
                label=f"{10 * slope:.2f} °C/decade")
ax.set_ylabel(f"temperature at {target_depth} m (°C)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2, fontsize=8)
fig.tight_layout()
