# -*- coding: utf-8 -*-
"""
SMB: read and explore the SUMup 2026 surface mass balance of Greenland.

Input : SUMup_2026_SMB_greenland.nc, or the CSV release (fmt = "csv"), loaded with
        sumup_io.load(): one row per measurement with name, method, reference_short,
        reference, bibtex_key, start_date, end_date, start_year, end_year, latitude,
        longitude, elevation, smb [m w.e., total over the period, not a rate], error.
Does  : converts smb to a rate (accumulation, m w.e. yr-1); maps all sites; lists the
        sources and methods; maps the PARCA cores (Mosley-Thompson, Bales) and the Lewis
        et al. (2017) radar data in EPSG:3413; plots the records near a chosen ice-core
        site (Camp Century, NGRIP, NEEM...) as steps over their periods; selects
        measurements by method (snow pits and cores).

Cells (# %%) are meant to be run one at a time (Spyder, VS Code, Jupyter); run from
this folder (maps read ancil/). @author: bav@geus.dk
"""
import matplotlib.pyplot as plt
import numpy as np
from sumup_io import load, sites, within, accumulation_rate

fmt = "netcdf"  # or "csv"
df = load("SMB", "greenland", fmt)
# smb is the total over the period: as a rate it compares across sources. Not meaningful
# for very short measurements (e.g. daily ablation) or across the ablation area.
df["accumulation"] = accumulation_rate(df)
site_table = sites(df)  # one row per core, stake, radar point... and position
print(f"{len(df):,} measurements at {len(site_table):,} positions "
      f"from {df.reference_short.nunique()} sources")

# %% map of all sites (EPSG:4326)
import geopandas as gpd

ice = gpd.read_file("ancil/greenland_ice_3413.shp")
land = gpd.read_file("ancil/greenland_land_3413.shp")
ax = land.to_crs(4326).plot()
ice.to_crs(4326).plot(ax=ax, color="lightblue")
ax.plot(site_table.longitude, site_table.latitude, "k.", ms=1)

# %% available sources and methods
print(site_table.groupby(["reference_short", "method"], observed=True)
      .n_rows.sum().to_markdown())

# %% selecting sources and plotting them in EPSG:3413
# PARCA cores, selected by key word in the reference; Lewis radar data by its short label
for title, selec in [
        ("PARCA cores", site_table.loc[site_table.reference.str.startswith(("Mosley", "Bales"))]),
        ("Lewis et al. (2017)", site_table.loc[site_table.reference_short == "Lewis et al. (2017)"])]:
    # (reprojecting hundreds of thousands of points takes a while)
    gdf = gpd.GeoDataFrame(selec, geometry=gpd.points_from_xy(selec.longitude, selec.latitude),
                           crs=4326).to_crs(3413)
    ax = land.plot()
    ice.plot(ax=ax, color="lightblue")
    gdf.plot(ax=ax, color="k", marker=".", markersize=2)
    ax.set_axis_off()
    ax.set_title(title + "\n" + "\n".join(selec.reference_short.unique()[:6]), fontsize=8)

# %% records near a given site
target, (lat0, lon0) = "Camp Century", (77.13, -61.03)
# other sites: NGRIP (75.1, -42.32), NEEM (77.45, -51.06), GRIP (72.5796, -37.6378),
# GISP2 (72.5785, -38.4594), Humboldt (78.527, -56.837), NASA-U (73.8402, -49.4983),
# Tunu-N (78.0167, -33.9667), FA-13 (66.1812, -39.0435)
radius_km = 10
near = within(site_table, lat0, lon0, radius_km)
print(near[["name", "reference_short", "distance_km", "n_rows", "first", "last"]])

ax = site_table.plot.scatter(x="longitude", y="latitude", s=1)
ax.plot(lon0, lat0, "^", color="tab:red", label="target")
ax.plot(near.longitude, near.latitude, "d", color="tab:orange", label="closest")
ax.legend()

# each measurement as a horizontal step over its period, one colour per source
fig, ax = plt.subplots(figsize=(10, 5))
cmap = plt.get_cmap("tab10")
sel = df.loc[df.name_key.isin(near.name_key)]
for i, (ref, d) in enumerate(sel.groupby("reference_short", observed=True)):
    # radar data have one series per point: show at most 100 of them
    keys = d.name_key.unique()
    keys = keys[np.linspace(0, len(keys) - 1, min(100, len(keys)), dtype=int)]
    d = d.loc[d.name_key.isin(keys)]
    start, end = d.start_year.values, np.maximum(d.end_year.values, d.start_year.values + 1)
    ax.hlines(d.accumulation, start, end, color=cmap(i % 10), alpha=0.7, label=ref)
ax.set_ylabel("accumulation (m w.e. yr$^{-1}$)")
ax.legend(loc="upper left", fontsize=8)
ax.set_title(f"Observations within {radius_km} km of {target}")

# %% selecting measurements by method
methods = df.method.cat.categories
print("\n".join(methods))
pits_cores = [m for m in methods if "pit" in m or "core" in m]
df_selec = df.loc[df.method.isin(pits_cores)]

print("methods:", df_selec.method.unique().tolist())
print("number of cores and pits:", df_selec.name_key.nunique())
print("sources:", df_selec.reference_short.unique().tolist())
