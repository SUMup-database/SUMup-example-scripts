# -*- coding: utf-8 -*-
"""
SMB, Antarctica: read and explore the SUMup 2026 surface mass balance of Antarctica.

Input : SUMup_2026_SMB_antarctica.nc, or the CSV release (fmt = "csv"), loaded with
        sumup_io.load() (same columns as for Greenland; smb in m w.e. over the period,
        not a rate).
Does  : maps all sites; lists the sources (periods, number of observations); maps the
        Verfaillie and Spikes data in EPSG:3031; plots the records within 20 km of Dome C
        as accumulation rates (m w.e. yr-1); selects measurements by method. For a LaTeX
        table of the sources with their citations see make_latex_table_w_bibtex_citation.py.

Cells (# %%) are meant to be run one at a time (Spyder, VS Code, Jupyter); run from
this folder (maps read ancil/). @author: bav@geus.dk
"""
import matplotlib.pyplot as plt
from sumup_io import load, sites, within, accumulation_rate

fmt = "netcdf"  # or "csv"
df = load("SMB", "antarctica", fmt)
df["accumulation"] = accumulation_rate(df)  # m w.e. yr-1
site_table = sites(df)
print(f"{len(df):,} measurements at {len(site_table):,} positions "
      f"from {df.reference_short.nunique()} sources")

# %% sources: period covered and number of observations
sources = (df.groupby(["reference_short", "method"], observed=True)
           .agg(first=("start_year", "min"), last=("end_year", "max"), n=("smb", "size"))
           .reset_index())
print(sources.to_markdown(index=False))

# %% map of all sites (EPSG:4326)
import geopandas as gpd

coast = gpd.read_file("ancil/Medium_resolution_vector_polygons_of_the_Antarctic_coastline.shp")
ax = coast.to_crs(4326).plot(color="lightblue")
ax.plot(site_table.longitude, site_table.latitude, "k.", ms=1)

# %% selecting sources (key word in the reference) and plotting them in EPSG:3031
selec = site_table.loc[site_table.reference.str.startswith(("Verfaillie", "Spikes"))]
gdf = gpd.GeoDataFrame(selec, geometry=gpd.points_from_xy(selec.longitude, selec.latitude),
                       crs=4326).to_crs(3031)
ax = coast.to_crs(3031).plot(color="lightblue")
gdf.plot(ax=ax, color="k", marker=".", markersize=4)
ax.set_axis_off()
ax.set_title("\n".join(selec.reference_short.unique()))

# %% records near a given site
target, (lat0, lon0) = "Dome C", (-75.10, 123.35)
radius_km = 20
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
    ax.hlines(d.accumulation, d.start_year, d.end_year.clip(lower=d.start_year + 1),
              color=cmap(i % 10), alpha=0.7, label=ref)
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
