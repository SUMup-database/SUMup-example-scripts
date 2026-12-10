# -*- coding: utf-8 -*-
"""
Density: read and explore the SUMup 2026 snow and firn density of Greenland.

Input : SUMup_2026_density_greenland.nc, or the CSV release (fmt = "csv"), loaded with
        sumup_io.load(): one row per layer with name, method, reference_short, reference,
        bibtex_key, timestamp, latitude, longitude, elevation, start_depth, stop_depth,
        midpoint [m], density [kg m-3], error.
Does  : one row per profile (sites); map of all profiles; profiles selected by latitude
        (< 67 N), by proximity to target points and by source: the GEUS snow pits and firn
        cores (Vandecrux et al. 2023, EPSG:3413 map, snow pit vs core at GC-Net sites since
        2022) and the Miège et al. (2013) firn cores.

Cells (# %%) are meant to be run one at a time (Spyder, VS Code, Jupyter); run from
this folder (maps read ancil/). @author: bav@geus.dk
"""
import matplotlib.pyplot as plt
import numpy as np
from sumup_io import load, sites, nearest

fmt = "netcdf"  # or "csv"
df = load("density", "greenland", fmt)
profiles = sites(df, by=["name_key"])  # one row per profile (first position)
print(f"{len(df):,} density values in {len(profiles):,} profiles "
      f"from {df.reference_short.nunique()} sources")


def plot_profile(name_key, ax=None, **kw):
    """Density against depth for one profile, as steps between start and stop depth."""
    ax = ax or plt.subplots(figsize=(4, 6))[1]
    d = df.loc[df.name_key == name_key].sort_values("midpoint")
    ax.step(d.density, d.midpoint, where="mid", **kw)
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.set_xlabel("Density (kg m$^{-3}$)")
    ax.set_ylabel("Depth (m)")
    return ax


# %% map of all profiles
profiles.plot.scatter(x="longitude", y="latitude", s=4)

# %% the first 10 profiles
for _, p in profiles.head(10).iterrows():
    ax = plot_profile(p.name_key)
    ax.set_title(f"{p['name']} (nr. {p.name_key:.0f})\nfrom {p.reference_short}")

# %% selection by location: profiles south of 67 N
south = profiles.loc[profiles.latitude < 67]
print(south[["name", "reference_short", "latitude", "longitude", "first"]])

ax = profiles.plot(x="longitude", y="latitude", marker="o", ls="None", label="all data")
south.plot(ax=ax, x="longitude", y="latitude", marker="o", ls="None", label="selected")

# their density values:
df_south = df.loc[df.name_key.isin(south.name_key)]

for _, p in south.head(10).iterrows():
    ax = plot_profile(p.name_key)
    ax.set_title(f"{p['name']} (nr. {p.name_key:.0f})\nfrom {p.reference_short}")

# %% the profiles closest to given coordinates
targets = [(71, -45), (68, -45), (77, -55), (76, -38)]
closest = [nearest(profiles, lat, lon).iloc[0] for lat, lon in targets]
for (lat, lon), p in zip(targets, closest):
    print(f"({lat}, {lon}) closest to {p['name']} ({p.latitude:.4f} N, {p.longitude:.4f} E), "
          f"{p.distance_km:.1f} km away")

ax = profiles.plot.scatter(x="longitude", y="latitude", s=4)
ax.plot([t[1] for t in targets], [t[0] for t in targets], "^", color="tab:red", label="target")
ax.plot([p.longitude for p in closest], [p.latitude for p in closest], "d",
        color="tab:orange", label="closest")
ax.legend()
for p in closest:
    plot_profile(p.name_key).set_title(f"{p['name']}\nfrom {p.reference_short}")

# %% selection by source: the GEUS snow pits and firn cores
geus = profiles.loc[profiles.reference_short == "Vandecrux et al. (2023)"].copy()
print(f"{len(geus)} GEUS profiles, {geus['first'].min():%Y} to {geus['last'].max():%Y}")

# map in polar stereographic projection (EPSG:3413)
try:
    import geopandas as gpd
except ImportError:
    gpd = None
    print("geopandas not installed: skipping the EPSG:3413 map")
if gpd is not None:
    pts = gpd.GeoDataFrame(geus, geometry=gpd.points_from_xy(geus.longitude, geus.latitude),
                           crs=4326).to_crs(3413)
    ax = gpd.read_file("ancil/greenland_land_3413.shp").plot(color="gray")
    gpd.read_file("ancil/greenland_ice_3413.shp").plot(ax=ax, color="lightblue")
    pts.plot(ax=ax, color="k", marker="^")
    ax.set_title("GEUS snow profiles")
    ax.axis("off")

# %% snow pit and firn core at the GC-Net sites, one panel per site and year (since 2022)
gcnet = geus.loc[geus["name"].str.contains("GC-Net_")].copy()
gcnet["site"] = gcnet["name"].str.split("_").str[1].str.split(" ").str[0]
gcnet["year"] = gcnet["first"].dt.year
panels = gcnet.loc[gcnet.year >= 2022].groupby(["year", "site"])

fig, axs = plt.subplots(2, 8, sharex=True, sharey=True, figsize=(16, 7))
for ax, ((year, site), group) in zip(axs.flat, panels):
    for _, p in group.iterrows():
        plot_profile(p.name_key, ax=ax,
                     label="core" if "core" in p["name"].lower() else "snow pit")
    ax.set_xlim(250, 600)
    ax.set_ylim(2, 0)
    ax.grid()
    ax.legend(fontsize=7)
    ax.set_title(f"{site} {year}", fontsize=9)
if len(panels) > axs.size:
    print(f"{len(panels)} site-years, only the first {axs.size} are shown")

# %% only the GEUS firn cores
cores = geus.loc[geus["name"].str.lower().str.contains("core")]
fig, axs = plt.subplots(4, 5, figsize=(15, 10), sharex=True, sharey=True)
for ax, (_, p) in zip(axs.flat, cores.iterrows()):
    plot_profile(p.name_key, ax=ax)
    ax.set_xlim(200, 1000)
    ax.grid()
    ax.set_title(p["name"], fontsize=9)

# %% another source: the firn cores of Miège et al. (2013)
miege = profiles.loc[profiles.reference_short == "Miège et al. (2013)"]
miege.plot.scatter(x="longitude", y="latitude", title="Miège et al. (2013)")

fig, axs = plt.subplots(1, len(miege), sharex=True, sharey=True, squeeze=False)
for ax, (_, p) in zip(axs.flat, miege.iterrows()):
    plot_profile(p.name_key, ax=ax)
    ax.set_xlim(300, 950)
    ax.set_ylim(50, 0)
    ax.grid()
    ax.set_title(p["name"])
