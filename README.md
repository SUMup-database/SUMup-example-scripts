<p align="center">
<a href="https://www.scar.org/scar-news/antclimnow-news/antclimnow-grants-2021/"><img src="doc/misc/SCAR_logo_2018_white_background.png" alt="drawing" width="50"/></a>
<a href="https://www.promice.dk/"><img src="doc/misc/Promice_GC-Net_colour.jpg" alt="drawing" width=250"/></a>
<a href="https://ntrs.nasa.gov/citations/20180007574"><img src="doc/misc/nasa-logo-web-rgb.png" alt="drawing" width="50"/></a>
</p>


<h1 style="font-size:20px">
<p align="center">
<strong>
<font size="5">
Example scripts to read, process and plot the SUMup dataset (2026 release)
</font>
<br />
</p>
</h1>

## Setup

1. Download (or clone) this repository and install the packages: `pip install -r requirements.txt`
   (or `conda install pandas xarray netcdf4 matplotlib geopandas tabulate jinja2`).
2. Download the SUMup 2026 files from the Arctic Data Center, https://doi.org/10.18739/A2M61BR5M,
   and put them in the [`data/`](data/) folder of this repository: the `.nc` files for the NetCDF
   release, and/or the `_csv.zip` files for the CSV release (no need to unzip them).
   Files already downloaded elsewhere are also found when they are in the folder that contains this
   repository (e.g. both in `Downloads/`). Otherwise set `FOLDER` in [sumup_io.py](sumup_io.py), or the
   environment variable `SUMUP_FOLDER`, to their folder. The scripts print which file they read.
3. Run the scripts from this folder, one cell (`# %%`) at a time, in Spyder, VS Code or Jupyter.
   The maps read the coastlines in `ancil/`.

## Scripts

| Script | What it shows |
|---|---|
| [sumup_io.py](sumup_io.py) | Helper used by all scripts: `load()` a data file (NetCDF or CSV) with the keys translated to names, methods and references; `sites()`, one row per core / profile / station; `within()` and `nearest()` to select by distance; `accumulation_rate()` |
| [density.py](density.py) | Snow and firn density: maps, profiles selected by location and by source (GEUS snow pits and cores, Miège et al. 2013) |
| [smb.py](smb.py) | Greenland SMB: maps, sources, PARCA cores and radar data, records near an ice-core site, selection by method |
| [smb_antarctica.py](smb_antarctica.py) | Antarctic SMB: sources, maps in EPSG:3031, records near Dome C |
| [temperature.py](temperature.py) | Subsurface temperature: maps, records near Camp Century, time-depth section, temperature at 20 m with trend |
| [make_latex_table_w_bibtex_citation.py](make_latex_table_w_bibtex_citation.py) | LaTeX table of the sources (citation, period, number of observations, method) |
| [smb_consecutive_measurements.py](smb_consecutive_measurements.py) | Series of consecutive SMB measurements (stakes, stations) |

Every script reads the NetCDF files by default; set `fmt = "csv"` at its top to read the CSV release instead.

```python
from sumup_io import load, sites, within
df = load("temperature", "greenland")           # one row per reading, with name, method, reference...
dye2 = within(sites(df), 66.48, -46.29, 20)     # sites less than 20 km from DYE-2
df_dye2 = df[df.name_key.isin(dye2.name_key)]
```

## Data

Units: depths in m, density in kg m⁻³, temperature in °C, `smb` in m w.e. **over the period**
`start`–`end` (a total, not a rate; `accumulation_rate()` converts it).

Each measurement points to its source through `reference_key`. The source's citation, short label and
BibTeX key(s) are in the `METADATA` group of the NetCDF files, or in the `_references.tsv` file of the CSV
release. The BibTeX entries of all sources are in `SUMup_2026_references.bib`. Please cite the sources you use.

