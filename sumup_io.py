# -*- coding: utf-8 -*-
"""
Helper functions shared by the SUMup example scripts.

    from sumup_io import load, sites, distance_km

load(variable, region, fmt)  -> one row per measurement, with the keys translated: name,
                                method, reference_short, reference (full citation) and
                                bibtex_key next to name_key, method_key, reference_key.
sites(df)                    -> one row per measurement group (core, profile, station...)
                                and position: name, source, method, number of rows.
distance_km(lat, lon, lat0, lon0) -> great-circle distance (vectorised).

Where the files are: download the release from https://doi.org/10.18739/A2M61BR5M. The
files (SUMup_2026_<variable>_<region>.nc, SUMup_2026_<variable>_csv.zip, zipped or unzipped)
are searched by name, also one or two sub-folders deep, in:
    the folder given to load(), the environment variable SUMUP_FOLDER, FOLDER below,
    data/ in this repository (recommended), this repository, the folder containing it,
    and the current working directory.

@author: bav@geus.dk
"""
import glob
import os
import zipfile

import numpy as np
import pandas as pd

RELEASE = 2026
DOI = "https://doi.org/10.18739/A2M61BR5M"
FOLDER = None  # set it to the folder of the release files if they are not found automatically
HERE = os.path.dirname(os.path.abspath(__file__))


def _roots(folder=None):
    roots = [folder, os.environ.get("SUMUP_FOLDER"), FOLDER, os.path.join(HERE, "data"),
             HERE, os.path.dirname(HERE), os.getcwd()]
    out = []
    for r in roots:
        if r and os.path.isdir(r) and os.path.abspath(r) not in out:
            out.append(os.path.abspath(r))
    return out


def find_file(filename, folder=None):
    """Path of a release file, searched in the places listed at the top; None if not found."""
    for root in _roots(folder):
        for sub in ("", "*", os.path.join("*", "*")):
            hits = sorted(glob.glob(os.path.join(glob.escape(root), sub, filename)))
            if hits:
                return hits[0]
    return None


def _not_found(filename, folder):
    return FileNotFoundError(
        f"{filename} not found. Download the SUMup {RELEASE} release from {DOI} and put "
        f"the files in {os.path.join(HERE, 'data')} (or set FOLDER in sumup_io.py, or the "
        f"environment variable SUMUP_FOLDER). Searched in:\n  " + "\n  ".join(_roots(folder)))


def _read_csv(var, filename, folder, **kw):
    """Read a file of the CSV release, unzipped or inside SUMup_<RELEASE>_<var>_csv.zip."""
    path = find_file(filename, folder)
    if path:
        print("reading", path)
        return pd.read_csv(path, **kw)
    zip_name = f"SUMup_{RELEASE}_{var}_csv.zip"
    zip_path = find_file(zip_name, folder)
    if zip_path is None:
        raise _not_found(f"{filename} (or {zip_name})", folder)
    with zipfile.ZipFile(zip_path) as z:
        member = next((m for m in z.namelist() if os.path.basename(m).lower() == filename.lower()), None)
        if member is None:
            raise FileNotFoundError(f"{filename} not in {zip_path}")
        print("reading", filename, "from", zip_path)
        with z.open(member) as f:
            return pd.read_csv(f, **kw)

VARIABLES = {"density": "density", "smb": "SMB", "temperature": "temperature"}
DATE_COLUMNS = ["timestamp", "start_date", "end_date"]


def _variable(variable):
    try:
        return VARIABLES[variable.lower()]
    except KeyError:
        raise ValueError(f"variable must be one of {list(VARIABLES.values())}, not {variable!r}")


def _decode(values):
    return [v.decode("utf-8") if isinstance(v, bytes) else v for v in values]


def _metadata_netcdf(file):
    """The METADATA group as three tables indexed by key: names, methods, references."""
    import xarray as xr
    with xr.open_dataset(file, group="METADATA") as ds:
        def table(key, columns):
            t = pd.DataFrame({c: _decode(ds[c].values) for c in columns},
                             index=pd.Index(ds[key].values, name=key))
            return t[~t.index.duplicated()]
        return (table("name_key", ["name"]),
                table("method_key", ["method"]),
                table("reference_key", ["reference_short", "reference", "bibtex_key"]))


def _metadata_csv(folder, var):
    def table(what, key):
        # keep_default_na=False: some names are literally "NA", which pandas would read as missing
        t = _read_csv(var, f"SUMup_{RELEASE}_{var}_{what}.tsv", folder,
                      sep="\t", keep_default_na=False, na_values=[""]).set_index(key)
        return t[~t.index.duplicated()]
    return (table("names", "name_key"),
            table("methods", "method_key"),
            table("references", "reference_key")[["reference_short", "reference", "bibtex_key"]])


def load(variable, region="greenland", fmt="netcdf", folder=None, translate=True):
    """Load one SUMup data file as a pandas DataFrame.

    variable : "density", "SMB" or "temperature"
    region   : "greenland" or "antarctica"
    fmt      : "netcdf" (DATA and METADATA groups of the .nc file) or "csv" (the CSV
               release: data .csv plus _names, _methods and _references .tsv tables,
               unzipped or read directly from the .zip)
    folder   : where the files are, if not in one of the places searched by default
    translate: add the text of the keys (name, method, reference_short, reference,
               bibtex_key) as categorical columns (they repeat a lot, so this stays light)

    Units: depths in m, density in kg m-3, temperature in deg C, smb in m w.e. over the
    period start..end (a total, not a rate).
    """
    var = _variable(variable)
    if fmt == "netcdf":
        import xarray as xr
        name = f"SUMup_{RELEASE}_{var}_{region}.nc"
        file = find_file(name, folder)
        if file is None:
            raise _not_found(name, folder)
        print("reading", file)
        with xr.open_dataset(file, group="DATA") as ds:
            df = ds.to_dataframe()
        meta = _metadata_netcdf(file) if translate else None
    elif fmt == "csv":
        data_var = "smb" if var == "SMB" else var  # the SMB data files are ..._smb_<region>.csv
        df = _read_csv(var, f"SUMup_{RELEASE}_{data_var}_{region}.csv", folder, low_memory=False)
        for c in DATE_COLUMNS:
            if c in df:
                df[c] = pd.to_datetime(df[c], format="mixed")
        meta = _metadata_csv(folder, var) if translate else None
    else:
        raise ValueError('fmt must be "netcdf" or "csv"')

    if translate:
        names, methods, refs = meta
        for key, table in [("name_key", names), ("method_key", methods), ("reference_key", refs)]:
            for col in table.columns:
                df[col] = df[key].map(table[col]).astype("category")
    return df


def sites(df, by=("name_key", "latitude", "longitude")):
    """One row per measurement group and position, with its text and number of rows.

    A name can appear at several positions (e.g. a station that moved): pass
    by=("name_key",) for one row per name (first position kept)."""
    by = list(by)
    text = [c for c in ["name", "reference_short", "method", "reference", "bibtex_key",
                        "reference_key", "method_key", "latitude", "longitude", "elevation"]
            if c in df and c not in by]
    g = df.groupby(by, observed=True, sort=False)
    out = g[text].first()
    out["n_rows"] = g.size()
    for c in ["timestamp", "start_date", "start_year"]:
        if c in df:
            out["first"] = g[c].min()
            break
    for c in ["timestamp", "end_date", "end_year"]:
        if c in df:
            out["last"] = g[c].max()
            break
    return out.reset_index()


def distance_km(lat, lon, lat0, lon0):
    """Great-circle distance (km) between (lat, lon) and (lat0, lon0), in degrees.
    Works on numbers, numpy arrays and pandas Series."""
    lat, lon, lat0, lon0 = (np.deg2rad(np.asarray(x, dtype=float)) for x in (lat, lon, lat0, lon0))
    a = (np.sin((lat - lat0) / 2) ** 2
         + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def nearest(site_table, lat0, lon0, n=1):
    """The n rows of a sites() table closest to (lat0, lon0), with their distance in km."""
    d = distance_km(site_table.latitude, site_table.longitude, lat0, lon0)
    return site_table.assign(distance_km=d).nsmallest(n, "distance_km")


def within(site_table, lat0, lon0, radius_km):
    """The rows of a sites() table less than radius_km from (lat0, lon0)."""
    d = distance_km(site_table.latitude, site_table.longitude, lat0, lon0)
    return site_table.assign(distance_km=d).loc[d < radius_km].sort_values("distance_km")


def accumulation_rate(df):
    """smb as a rate (m w.e. yr-1): smb divided by the length of the period in years, from
    the dates when given, otherwise from end_year - start_year, at least 1 year.
    Not meaningful for short (e.g. seasonal or daily) measurements."""
    years = (df.end_date - df.start_date).dt.days / 365.25
    years = years.fillna(df.end_year - df.start_year)
    return df.smb / np.maximum(1, years)
