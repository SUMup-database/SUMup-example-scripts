# -*- coding: utf-8 -*-
r"""
SUMup sources as a LaTeX table with BibTeX citations.

Input : SUMup_2026_<variable>_<region>.nc (set variable and region below), loaded with
        sumup_io.load().
Does  : groups the measurements by method and bibtex_key and writes, for each group, the
        citation (\citet{key1,key2}), the period covered (first--last year) and the number
        of observations, as a LaTeX longtable printed and saved to
        sumup_<variable>_<region>_table.tex. The keys resolve with SUMup_2026_references.bib.

@author: bav@geus.dk
"""
from pathlib import Path
from sumup_io import load

variable, region = "SMB", "greenland"  # or "density" / "temperature", "antarctica"
df = load(variable, region)

if variable == "SMB":
    first, last = "start_year", "end_year"
else:
    df["year"] = df.timestamp.dt.year
    first = last = "year"

table = (df.groupby(["method", "bibtex_key"], observed=True)
         .agg(first=(first, "min"), last=(last, "max"), n=(first, "size"))
         .reset_index())

latex_table = (
    table.assign(
        Reference=r"\citet{" + table.bibtex_key.astype(str).str.replace(" ", ",") + "}",
        Period=table["first"].astype(int).astype(str) + "--" + table["last"].astype(int).astype(str),
    )
    [["Reference", "Period", "n", "method"]]
    .rename(columns={"method": "Method", "n": "Number of observations"})
    .to_latex(index=False, escape=False, longtable=True,
              column_format="p{5cm}|p{3cm}|r|p{4cm}")
)
print(latex_table)
Path(f"sumup_{variable.lower()}_{region}_table.tex").write_text(latex_table, encoding="utf-8")
