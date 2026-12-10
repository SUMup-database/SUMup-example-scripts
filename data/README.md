Put the SUMup release files here, as downloaded from https://doi.org/10.18739/A2M61BR5M:

    data/SUMup_2026_density_greenland.nc
    data/SUMup_2026_density_antarctica.nc
    data/SUMup_2026_SMB_greenland.nc
    ...
    data/SUMup_2026_density_csv.zip        (CSV release: zipped or unzipped, both work)

Sub-folders are fine too (e.g. data/SUMup 2026/...). The scripts also look in this repository's
parent folder, so files downloaded next to the repository are found as well. Anything else:
set FOLDER in sumup_io.py or the environment variable SUMUP_FOLDER.

The content of this folder is not tracked by git.
