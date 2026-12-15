# Raw data input

Download the four CSV files from the version 2 record at [Zenodo DOI 10.5281/zenodo.24553268](https://doi.org/10.5281/zenodo.24553268):

- `baseline_daily_with_definitions.csv`
- `post_daily_with_definitions.csv`
- `DowntimeDataset.csv`
- `DowntimeDataset_afterLSS.csv`

The record is attributed to Ntoas, P. (2026), and is licensed CC BY 4.0. Preserve the downloaded files unchanged and retain the source attribution. Do not commit the files here; `.gitignore` excludes raw CSVs. The transformation reads them and writes separate outputs to `data/processed/`.

The dataset is real operational data from a single heavy-clay production line. The code's unit-test fixtures are synthetic and are not substitutes for these source files.
