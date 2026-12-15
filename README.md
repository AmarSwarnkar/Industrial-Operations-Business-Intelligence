# Industrial Operations Business Intelligence

An evidence-led BI project for a continuous heavy-clay manufacturing line. It prepares public daily OEE and downtime data for analysis in PostgreSQL and Power BI, with explicit boundaries between recorded operational data and optional cost scenarios.

> **Status:** The repository contains data transformation code, a star-schema proposal, SQL, DAX, and a Power BI build guide. Power BI Desktop is not available in the Linux build environment, and the Zenodo host was not reachable during this implementation. No dataset files, computed business findings, `.pbix`, or dashboard screenshots are included or claimed. Run the workflow with the source files to produce real analysis.

## Business questions

- How do reported OEE, availability, performance, and quality change between the source's baseline and post-intervention periods?
- How much production is good versus rejected, and how does the observed reject rate change over time?
- Which recorded downtime categories and locations account for the most event minutes?
- What downtime or scrap cost would result under a user-supplied cost scenario?

The source is a real production-line dataset, not a representative sample of all manufacturing. The pre/post comparison is descriptive and does not establish that an intervention caused any difference.

## Dataset, provenance, and license

Use **version 2** of Ntoas, P. (2026), *Overall Equipment Effectiveness and Downtime datasets in Heavy Clay production line*, Zenodo, DOI [10.5281/zenodo.24553268](https://doi.org/10.5281/zenodo.24553268). Zenodo lists the dataset under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Cite the creator and DOI when redistributing or adapting data, and retain the dataset's attribution and license notices.

The dataset description reports line-level production data collected with Evocon OEE tracking, covering a heavy-clay line from extrusion through packaging. It includes daily OEE and component measures, good and total quantities, planned/unplanned stop time, and event-level downtime details. Version 2 includes corrected daily data; use its `baseline_daily_with_definitions.csv` and `post_daily_with_definitions.csv`, not the uncorrected daily exports. The dataset README documents planned-time recording inconsistencies in the baseline files.

Download these four source CSVs from the Zenodo record into `data/raw/`:

- `baseline_daily_with_definitions.csv`
- `post_daily_with_definitions.csv`
- `DowntimeDataset.csv`
- `DowntimeDataset_afterLSS.csv`

The original files are intentionally not committed. Keep them unchanged. See [`data/raw/README.md`](data/raw/README.md) for attribution and expected inputs. Do not treat any cost scenario as observed data.

## Analysis and model

The transformation script standardizes daily OEE and event-level downtime into two Power BI/PostgreSQL-ready tables:

- **FactOEE** — one row per date and period, with source OEE/component percentages, planned time, production quantities, and source stop-time fields when present.
- **FactDowntime** — one row per source downtime event, including source row identity, period, event date, stop reason/type/location, and duration.

Use shared `DimDate` and `DimPeriod` dimensions in Power BI. The recorded daily OEE value is preserved. Its report-level roll-up is a planned-time-weighted average, not an unweighted average of percentages. Good, total, and rejected quantities support a defect-rate measure. OEE is not recalculated from incomplete or ambiguous fields.

For cost analysis, enter approved hourly downtime and per-unit scrap-cost assumptions in a separate Power BI scenario table. Scenario measures remain blank until assumptions are supplied; they are not facts from Zenodo.

Project files:

- [`src/transform_data.py`](src/transform_data.py) — standard-library CSV cleaning and validation.
- [`sql/`](sql/) — PostgreSQL star schema and analytical queries.
- [`powerbi/DAX_Measures.dax`](powerbi/DAX_Measures.dax) — measures and scenario calculations.
- [`reports/DATA_DICTIONARY.md`](reports/DATA_DICTIONARY.md) — field definitions and grain.
- [`reports/TRANSFORMATION.md`](reports/TRANSFORMATION.md) — mapping, validation, and lineage.
- [`reports/POWER_BI_BUILD_GUIDE.md`](reports/POWER_BI_BUILD_GUIDE.md) — model relationships, pages, and export instructions.
- [`reports/BUSINESS_INSIGHTS.md`](reports/BUSINESS_INSIGHTS.md) — evidence status and analysis questions; no results are fabricated.

## Reproduce the data preparation

Requires Python 3.10+; the transformation uses only the Python standard library.

1. Download the four version 2 CSVs linked above into `data/raw/`.
2. From the repository root, run:

   ```bash
   python -m src.transform_data --input-dir data/raw --output-dir data/processed
   ```

3. Import `data/processed/oee_daily.csv` and `data/processed/downtime_events.csv` into Power BI or PostgreSQL. The processed directory is ignored by Git.
4. Follow [`reports/POWER_BI_BUILD_GUIDE.md`](reports/POWER_BI_BUILD_GUIDE.md) to create the model and dashboard in Power BI Desktop.

Run tests without installing packages:

```bash
python -m unittest discover -s tests -v
```

## Dashboard pages

The build guide specifies four pages: Executive Overview, Production & Quality, Downtime & Maintenance, and Cost Scenarios. No Power BI screenshots or published dashboard are included because Power BI Desktop was unavailable here. Add genuine screenshots only after building the `.pbix` from the reproduced data; do not commit source data or expose private operational information.

## Limitations

- The source describes one heavy-clay production line and its before/after periods; conclusions should not be generalized to other plants or industries.
- The source README identifies planned-time inconsistencies in earlier exports. This project specifies the corrected version 2 daily files, but actual row-level quality checks still need to run against downloaded files.
- OEE, production, rejects, and downtime are available at different grains. Relate facts through date and period dimensions; do not join event rows directly to daily quantities.
- Downtime events are not maintenance work orders. The data cannot establish maintenance labor, repair completion, or asset-level MTTR/MTBF unless the source fields support those definitions.
- No monetary cost fields are supplied. Costs are scenario estimates only when users provide assumptions.
- Power BI model and dashboard instructions are provided; no `.pbix`, screenshots, or published dashboard have been produced in this environment.

## License

Project code is licensed under the MIT License in [`LICENSE`](LICENSE). The Zenodo dataset has its own CC BY 4.0 license and attribution requirements; these licenses are separate.

## Change log

See [`CHANGELOG.md`](CHANGELOG.md).
