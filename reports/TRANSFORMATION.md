# Data transformation and lineage

## Inputs and outputs

The script reads source files from `data/raw/` and writes new files to `data/processed/`. It does not modify, rename, or overwrite raw data.

| Input file | Output | Grain |
|---|---|---|
| `baseline_daily_with_definitions.csv` | `oee_daily.csv` | one daily row per baseline date |
| `post_daily_with_definitions.csv` | `oee_daily.csv` | one daily row per post date |
| `DowntimeDataset.csv` | `downtime_events.csv` | one source event |
| `DowntimeDataset_afterLSS.csv` | `downtime_events.csv` | one source event |

The list follows the version 2 Zenodo record. If the record changes filenames, update the ingestion instructions and verify the source schema before proceeding.

## Rules

1. Read source files as UTF-8 with BOM support.
2. Resolve columns through normalized aliases; fail explicitly if required date, OEE, good/total quantity, or event duration fields cannot be found.
3. Normalize dates to ISO format. The parser supports the source's month/day style plus common ISO/day-first forms; ambiguous numeric dates are interpreted in month/day order, consistent with the source README.
4. Normalize percentages to fractions in `[0, 1]`. Values written as percentages or above 1 are interpreted as percentage points; invalid ranges fail.
5. Preserve source OEE and component values. No metric is silently imputed.
6. Reject duplicate daily dates within a period, negative quantities/times/durations, and good quantities greater than total quantities.
7. Preserve period, source filename, and source line number for traceability.
8. Leave missing optional source columns blank. The Power BI report must not imply that missing data is zero.
9. Keep costs out of the observed facts; use a separate assumptions table and label resulting measures as scenario outputs.

Run:

```bash
python -m src.transform_data --input-dir data/raw --output-dir data/processed
```

The generated files are local artifacts and are excluded from Git. Unit tests use small synthetic fixtures only to test transformations; they are not analytical data and are never used for business findings.
