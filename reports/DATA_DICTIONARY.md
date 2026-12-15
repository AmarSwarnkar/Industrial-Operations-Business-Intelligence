# Data dictionary

**Source:** Ntoas, P. (2026), Zenodo DOI [10.5281/zenodo.24553268](https://doi.org/10.5281/zenodo.24553268), version 2, CC BY 4.0. The source schema below follows the public record description. Exact header aliases are handled by `src/transform_data.py`; verify them against downloaded files before interpretation.

## `oee_daily.csv` — daily grain, date × period

| Field | Type / unit | Meaning |
|---|---|---|
| `period` | category | `baseline` or `post`, inferred from source filename |
| `date` | ISO date | Shift/day date normalized to `YYYY-MM-DD` |
| `oee_pct` | decimal fraction | Source-reported OEE, normalized to 0–1 (multiply by 100 for display as percent) |
| `availability_pct` | decimal fraction | Source-reported availability, normalized to 0–1 |
| `performance_pct` | decimal fraction | Source-reported performance, normalized to 0–1 |
| `quality_pct` | decimal fraction | Source-reported quality, normalized to 0–1 |
| `good_quantity` | units | Source good production quantity |
| `total_quantity` | units | Source total production quantity |
| `planned_time_seconds` | seconds | Source planned production time, when present |
| `planned_stops_seconds` | seconds | Source planned stop time, when present |
| `unplanned_stops_seconds` | seconds | Source unplanned stop time, when present |
| `good_production_time_seconds` | seconds | Production time at or above ideal rate, when present |
| `slow_production_time_seconds` | seconds | Production time below ideal rate, when present |
| `ideal_production_quantity` | units | Source ideal quantity, when present |
| `source_file` | text | Input filename for lineage |
| `source_row` | integer | 1-based CSV line number, including the header line |

Rejected quantity is derived as `total_quantity - good_quantity`, only when both values are present and non-negative. It is not a source column.

## `downtime_events.csv` — event grain, one row per source event

| Field | Type / unit | Meaning |
|---|---|---|
| `period` | category | `baseline` or `post`, inferred from source filename |
| `date` | ISO date | Event/shift date |
| `product_code` | text | Product code, if supplied |
| `stop_reason` | text | Recorded stop reason/group, if supplied |
| `stop_type` | text | Recorded stop classification, if supplied |
| `stop_location` | text | Line location, if supplied |
| `duration_minutes` | minutes | Source event duration |
| `start_time`, `end_time` | text | Source event start/end time, if supplied |
| `extra_text` | text | Source operator note; may contain Greek text |
| `source_file` | text | Input filename for lineage |
| `source_row` | integer | 1-based CSV line number, including the header line |

Do not join the daily fact directly to event rows before aggregating: doing so duplicates production quantities. Join both facts to shared date and period dimensions.

## Measures not supplied by the source

- **Rejected units / defect rate:** calculated from total and good quantity; treat as rejects, not a defect taxonomy.
- **Cost:** absent from the source. Downtime and scrap cost are scenario estimates only and require separately supplied, documented rates.
- **Maintenance performance:** event stop records do not by themselves establish completed work orders, labor, MTTR, or MTBF.
- **Capacity utilization / production target attainment:** no target or designed capacity measure is assumed.
