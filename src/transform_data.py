"""Prepare Zenodo heavy-clay OEE and downtime CSVs for BI analysis."""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Iterable


OEE_ALIASES = {
    "date": {"shiftdate", "shiftdates", "date", "dateofshift", "datespecificshift"},
    "oee": {"oee"},
    "availability": {"availability"},
    "performance": {"performance"},
    "quality": {"quality"},
    "good_quantity": {
        "sumofgoodquantity",
        "sumgoodquantity",
        "goodquantity",
        "sumofgoodproductionquantity",
    },
    "total_quantity": {
        "sumoftotalquantity",
        "sumtotalquantity",
        "totalquantity",
    },
    "planned_time_seconds": {
        "sumofplannedtime",
        "sumofplannedtimesec",
        "sumofplannedtimeseconds",
        "plannedtime",
        "plannedtimeseconds",
        "plannedtimesec",
    },
    "planned_stops_seconds": {
        "sumofplannedstopstime",
        "sumofplannedstopstimeseconds",
        "sumofplannedstopstimesec",
        "plannedstopstime",
        "plannedstoptimeseconds",
    },
    "unplanned_stops_seconds": {
        "sumofunplannedstopstime",
        "sumofunplannedstopstimeseconds",
        "sumofunplannedstopstimesec",
        "unplannedstopstime",
        "unplannedstoptimeseconds",
    },
    "good_production_time_seconds": {
        "sumofgoodproductiontime",
        "sumofgoodproductiontimesec",
        "sumofgoodproductiontimeseconds",
    },
    "slow_production_time_seconds": {
        "sumofslowproductiontime",
        "sumofslowproductiontimesec",
        "sumofslowproductiontimeseconds",
    },
    "ideal_production_quantity": {
        "sumofidealproductionquantity",
        "idealproductionquantity",
    },
}

DOWNTIME_ALIASES = {
    "date": {"date", "shiftdate", "shiftdates", "dateofshift"},
    "product_code": {"productcode", "product"},
    "stop_reason": {"stopreason", "reason", "stopgroup"},
    "stop_type": {"stoptype", "type"},
    "stop_location": {"stoplocation", "location"},
    "duration_minutes": {
        "stopdurationmin",
        "stopdurationmins",
        "stopdurationminutes",
        "durationmin",
        "durationmins",
        "durationminutes",
        "downtimedurationmin",
        "downtimedurationminutes",
        "stopduration",
        "duration",
    },
    "start_time": {"stopstarttime", "starttime"},
    "end_time": {"stopendtime", "endtime"},
    "extra_text": {"extratext", "operatorcomments", "comments"},
}

OEE_FIELDS = (
    "period",
    "date",
    "oee_pct",
    "availability_pct",
    "performance_pct",
    "quality_pct",
    "good_quantity",
    "total_quantity",
    "planned_time_seconds",
    "planned_stops_seconds",
    "unplanned_stops_seconds",
    "good_production_time_seconds",
    "slow_production_time_seconds",
    "ideal_production_quantity",
    "source_file",
    "source_row",
)

DOWNTIME_FIELDS = (
    "period",
    "date",
    "product_code",
    "stop_reason",
    "stop_type",
    "stop_location",
    "duration_minutes",
    "start_time",
    "end_time",
    "extra_text",
    "source_file",
    "source_row",
)

PERCENT_FIELDS = ("oee", "availability", "performance", "quality")
QUANTITY_FIELDS = ("good_quantity", "total_quantity", "ideal_production_quantity")
TIME_FIELDS = (
    "planned_time_seconds",
    "planned_stops_seconds",
    "unplanned_stops_seconds",
    "good_production_time_seconds",
    "slow_production_time_seconds",
)


def normalize_header(value: str) -> str:
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", ascii_value.lower())


def parse_date(value: str, *, source: str, row_number: int) -> str:
    text = value.strip()
    formats = ("%Y-%m-%d", "%m/%d/%y", "%m/%d/%Y", "%m-%d-%Y", "%d/%m/%Y")
    for date_format in formats:
        try:
            return datetime.strptime(text, date_format).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"{source}:{row_number}: unsupported date {value!r}")


def parse_number(value: str | None, *, source: str, row_number: int, field: str) -> float | None:
    if value is None or not value.strip():
        return None
    text = value.strip().replace(",", "").replace("%", "")
    try:
        return float(text)
    except ValueError as error:
        raise ValueError(
            f"{source}:{row_number}: invalid numeric value for {field}: {value!r}"
        ) from error


def parse_percentage(value: str | None, *, source: str, row_number: int, field: str) -> float | None:
    if value is None or not value.strip():
        return None
    number = parse_number(value, source=source, row_number=row_number, field=field)
    assert number is not None
    if "%" in value or number > 1:
        number /= 100
    if not 0 <= number <= 1:
        raise ValueError(f"{source}:{row_number}: {field} must be in [0, 1] or [0, 100]")
    return number


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"{path.name}: CSV has no header")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path.name}: CSV has no data rows")
    return reader.fieldnames, rows


def resolve_columns(
    headers: Iterable[str], aliases: dict[str, set[str]], required: set[str], source: str
) -> dict[str, str]:
    normalized = {normalize_header(header): header for header in headers}
    resolved: dict[str, str] = {}
    for field, names in aliases.items():
        for name in names:
            if name in normalized:
                resolved[field] = normalized[name]
                break
    missing = sorted(required - resolved.keys())
    if missing:
        raise ValueError(f"{source}: missing required fields {', '.join(missing)}")
    return resolved


def period_from_filename(filename: str) -> str:
    name = filename.lower()
    if "post" in name or "after" in name:
        return "post"
    if name == "downtimedataset.csv":
        return "baseline"
    if "baseline" in name or "before" in name:
        return "baseline"
    raise ValueError(f"{filename}: cannot infer period from filename; use baseline/post naming")


def transform_oee_file(path: Path) -> list[dict[str, object]]:
    headers, rows = read_csv(path)
    columns = resolve_columns(
        headers,
        OEE_ALIASES,
        {"date", "oee", "good_quantity", "total_quantity"},
        path.name,
    )
    period = period_from_filename(path.name)
    result: list[dict[str, object]] = []
    seen_dates: set[str] = set()

    for row_number, raw in enumerate(rows, start=2):
        date = parse_date(raw[columns["date"]], source=path.name, row_number=row_number)
        if date in seen_dates:
            raise ValueError(f"{path.name}:{row_number}: duplicate daily row for {date}")
        seen_dates.add(date)
        item: dict[str, object] = {"period": period, "date": date}

        for field in PERCENT_FIELDS:
            source_field = columns.get(field)
            item[f"{field}_pct"] = (
                parse_percentage(
                    raw.get(source_field, "") if source_field else "",
                    source=path.name,
                    row_number=row_number,
                    field=field,
                )
                if source_field
                else None
            )

        for field in (*QUANTITY_FIELDS, *TIME_FIELDS):
            source_field = columns.get(field)
            value = (
                parse_number(
                    raw.get(source_field, "") if source_field else "",
                    source=path.name,
                    row_number=row_number,
                    field=field,
                )
                if source_field
                else None
            )
            if value is not None and value < 0:
                raise ValueError(f"{path.name}:{row_number}: {field} cannot be negative")
            item[field] = value

        good = item["good_quantity"]
        total = item["total_quantity"]
        if good is not None and total is not None and good > total:
            raise ValueError(f"{path.name}:{row_number}: good_quantity exceeds total_quantity")

        item["source_file"] = path.name
        item["source_row"] = row_number
        result.append(item)
    return result


def transform_downtime_file(path: Path) -> list[dict[str, object]]:
    headers, rows = read_csv(path)
    columns = resolve_columns(
        headers,
        DOWNTIME_ALIASES,
        {"date", "duration_minutes"},
        path.name,
    )
    period = period_from_filename(path.name)
    result: list[dict[str, object]] = []

    for row_number, raw in enumerate(rows, start=2):
        date = parse_date(raw[columns["date"]], source=path.name, row_number=row_number)
        duration = parse_number(
            raw.get(columns["duration_minutes"], ""),
            source=path.name,
            row_number=row_number,
            field="duration_minutes",
        )
        if duration is None or duration < 0:
            raise ValueError(f"{path.name}:{row_number}: duration_minutes must be non-negative")
        item: dict[str, object] = {
            "period": period,
            "date": date,
            "duration_minutes": duration,
        }
        for field in (
            "product_code",
            "stop_reason",
            "stop_type",
            "stop_location",
            "start_time",
            "end_time",
            "extra_text",
        ):
            source_field = columns.get(field)
            item[field] = raw.get(source_field, "").strip() if source_field else ""
        item["source_file"] = path.name
        item["source_row"] = row_number
        result.append(item)
    return result


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: format(value, ".10g") if isinstance(value, float) else value
                    for key, value in row.items()
                }
            )


def transform(input_dir: Path, output_dir: Path) -> tuple[int, int]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    files = sorted(input_dir.glob("*.csv"))
    daily_files = [path for path in files if "daily" in path.name.lower()]
    downtime_files = [path for path in files if "downtime" in path.name.lower()]
    if not daily_files or not downtime_files:
        raise FileNotFoundError(
            "Expected version 2 daily OEE and downtime CSVs in "
            f"{input_dir}; see data/raw/README.md"
        )

    oee_rows = [row for path in daily_files for row in transform_oee_file(path)]
    downtime_rows = [row for path in downtime_files for row in transform_downtime_file(path)]
    write_csv(output_dir / "oee_daily.csv", OEE_FIELDS, oee_rows)
    write_csv(output_dir / "downtime_events.csv", DOWNTIME_FIELDS, downtime_rows)
    return len(oee_rows), len(downtime_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    daily_count, event_count = transform(args.input_dir, args.output_dir)
    print(f"Wrote {daily_count} daily OEE rows and {event_count} downtime events.")


if __name__ == "__main__":
    main()
