import csv
import tempfile
import unittest
from pathlib import Path

from src.transform_data import parse_percentage, transform


class TransformDataTests(unittest.TestCase):
    def write_csv(self, path: Path, headers: list[str], rows: list[list[str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)

    def create_inputs(self, root: Path, *, good_quantity: str = "98") -> None:
        raw = root / "raw"
        headers = [
            "Shift Date",
            "OEE",
            "Availability",
            "Performance",
            "Quality",
            "Sum of Good Quantity",
            "Sum of Total Quantity",
            "Sum of Planned time",
            "Sum of planned Stops Time (sec)",
            "Sum of unplanned Stops Time (sec)",
        ]
        self.write_csv(
            raw / "baseline_daily_with_definitions.csv",
            headers,
            [["01/02/2025", "83.79%", "90%", "95%", "98%", good_quantity, "100", "36000", "600", "1200"]],
        )
        self.write_csv(
            raw / "post_daily_with_definitions.csv",
            headers,
            [["01/03/2025", "85%", "90%", "95%", "99.4%", "99", "100", "36000", "600", "900"]],
        )
        event_headers = [
            "Date",
            "Product Code",
            "Stop Reason",
            "Stop Type",
            "Stop Location",
            "Stop duration (min)",
            "Extra Text",
        ]
        self.write_csv(
            raw / "DowntimeDataset.csv",
            event_headers,
            [["01/02/2025", "CLAY-1", "MECHANICAL FAILURE", "Unplanned", "EXTRUDER", "20", "synthetic test row"]],
        )
        self.write_csv(
            raw / "DowntimeDataset_afterLSS.csv",
            event_headers,
            [["01/03/2025", "CLAY-1", "TOOL CHANGE", "Planned", "EXTRUDER", "10", "synthetic test row"]],
        )

    def test_percentage_inputs_normalize_to_fraction(self) -> None:
        self.assertEqual(
            parse_percentage("83.5%", source="test.csv", row_number=2, field="oee"),
            0.835,
        )
        self.assertEqual(
            parse_percentage("0.835", source="test.csv", row_number=2, field="oee"),
            0.835,
        )

    def test_transforms_daily_and_event_facts_without_changing_raw_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.create_inputs(root)
            raw_path = root / "raw" / "baseline_daily_with_definitions.csv"
            original_bytes = raw_path.read_bytes()

            daily_count, event_count = transform(root / "raw", root / "processed")

            self.assertEqual((daily_count, event_count), (2, 2))
            self.assertEqual(raw_path.read_bytes(), original_bytes)
            with (root / "processed" / "oee_daily.csv").open(newline="", encoding="utf-8") as stream:
                daily = list(csv.DictReader(stream))
            self.assertEqual(daily[0]["period"], "baseline")
            self.assertEqual(daily[0]["oee_pct"], "0.8379")
            self.assertEqual(float(daily[0]["good_quantity"]), 98)
            with (root / "processed" / "downtime_events.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                events = list(csv.DictReader(stream))
            self.assertEqual(events[1]["period"], "post")
            self.assertEqual(events[0]["stop_location"], "EXTRUDER")

    def test_rejects_good_quantity_above_total(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.create_inputs(root, good_quantity="101")
            with self.assertRaisesRegex(ValueError, "good_quantity exceeds total_quantity"):
                transform(root / "raw", root / "processed")

    def test_missing_dataset_files_fails_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "Expected version 2"):
                transform(Path(directory), Path(directory) / "processed")


if __name__ == "__main__":
    unittest.main()
