"""Freeze 4 development and 12 held-out Kalshi events from a market capture."""

import argparse
import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prescience.kalshi_benchmark import freeze_benchmark


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    captured = args.capture.read_bytes()
    if args.capture.suffix == ".gz":
        captured = gzip.decompress(captured)
    splits = freeze_benchmark(captured, args.evidence.read_bytes(), args.output)
    for split, rows in splits.items():
        print(f"{split} ({len(rows)}): " + ", ".join(event["event_id"] for event in rows))
