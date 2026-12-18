"""Prepare the FluSight 53-location hospitalization benchmark NPZ."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from epifoundation.data.flusight import DEFAULT_RAW_DIR, prepare_flusight_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Extracted FluSight repository or data/raw/flusight parent directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "flusight_data.npz",
        help="Destination .npz path.",
    )
    args = parser.parse_args(argv)

    dataset = prepare_flusight_dataset(args.raw_dir, args.output)
    counts = Counter(dataset["split"].tolist())
    split_summary = {name: counts.get(name, 0) for name in ("train", "validation", "calibration", "test")}
    print(f"Wrote {args.output}")
    print(
        "history="
        f"{dataset['history'].shape}, target={dataset['target'].shape}, "
        f"regions={int(dataset['n_regions'])}, splits={split_summary}"
    )
    print(f"source_sha256={dataset['sha256'].item()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
