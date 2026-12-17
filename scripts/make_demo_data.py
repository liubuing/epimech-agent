"""Generate the reproducible synthetic demo dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epifoundation.data.synthetic import SyntheticConfig, generate_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/demo_data.npz")
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--regions", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = SyntheticConfig(n_samples=args.samples, n_regions=args.regions, seed=args.seed)
    data = generate_synthetic_dataset(config, args.output)
    print(f"Wrote {args.output}: history={data['history'].shape}, target={data['target'].shape}")


if __name__ == "__main__":
    main()
