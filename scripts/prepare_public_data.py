"""Download and standardize a small OWID COVID-19 sample."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epifoundation.data.public import download_owid, prepare_owid_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="artifacts/public_data/owid")
    parser.add_argument("--output", default="artifacts/owid_sample.npz")
    parser.add_argument("--max-samples", type=int, default=160)
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "owid-covid-data.csv"
    if not csv_path.exists():
        try:
            print("Downloading OWID COVID-19 data from the official endpoint...")
            download_owid(csv_path)
        except Exception as exc:
            print(f"Official endpoint failed ({exc}); trying the Hugging Face EPI-Eval mirror...")
            from datasets import load_dataset

            dataset = load_dataset("EPI-Eval/owid-covid", split="train")
            dataset.to_csv(str(csv_path))
    data = prepare_owid_sample(csv_path, args.output, max_samples=args.max_samples)
    print(f"Wrote {args.output}: history={data['history'].shape}, target={data['target'].shape}")


if __name__ == "__main__":
    main()
