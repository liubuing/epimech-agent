"""Summarize Delphi decline-season rolling benchmark results."""

from __future__ import annotations

import json
from pathlib import Path


RUNS = {
    "2022-23": {
        "teacher": "artifacts/delphi_2023_benchmark/metrics.json",
        "hybrid": "artifacts/delphi_2023_hybrid/metrics.json",
    },
    "2023-24": {
        "teacher": "artifacts/delphi_decline_benchmark/metrics.json",
        "hybrid": "artifacts/delphi_decline_hybrid/metrics.json",
    },
}


def main() -> None:
    summary = {}
    for season, paths in RUNS.items():
        teacher = json.loads(Path(paths["teacher"]).read_text(encoding="utf-8"))
        hybrid = json.loads(Path(paths["hybrid"]).read_text(encoding="utf-8"))
        summary[season] = {
            "teacher_wis": teacher["models"]["epimech_fm"]["wis"],
            "hybrid_wis": hybrid["test_metrics"]["wis"],
            "hybrid_mae": hybrid["test_metrics"]["mae"],
            "hybrid_coverage_90": hybrid["test_metrics"]["coverage_90"],
            "hybrid_coverage_95": hybrid["test_metrics"]["coverage_95"],
            "persistence_wis": hybrid["persistence_baseline"]["wis"],
            "hybrid_configuration": hybrid["selected_configuration"],
            "relative_wis_vs_official": hybrid["official_baseline_comparison"].get("relative_wis"),
        }
    summary["mean"] = {
        "teacher_wis": sum(item["teacher_wis"] for item in summary.values()) / 2,
        "hybrid_wis": sum(item["hybrid_wis"] for item in summary.values()) / 2,
        "persistence_wis": sum(item["persistence_wis"] for item in summary.values()) / 2,
    }
    output = Path("artifacts/delphi_rolling_summary.json")
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
