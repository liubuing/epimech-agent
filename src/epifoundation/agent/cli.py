"""Console entry point for EpiMech-Agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import EpiMechAgent
from .schemas import Domain, Intent, TaskRequest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EpiMech-Agent")
    parser.add_argument("--task", required=True)
    parser.add_argument("--config", default="configs/agent.yaml")
    parser.add_argument("--domain", choices=[item.value for item in Domain], default="general")
    parser.add_argument("--intent", choices=[item.value for item in Intent], default="general")
    parser.add_argument("--data", default=None)
    parser.add_argument("--region", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--permission", action="append", default=[])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    agent = EpiMechAgent(args.config, permissions=args.permission, device=args.device)
    request = TaskRequest(text=args.task, domain=Domain(args.domain), intent=Intent(args.intent), data_path=args.data, region=args.region)
    result = agent.run(request)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(payload, encoding="utf-8")
    print(payload)
    agent.close()


if __name__ == "__main__":
    main()
