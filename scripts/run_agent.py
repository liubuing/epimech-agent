"""Compatibility wrapper for running the agent from a source checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epifoundation.agent.cli import main

if __name__ == "__main__":
    main()
