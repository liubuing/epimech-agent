"""Run the EpiMech-Agent MCP server from a source checkout."""

import site
import sys
from pathlib import Path

for candidate in (
    site.getusersitepackages(),
    str(Path.home() / "AppData" / "Roaming" / "Python" / f"Python{sys.version_info.major}{sys.version_info.minor}" / "site-packages"),
    r"D:\DisorderFlowRuntime\PythonUser\Python314\site-packages",
):
    if Path(candidate).exists():
        sys.path.append(candidate)
        for subdir in ("win32", "win32/lib", "pythonwin"):
            nested = Path(candidate) / subdir
            if nested.exists():
                sys.path.append(str(nested))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epifoundation.agent.mcp_server import main

if __name__ == "__main__":
    main()
