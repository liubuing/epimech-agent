"""Run the regime-conditioned KNN benchmark."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epifoundation.benchmark.regime_knn import main

if __name__ == "__main__":
    main()
