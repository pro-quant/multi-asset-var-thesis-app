from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
# Keep the entrypoint easy to run from the repo root without requiring installation.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from multi_asset_var.engine import ThesisVaRApp

# User-facing controls live in JSON so weights and runtime settings can be changed
# without touching the implementation package.
PORTFOLIO_CONFIG = ROOT / "portfolio.json"
RUNTIME_CONFIG = ROOT / "runtime.json"
DATA_ROOT = ROOT / "data" / "thesis_bundle"


def main() -> None:
    """Run the thesis application with the repository defaults."""
    app = ThesisVaRApp(
        portfolio_config_path=PORTFOLIO_CONFIG,
        runtime_config_path=RUNTIME_CONFIG,
        data_root=DATA_ROOT,
        project_root=ROOT,
    )
    app.run()


if __name__ == "__main__":
    main()
