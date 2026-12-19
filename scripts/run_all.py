"""Run all main-paper and supplement table/figure scripts."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    scripts = sorted((ROOT / "scripts" / "main").glob("*.py")) + sorted(
        (ROOT / "scripts" / "supplement").glob("*.py")
    )
    for script in scripts:
        print(f"\n>>> {script.relative_to(ROOT)}")
        subprocess.run([sys.executable, str(script)], check=True)


if __name__ == "__main__":
    main()
