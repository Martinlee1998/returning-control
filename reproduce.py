"""Reproduce the paper's numerical results using the bundled evidence."""

from pathlib import Path
import subprocess
import sys


def main() -> int:
    if not __debug__:
        print("Run Python without -O to enable the numerical assertions.", file=sys.stderr)
        return 2
    replay = Path(__file__).resolve().parent / "evidence" / "reproduce.py"
    return subprocess.call([sys.executable, "-B", str(replay), *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
