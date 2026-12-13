"""Disk RowReader equals Host decode for NF4 and Q8 tables, with and without the raw cache."""

from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_table import fixture, q8_fixture  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_row_reader.py <test executable>")
    executable = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="ninfer-ple-reader-") as directory:
        for width in (128, 160):
            for name, make in (("nf4", fixture), ("q8", q8_fixture)):
                path = Path(directory) / f"{name}-{width}.ninfer"
                make(path, width=width, sizes=(1500, 731, 2))
                for cache in ("0", "65536"):
                    subprocess.run([executable, str(path), cache], check=True)
