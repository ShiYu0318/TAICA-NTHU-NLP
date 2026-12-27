"""Verify the course deliverables without running any notebook or loading weights."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def check_hashes(manifest):
    for line in manifest.read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {filename}")


def check_homework(number, private):
    directory = ROOT / f"HW{number}"
    notebook = directory / f"NLP_HW{number}_NCU_114502540.ipynb"
    if not json.loads(notebook.read_bytes())["cells"]:
        raise ValueError(f"Empty notebook in HW{number}")
    if number == 4 and not private:
        print("HW4  Notebook OK. Pass --private for the local ZIP and Kaggle CSV.")
        return

    expected = {notebook.name}
    if number in (1, 2):
        expected.add("requirements.txt")
    if number == 2:
        expected.add("checkpoint.pt")
    with ZipFile(notebook.with_suffix(".zip")) as archive:
        entries = archive.namelist()
        cache = {name for name in entries if Path(name).parent == Path("runs")
                 and name.endswith(".json")}
        if len(cache) != (32 if number == 4 else 0):
            raise ValueError(f"Unexpected cache in HW{number}")
        if sorted(entries) != sorted(expected | cache) or archive.testzip() is not None:
            raise ValueError(f"Unexpected or corrupt ZIP entries in HW{number}")
        for name in expected:
            if archive.read(name) != (directory / name).read_bytes():
                raise ValueError(f"ZIP contents differ from HW{number}/{name}")
    print(f"HW{number}  ZIP OK ({len(entries)} files)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", action="store_true", help="include local HW4 ZIP and CSV")
    args = parser.parse_args()
    check_hashes(ROOT / "SHA256SUMS")
    if args.private:
        check_hashes(ROOT / "HW4/PRIVATE_SHA256SUMS")
    for number in range(1, 5):
        check_homework(number, args.private)
    print("All requested SHA-256 checks passed, including the exam PDF.")


if __name__ == "__main__":
    main()
