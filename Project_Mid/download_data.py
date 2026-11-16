"""Download the MSHA open-government datasets used in this project.

Usage:
    uv run python download_data.py            # download all datasets
    uv run python download_data.py Mines      # download only the named ones

Each dataset is a zip with a pipe-delimited (|) text file inside.
Existing files are skipped, so the script is safe to re-run.
"""
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

BASE_URL = "https://arlweb.msha.gov/OpenGovernmentData/DataSets"
DATASETS = ["Mines", "MinesProdQuarterly", "Accidents", "Inspections", "Violations",
            "PersonalHealthSamples", "NoiseSamples", "QuartzSamples", "CoalDustSamples"]
DATA_DIR = Path(__file__).parent / "data"


def download(name: str) -> None:
    zip_path = DATA_DIR / f"{name}.zip"
    if (DATA_DIR / f"{name}.txt").exists():
        print(f"[skip] {name}: already extracted")
        return
    print(f"[get ] {name} ...")
    urlretrieve(f"{BASE_URL}/{name}.zip", zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(DATA_DIR)
    zip_path.unlink()  # keep only the extracted text file
    print(f"[done] {name}")


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    for ds in (sys.argv[1:] or DATASETS):
        download(ds)
