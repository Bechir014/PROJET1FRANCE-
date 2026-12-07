"""Download the official UCI archive without replacing an existing dataset."""

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

from predictive_maintenance.data import validate_dataset

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)


def download_dataset(destination: str | Path = "data/raw/ai4i2020.csv") -> Path:
    output = Path(destination)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {output}")
    request = urllib.request.Request(
        DATASET_URL,
        headers={"User-Agent": "predictive-maintenance-portfolio/0.1"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        csv_candidates = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_candidates) != 1:
            raise ValueError(f"Expected one CSV in the UCI archive, found: {csv_candidates}")
        csv_bytes = archive.read(csv_candidates[0])

    import pandas as pd

    validate_dataset(pd.read_csv(io.BytesIO(csv_bytes)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as dataset_file:
        dataset_file.write(csv_bytes)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/raw/ai4i2020.csv")
    args = parser.parse_args()
    print(download_dataset(args.output))

