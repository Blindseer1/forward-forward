"""Download every dataset used by this branch into datasets/.

    python scripts/download_datasets.py               # all
    python scripts/download_datasets.py mnist bdg2    # a subset
    python scripts/download_datasets.py bdg2:Hog_office_Shawna   # another BDG2 building
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DATASETS_DIR, IMAGE_DATASETS, load_image_dataset  # noqa: E402


def download_images(name: str) -> None:
    x_tr, _, x_te, _, n = load_image_dataset(name, download=True)
    print(f"{name}: {len(x_tr)} train / {len(x_te)} test, shape {tuple(x_tr.shape[1:])}, {n} classes")


BDG2_MEDIA = "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data"
BDG2_FILES = {"electricity_cleaned.csv": "meters/cleaned/electricity_cleaned.csv",
              "metadata.csv": "metadata/metadata.csv"}
BDG2_BUILDING = "Hog_office_Shawnna"  # chosen in datasets/bdg2/VALIDITY_REPORT.md


def download_bdg2(building: str = BDG2_BUILDING) -> None:
    """Building Data Genome Project 2 (CC BY-SA 4.0). Full CSVs go to datasets/bdg2/raw/
    (git-ignored); the single-building series is written to datasets/bdg2/<building>_electricity.csv."""
    import urllib.request

    import pandas as pd

    raw = DATASETS_DIR / "bdg2" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for local, remote in BDG2_FILES.items():
        dst = raw / local
        if not dst.exists():
            print("downloading", remote, "...")
            urllib.request.urlretrieve(f"{BDG2_MEDIA}/{remote}", dst)
    df = pd.read_csv(raw / "electricity_cleaned.csv", usecols=["timestamp", building])
    df = df.rename(columns={building: "kwh"})
    out = DATASETS_DIR / "bdg2" / f"{building}_electricity.csv"
    df.to_csv(out, index=False)
    print(f"bdg2: {building} -> {out.relative_to(DATASETS_DIR.parent)} "
          f"({len(df)} hourly rows, {df.kwh.isna().sum()} missing)")


def main(names: list[str]) -> None:
    DATASETS_DIR.mkdir(exist_ok=True)
    for name in names or [*IMAGE_DATASETS, "bdg2"]:
        if name in IMAGE_DATASETS:
            download_images(name)
        elif name == "bdg2" or name.startswith("bdg2:"):  # bdg2:<building_id> for another meter
            download_bdg2(name.split(":", 1)[1] if ":" in name else BDG2_BUILDING)
        else:
            raise SystemExit(f"unknown dataset {name!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
