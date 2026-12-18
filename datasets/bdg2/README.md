# BDG2: building electricity data

Hourly electricity readings (kWh) for the office building **`Hog_office_Shawnna`**
(27,313 m², US/Central), 2016-01-01 → 2017-12-31, 17,544 readings, no missing values.

* `Hog_office_Shawnna_electricity.csv`: columns `timestamp,kwh` (committed)
* `raw/electricity_cleaned.csv`, `raw/metadata.csv`: the full BDG2 files (git-ignored, ≈175 MB)
* `VALIDITY_REPORT.md`: why this dataset and this building were chosen, with data-quality checks

Re-create with `python scripts/download_datasets.py bdg2`.

## Source and license

The Building Data Genome Project 2, https://github.com/buds-lab/building-data-genome-project-2
Licensed **CC BY-SA 4.0**. The single-building CSV here is a derivative and has the same license.

> Miller, C., Kathirgamanathan, A., Picchetti, B. et al. *The Building Data Genome Project 2,
> energy meter data from the ASHRAE Great Energy Predictor III competition.*
> Scientific Data 7, 368 (2020). https://doi.org/10.1038/s41597-020-00712-x
