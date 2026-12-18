# Dataset validity report — building electricity forecasting

**Task:** forecast a building's electricity (or water) use from its past readings.
**Proposed dataset:** Building Data Genome Project 2 (BDG2), electricity meter of
building **`Hog_office_Shawnna`** (hourly kWh, 2016-01-01 → 2017-12-31).
**Verdict:** valid and suitable. It is peer-reviewed real meter data, gap-free for the
chosen building, has strong daily/weekly structure, and has no step changes or outliers
that would distort the comparison. Its license (CC BY-SA 4.0) allows us to include it with attribution.

---

## 1. Source and provenance

| Item | Value |
|---|---|
| Name | The Building Data Genome Project 2 (BDG2) |
| Publisher | BUDS Lab (NUS) + co-authors; data from the ASHRAE *Great Energy Predictor III* competition |
| Paper | Miller C. et al., *Scientific Data* 7, 368 (2020). doi:10.1038/s41597-020-00712-x |
| Repository | https://github.com/buds-lab/building-data-genome-project-2 (338★, files via Git LFS) |
| License | **CC BY-SA 4.0**: attribution required, and derivatives must use the same license |
| Content | 3,053 meters, 1,636 non-residential buildings, 19 sites (N. America + Europe), hourly, 2 full years |
| Files used | `data/meters/cleaned/electricity_cleaned.csv` (175 MB), `data/metadata/metadata.csv` (272 KB) |

The data is real measured data rather than simulated, it was used in a large public
benchmark (ASHRAE GEPIII on Kaggle), and it comes with a peer-reviewed data descriptor, so
it is a credible source for an academic comparison.

## 2. Whole-dataset checks (electricity, all 1,578 meters)

| Check | Result |
|---|---|
| Timestamps | 17,544 hourly rows, complete and unique, no DST duplicates/gaps (24 rows every day) |
| Negative readings | 0 |
| Meters with < 1 % missing | 758 / 1,578 (median missing 1.1 %) |
| …and also < 0.1 % zeros, flat runs ≤ 6 h, mean > 10 kWh | 480 meters |
| Median autocorrelation of clean meters | lag 24 h = 0.80, lag 168 h = 0.80 (strongly periodic, so forecastable) |

**Water was considered and rejected:** only 146 water meters exist, the median meter
reads exactly 0 in **49 %** of hours, and only 4 meters have < 5 % zeros and < 1 % missing.
That is too sparse and spiky for a fair algorithm comparison, so electricity is the
better instance of the task.

## 3. Building selection

I filtered for Office/Education buildings with 0 % missing values, no zero readings, and flat
runs of at most 6 h, then ranked them by weekly autocorrelation. I also checked monthly means for level shifts:

* **`Hog_office_Gustavo` (ranked #1) was rejected.** Its consumption jumps **~10×** in Sept 2016
  (≈ 73 → 653 kWh monthly mean), which looks like a meter replacement or a change to the building.
  A chronological train/test split would make the test set a different regime.
* **`Hog_office_Shawnna` was selected.** It has a stable level across both years and clear
  summer-cooling seasonality, and it is a large building (27,313 m², ENERGY STAR score 73),
  so its load is smooth rather than dominated by individual devices.

## 4. Chosen series: `Hog_office_Shawnna`

| Check | Result |
|---|---|
| Location / timezone | Hog site (Minneapolis area), US/Central |
| Readings | 17,544 hourly, **0 missing, 0 zeros** |
| Range | min 146.7, median 386.5, mean 414.0, max 988.3 kWh (std 157.2) |
| Outliers | 0 points > 5σ from the weekly rolling median, 1 point > 3σ |
| Longest flat (stuck-meter) run | 3 h |
| Largest hourly jump | 361 kWh (2017-06-03 07:00, morning HVAC start, plausible) |
| Daily/weekly profile | weekday 03:00 ≈ 246 vs 14:00 ≈ 620 kWh; weekend 14:00 ≈ 390 kWh |
| Autocorrelation | lag 1 h = 0.955, lag 24 h = 0.812, lag 168 h = 0.890 |
| Seasonality | monthly mean 330–512 kWh, peaking Jun–Aug (cooling), same shape both years |

### Difficulty and baselines (last 15 % of time as test, 2017-09-13 → 2017-12-31)

| Naive forecast | MAE (kWh) | RMSE | MAPE |
|---|---:|---:|---:|
| value 1 h ago (persistence) | 26.3 | 41.2 | 7.3 % |
| same hour yesterday | 53.1 | 85.4 | 14.5 % |
| same hour last week | 47.4 | 74.6 | 12.9 % |

The task is learnable (strong structure) but not trivial: naive day-ahead error is about 13–15 %,
which leaves room to separate KNN from Forward-Forward.

## 5. Limitations and risks

1. **"Cleaned" version.** The BDG2 authors removed long zero runs and obvious outliers
   from the `*_cleaned.csv` files. That is good for a modeling benchmark but means
   the series is not untouched raw data. For this meter, nothing is missing after cleaning.
2. **One building.** Results describe one office building and should not be generalized.
   Other meters can be tested with no code changes:
   `python scripts/download_datasets.py bdg2:<id>` then `python scripts/train_forecast.py --building <id>`.
3. **Period.** Only 2016–2017, with no COVID-era behaviour and no information about occupancy.
4. **Seasonal drift.** A chronological split puts autumn/winter 2017 in the test set, while training
   covers both seasons of 2016 and early 2017. This is intended (a realistic forecast), but MAPE varies by season.
5. **ShareAlike.** Any derivative data we publish (e.g. the single-building CSV) has to stay CC BY-SA 4.0
   and credit the source. A `datasets/bdg2/README.md` with the citation will be added.

## 6. Alternatives considered

| Dataset | Why not chosen |
|---|---|
| UCI *Individual household electric power consumption* | One household, not a building; 1.25 % missing; minute resolution would need resampling |
| UCI *ElectricityLoadDiagrams 2011–2014* | 370 anonymous clients, not described as buildings; no metadata |
| ASHRAE GEPIII (Kaggle) | A subset of BDG2 that requires a Kaggle login and accepting the competition rules |
| BDG2 water meters | Too sparse (see §2) |

## 7. What would be added to the repository

* `datasets/bdg2/raw/electricity_cleaned.csv` + `metadata.csv`: full download (≈ 175 MB), **git-ignored**
  and re-created by `python scripts/download_datasets.py bdg2`.
* `datasets/bdg2/Hog_office_Shawnna_electricity.csv`: the single-building series (≈ 0.5 MB), committed.
* `datasets/bdg2/README.md`: source, license, and citation.

Proposed experiment: inputs are the last 168 hourly readings (lags 1–24 plus the same hour on each of the
previous 7 days) and calendar features; horizons are **1 h** and **24 h** ahead; the chronological split
is 70 / 15 / 15 (train / val / test); metrics are MAE, RMSE, and MAPE, compared with the naive baselines above.
