# Phase 2: Data Cleaning & Preprocessing Summary

Source code: `phase2_cleaning/02_data_cleaning.ipynb` and `phase2_cleaning/02_data_cleaning.py`  
Execution log: `phase2_cleaning/cleaning_log.txt`

## 1. Cleaning Pipeline Overview
- **Input**: `hdfs://localhost:9000/user/medo/us_accidents/raw/us_accidents_sample.csv` (1,004,691 rows × 46 columns)
- **Output**: `hdfs://localhost:9000/user/medo/us_accidents/cleaned/accidents_clean` (Parquet, 996,288 rows × 46 columns, 0 nulls)

### Steps Applied
1. **Column Normalization**: Renamed unit columns (`Temperature(F)` → `Temperature_F`, `Humidity(%)` → `Humidity_pct`, `Distance(mi)` → `Distance_mi`, etc.).
2. **Duplicate Removal**: Dropped duplicate `ID`s and duplicate `(Start_Time, End_Time, Start_Lat, Start_Lng)` records (−3,846 rows).
3. **Drop Unused / Sparse Columns** (11 columns): `End_Lat`, `End_Lng`, `Wind_Chill_F`, `Country`, `Turning_Loop`, `Description`, `Weather_Timestamp`, `Airport_Code`, `Civil_Twilight`, `Nautical_Twilight`, `Astronomical_Twilight`.
4. **Type Casting & Validity Filters**: Parsed timestamps, required non-null core columns (`Severity`, `Start_Time`, `End_Time`, `Start_Lat`, `Start_Lng`, `State`), restricted `Severity` to 1–4 and coordinates to contiguous US (`lat ∈ [24, 50]`, `lng ∈ [-125, -66]`).
5. **Outlier Handling**:
   - Kept `Duration_min` in `(0, 1440]` (0 to 24 hours; −4,557 rows).
   - Replaced physically impossible weather readings with `null` before imputation.
   - Capped `Distance_mi` at the 99th percentile (`6.661` miles).
6. **Missing Value Imputation**:
   - Weather numeric columns (`Temperature_F`, `Humidity_pct`, `Pressure_in`, `Visibility_mi`, `Wind_Speed_mph`): imputed with `(State, Month)` median via broadcast join, falling back to overall median.
   - `Precipitation_in`: filled with `0.0` + added binary `Precipitation_Missing` indicator.
   - Categorical text columns: filled with `"Unknown"`.
7. **Consistency Fixes**: Standardized `Wind_Direction` (`NORTH`→`N`, `SOUTH`→`S`, `VARIABLE`→`VAR`, etc.).
8. **Feature Engineering** (11 new columns): `Duration_min`, `Year`, `Month`, `Hour`, `Day_of_Week`, `Is_Weekend`, `Is_Rush_Hour`, `Season`, `Weather_Group`, `Road_Feature_Count`, `Precipitation_Missing`.

## 2. Row Count Summary
| Stage | Rows | Removed |
| :--- | ---: | ---: |
| Raw data | 1,004,691 | — |
| After removing duplicates | 1,000,845 | 3,846 |
| After removing invalid records | 1,000,845 | 0 |
| After duration outliers | 996,288 | 4,557 |
| **Final clean data** | **996,288** | **8,403 (0.84%)** |

## 3. Severity Class Distribution
| Severity | Rows | Share |
| :---: | ---: | ---: |
| 1 | 8,793 | 0.88% |
| 2 | 792,725 | 79.57% |
| 3 | 169,094 | 16.97% |
| 4 | 25,676 | 2.58% |

## 4. Limitations & Leakage Notes
- Results are computed on a 13% random sample (`seed=42`); rare classes (Severity 1 and 4) may vary slightly from the full 7.7M dataset.
- Median/zero imputation reduces natural variance in weather features.
- `Duration_min`, `End_Time`, and `Distance_mi` are post-accident quantities and **must be excluded** as predictors in Phase 4 severity modeling to prevent target leakage.
