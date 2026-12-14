# US Traffic Accident Analysis and Severity Prediction

End-to-end Big Data Analytics project built with **Hadoop HDFS**, **Hadoop Streaming MapReduce**, **Apache Spark (PySpark DataFrames, Spark SQL, RDDs)**, and **PySpark MLlib**.

## Dataset & Sampling Note
- **Source**: [US Accidents (2016–2023)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents) by Moosavi et al. (Ohio State University)
- **Full Size**: 7,728,394 rows × 46 columns (~3 GB CSV)
- **Working Sample**: Because the full dataset is too large for single-node local Hadoop/Spark setups, we use a reproducible **13% random sample** (`df.sample(frac=0.13, random_state=42)` — 1,004,691 rows, ~378 MiB).
- **Cleaned Output**: 996,288 rows × 46 columns with zero missing values (stored in HDFS as Parquet; excluded from this repository via `.gitignore`).

Sample CSV download and full WSL2 + Hadoop 3.3.6 HDFS setup instructions are in [`docs/hdfs_setup_guide.md`](docs/hdfs_setup_guide.md).

## Report
- [`report/US_Traffic_Accident_Project.pdf`](report/US_Traffic_Accident_Project.pdf) (Word version: `report/US_Traffic_Accident_Project.docx`)

## Verification
Run `bash run_checks.sh` from the repo root inside WSL (HDFS running). It saves the HDFS structure, fsck output, the Phase 3 benchmark on real Hadoop, and the Hadoop Streaming job log in `logs/`.

## Repository Structure
```text
├── docs/
│   ├── project_overview.md             # Problem definition, 8 analytical questions, Five Vs
│   ├── hdfs_setup_guide.md             # Reproducible HDFS setup & sample dataset link
│   └── data_cleaning_summary.md        # Cleaning rules, row counts, severity distribution
├── phase2_cleaning/
│   ├── 02_data_cleaning.ipynb          # PySpark data cleaning & feature engineering (executed)
│   ├── 02_data_cleaning.py
│   └── cleaning_log.txt
├── phase2_eda/
│   ├── 03_eda.ipynb                    # PySpark DataFrames + Spark SQL EDA & visualizations
│   └── 03_eda.py
├── phase3_processing/
│   ├── mapper.py                       # Hadoop Streaming Mapper
│   ├── combiner.py                     # Hadoop Streaming Combiner
│   ├── reducer.py                      # Hadoop Streaming Reducer
│   ├── run_hadoop_streaming.sh         # HDFS Hadoop Streaming runner
│   ├── 04_performance_comparison.ipynb # Pandas vs MapReduce vs PySpark RDD vs DataFrame
│   └── 04_performance_comparison.py
├── phase4_ml/
│   ├── 05_ml_severity_prediction.ipynb # PySpark MLlib (LogReg, Decision Tree, Random Forest)
│   └── 05_ml_severity_prediction.py
├── requirements.txt
└── .gitignore
```

## Quick Start
1. Follow [`docs/hdfs_setup_guide.md`](docs/hdfs_setup_guide.md) to start HDFS and upload `us_accidents_sample.csv` to `/user/medo/us_accidents/raw/`.
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the pipeline in order (all scripts use `BASE=hdfs://localhost:9000/user/medo/us_accidents` by default, or set `CLEAN_PATH=./accidents_clean` to run locally):
   ```bash
   python3 phase2_cleaning/02_data_cleaning.py
   python3 phase2_eda/03_eda.py
   bash phase3_processing/run_hadoop_streaming.sh
   python3 phase3_processing/04_performance_comparison.py
   python3 phase4_ml/05_ml_severity_prediction.py
   ```

## Pipeline Highlights
- **Phase 2 (Cleaning & EDA)**: Removed 3,846 duplicates and 4,557 duration outliers; imputed weather metrics via broadcast-joined `(State, Month)` medians; engineered 11 temporal, weather-group, and road-feature columns; answered all 8 analytical questions with PySpark DataFrames & Spark SQL.
- **Phase 3 (Distributed Processing)**: Implemented state-level accident count and average severity aggregation in **Pandas**, **Hadoop Streaming MapReduce** (with Combiner), **PySpark RDDs**, and **PySpark DataFrames** across 10%, 25%, 50%, and 100% scales with automated correctness checks.
- **Phase 4 (MLlib Severity Prediction)**: Multi-class severity classification (`1–4`) using strictly pre-accident features (excluding `Duration_min`, `End_Time`, and `Distance_mi` to avoid target leakage), inverse-frequency class weights for class imbalance, and side-by-side comparison of Logistic Regression, Decision Tree, and Random Forest.
