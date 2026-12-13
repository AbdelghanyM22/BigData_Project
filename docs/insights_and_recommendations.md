# Analytical Insights, Recommendations & Engine Limitations

Covers **Role 6 (Data Visualization & Insights)**, **Role 8 (Pandas Limitations)**, and verified results from running Phases 2–4 on the cleaned 13% sample (`996,288` rows × `46` columns).

## 1. Key Analytical Insights (Verified from Executed Notebooks)
1. **Severe Class Imbalance in Accident Severity**: Severity 2 accounts for **79.57%** (792,725 rows), Severity 3 for **16.97%** (169,094), Severity 4 for **2.58%** (25,676), and Severity 1 for **0.88%** (8,793). Accuracy alone is misleading; inverse-frequency class weights (`{1: 28.20, 2: 0.31, 3: 1.47, 4: 9.65}`) and Weighted/Macro F1 are necessary for severity modeling.
2. **Geographic Concentration & Regional Severity Contrast**: The top 3 states are **CA (225,243)**, **FL (112,876)**, and **TX (75,583)**; top 3 cities are **Miami (23,849)**, **Houston (21,985)**, and **Los Angeles (20,379)**. Regionally, the **South (439,908)** and **West (317,379)** record the highest volume, while the **Midwest (26.42%)** and **Northeast (25.20%)** have noticeably higher average state-level Severity 3–4 rates than the South (19.97%) and West (18.54%).
3. **Adverse Weather Elevates Severity Risk**: While Clear (438,226) and Cloudy (408,581) conditions have the largest raw accident counts due to exposure, **Rain (23.07%)**, **Cloudy (21.71%)**, **Storm (20.98%)**, and **Snow/Ice (20.41%)** show substantially higher Severity 3–4 shares compared to **Clear (17.00%)**.
4. **Junctions Carry Nearly 3× Higher Severe-Accident Share than Signals**: Near `Traffic_Signal` (147,583 accidents, 14.81% of total) and `Crossing` (112,152, 11.26%), severe (3–4) rates are relatively low (**9.47%** and **7.05%**), whereas `Junction` (73,456, 7.37%) exhibits a **26.71%** Severity 3–4 rate — pointing to higher-speed highway merge/interchange impacts.
5. **Daytime Volume vs. Nighttime Risk**: **69.38%** of accidents occur during daytime (689,092; 19.83% severe) vs. **30.62%** at night (304,189; 18.99% severe, avg severity 2.219 vs 2.210).
6. **MLlib Model Comparison & Leakage Prevention**: Excluding post-accident leakage features (`Duration_min`, `End_Time`, `Distance_mi`) on 797,325 training / 198,963 test rows, **Random Forest** outperformed Decision Tree and Logistic Regression across all metrics:

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 | Train Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.4187 | 0.8020 | 0.4187 | 0.5120 | 0.2901 | 30.17 |
| Decision Tree | 0.4789 | 0.8049 | 0.4789 | 0.5682 | 0.3256 | 30.35 |
| **Random Forest** | **0.5207** | **0.8078** | **0.5207** | **0.6016** | **0.3394** | 340.76 |

Top Random Forest predictors: `Year` (0.235), `Month` (0.066), `Precipitation_Missing` (0.062), `Start_Lat` (0.046), `Traffic_Signal` (0.046), `Season_Winter` (0.046), `Start_Lng` (0.041), `Hour` (0.039), `Temperature_F` (0.036), and `Road_Feature_Count` (0.028).

## 2. Phase 3 Performance Benchmark Results (`phase3_processing/04_performance_comparison.ipynb`)
Shared task: total accident count and average severity per US state (exact output match verified across all engines):

| Fraction | Rows | Pandas (s) | MapReduce Streaming Pipe (s) | PySpark DataFrame (s) | Spark SQL (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 99,802 | 0.02 | 0.44 | 3.70 | 1.23 |
| 25% | 249,941 | 0.04 | 0.74 | 1.34 | 1.41 |
| 50% | 499,518 | 0.06 | 1.60 | 1.51 | 1.51 |
| 100% | 996,288 | 0.10 | 3.78 | 3.01 | 2.87 |

### Engine Trade-offs & Pandas Limitations (Role 8 & Role 9)
- **Pandas**: Fastest on the 2-column benchmark CSV that easily fits in RAM (0.10s at 996k rows), but runs single-threaded and requires ~3–5× raw CSV size in memory — loading the full 3 GB / 7.7M-row `US_Accidents_March23.csv` causes severe memory pressure or OOM on typical laptops.
- **Hadoop Streaming MapReduce**: Scales horizontally across HDFS blocks with low per-node memory and fault tolerance (`combiner.py` reduces shuffle volume), at the cost of higher process/shuffle overhead.
- **PySpark DataFrames & Spark SQL**: After initial JVM warmup, scales cleanly (~2.87–3.01s at 996k rows) via Catalyst optimization and distributed partitioning, handling datasets well beyond single-machine RAM.

## 3. Practical Recommendations
1. **Prioritize Highway Junction Safety**: Because `Junction` accidents have a **26.71%** Severity 3–4 rate (nearly 3× `Traffic_Signal`), focus guardrails, ramp metering, merge-lane signage, and speed enforcement on high-volume interchanges.
2. **Dynamic Rush-Hour Traffic Management**: Concentrate rapid incident-clearance teams and adaptive signal timing during weekday 7–9 AM and 4–6 PM peaks in top-volume metro hubs (Miami, Houston, Los Angeles, Charlotte, Dallas).
3. **Weather-Triggered Advisories**: Trigger variable speed limits and motorist alerts during `Rain` (23.07% severe), `Storm` (20.98%), and `Snow/Ice` (20.41%) events, particularly in Midwest and Northeast corridors where severe-accident shares are highest.
4. **Severity-Aware Emergency Triage**: Use class-weighted tree ensembles (Random Forest) trained strictly on pre-accident features as an early triage aid for emergency dispatch, avoiding post-accident leakage fields.
