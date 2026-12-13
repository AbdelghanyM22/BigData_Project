# Analytical Insights, Recommendations & Engine Limitations

Covers **Role 6 (Data Visualization & Insights)** and **Role 8 (Pandas Limitations on Big Data)**.

## 1. Key Analytical Insights (from Phase 2 EDA & Phase 4 Modeling)
1. **Severe Class Imbalance in Accident Severity**: In the 996,288 cleaned records, Severity 2 dominates at **79.57%** (792,725 rows), followed by Severity 3 at **16.97%** (169,094), Severity 4 at **2.58%** (25,676), and Severity 1 at **0.88%** (8,793). Accuracy alone is misleading; class-weighted training and Macro/Weighted F1 are essential for modeling.
2. **Geographic Concentration**: Accidents are heavily concentrated in high-population, high-commuter states (especially California, Florida, and Texas) and major metropolitan hubs, while regional severity rates vary across highway-heavy vs. urban corridors.
3. **Bimodal Rush-Hour & Weekday Peaks**: Hourly accident counts show two sharp weekday peaks corresponding to morning (7:00–9:00 AM) and evening (4:00–6:00 PM) commutes, with significantly lower volume on weekends (`Is_Weekend = 1`).
4. **Adverse Weather & Low Visibility Impact**: While most accidents occur in Clear/Cloudy weather simply due to exposure, adverse conditions (`Storm`, `Snow/Ice`, `Low Visibility`, `Rain`) and reduced visibility (`Visibility_mi`) show higher proportions of severe (Severity 3–4) incidents.
5. **Road Infrastructure Hotspots**: A large share of reported accidents occur near `Traffic_Signal`, `Junction`, and `Crossing` locations, making road infrastructure indicators strong features for identifying high-risk corridors.
6. **Preventing Target Leakage in Severity Prediction**: `Duration_min` (mean 107.7 min, median 74.7 min) and `Distance_mi` (capped at 6.66 mi) correlate with severity only because they are measured *after* an accident clears; excluding them ensures a realistic, deployable prediction model.

## 2. Chart Interpretation Guide (`phase2_eda/03_eda.ipynb`)
- **`top_15_states.png`**: Horizontal bar chart highlighting the top 15 states by accident volume to identify priority states for traffic-safety resource allocation.
- **`temporal_patterns.png`**: Four-panel summary (Hour, Day of Week, Month, Year) showing commute rush-hour spikes, weekday vs. weekend differences, seasonal patterns, and multi-year reporting growth (2016–2023).
- **`weather_severity.png`**: Compares the percentage of Severity 3–4 accidents across grouped weather categories (`Weather_Group`) to separate raw volume from severity risk.
- **`road_features.png`**: Ranks road infrastructure elements by nearby accident counts to pinpoint intersection and junction risk factors.
- **`performance_comparison.png`** (`phase3_processing/`): Plots wall-clock runtime across 10%, 25%, 50%, and 100% data scales for Pandas, Hadoop MapReduce, PySpark RDDs, and PySpark DataFrames.

## 3. Practical Recommendations
1. **Dynamic Rush-Hour Traffic Management**: Focus active patrol, adaptive signal timing, and rapid incident-clearance teams during weekday 7–9 AM and 4–6 PM peaks in top-volume metropolitan areas.
2. **Weather-Triggered Highway Alerts**: Deploy automated variable speed limits and early-warning advisories when visibility drops or `Storm`/`Snow/Ice` conditions are detected near high-severity highway junctions.
3. **Targeted Intersection & Junction Upgrades**: Prioritize high-visibility signage, dedicated turn phases, and lighting audits at high-frequency `Traffic_Signal`, `Junction`, and `Crossing` corridors.
4. **Severity-Aware Emergency Dispatch**: Use pre-accident severity risk models (trained with class weights to catch rare Severity 3–4 events) as a decision-support triage signal rather than relying on post-incident duration estimates.

## 4. Pandas vs. Distributed Processing Limitations (Role 8 & Role 9)
- **Pandas**: Fastest on small-to-medium CSVs that fit comfortably in RAM (low startup overhead, vectorized C/NumPy operations), but runs **single-threaded** and requires ~3–5× the raw CSV size in memory. Loading the full 3 GB `US_Accidents_March23.csv` (7.7M rows) routinely causes high memory pressure or Out-Of-Memory (OOM) errors on 8–16 GB laptops.
- **Hadoop Streaming MapReduce**: Scales horizontally across HDFS blocks with minimal per-node RAM and fault tolerance, but incurs high JVM/job startup and disk-based shuffle overhead, making it slower than in-memory engines on ~1M-row datasets. Adding `combiner.py` reduces shuffle traffic significantly.
- **PySpark RDDs**: Distributed and in-memory, but Python lambda serialization overhead (`map`/`reduceByKey`) makes RDDs slower than DataFrames.
- **PySpark DataFrames / Spark SQL**: Best balance of scalability and speed thanks to the Catalyst query optimizer and Tungsten execution engine, scaling cleanly beyond single-machine RAM while staying competitive even at ~1M rows.
