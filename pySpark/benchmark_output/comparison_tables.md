# US Accidents benchmark (996288 rows, 3 runs, mean seconds)

## Per-query execution time (s)

| Query | Hadoop | Pandas | RDD | DataFrame | SparkSQL |
|---|---|---|---|---|---|
| Q1 | N/A | 0.034 | 14.146 | 0.192 | 0.156 |
| Q2 | N/A | 0.055 | 13.936 | 0.194 | 0.148 |
| Q3 | N/A | 0.080 | 13.871 | 0.158 | 0.139 |
| Q4 | N/A | 0.039 | 14.111 | 0.224 | 0.142 |

## Summary

| Method | Load_time_s | Queries_total_s | End_to_end_s | Speedup_vs_Pandas |
|---|---|---|---|---|
| Hadoop | N/A | N/A | N/A | N/A |
| Pandas | 0.283 | 0.209 | 0.492 | 1.000 |
| RDD | 18.971 | 56.064 | 75.035 | 0.004 |
| DataFrame | 4.461 | 0.769 | 5.230 | 0.272 |
| SparkSQL | 4.461 | 0.585 | 5.046 | 0.357 |

Queries:
- Q1: Count accidents per State
- Q2: Avg Severity & Duration per Weather_Group
- Q3: Count per (Season, Severity)
- Q4: Top 10 cities, Severity >= 3
